"""Regex Bank, Jaipur - Event-Triggered Automation Agent.

  Webhook / internal event  ->  durable queue (MySQL)  ->  worker agent  ->  workflow of steps
                                                              |  success  -> DONE
                                                              |  transient error -> RETRY (exponential backoff + jitter)
                                                              |  permanent error / retries exhausted -> DLQ (replayable)

Guarantees
  * Durable queue      : events live in MySQL, so a restart never loses them.
  * At-least-once      : an event stuck in PROCESSING (worker crash) is reclaimed after a visibility timeout.
  * Idempotent         : (1) duplicate webhooks are dropped by a UNIQUE event_key,
                         (2) finished steps are stored and skipped on retry,
                         (3) money-moving steps use a ledger idempotency key.
  * Safe workers       : SELECT ... FOR UPDATE SKIP LOCKED, so several workers / processes never take the same event.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import json
import os
import random
import re
import threading
import time
from typing import Any, Callable, Optional

import mysql.connector
from mysql.connector import errors as mysql_errors

from logger import Timer, log_metric, logger, request_id_var
from sql import DB_HOST, DB_NAME, DB_PASSWORD, DB_PORT, DB_USER, credit_account_in_db  # sql.py loads .env first


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


AUTOMATION_ENABLED = os.getenv("AUTOMATION_ENABLED", "true").lower() == "true"
WORKERS = _env_int("AUTOMATION_WORKERS", 2)
MAX_ATTEMPTS = _env_int("AUTOMATION_MAX_ATTEMPTS", 5)
BACKOFF_BASE = _env_float("AUTOMATION_BACKOFF_BASE", 2.0)    # seconds: 2, 4, 8, 16 ...
BACKOFF_CAP = _env_float("AUTOMATION_BACKOFF_CAP", 60.0)
STALE_SEC = _env_int("AUTOMATION_STALE_SEC", 120)            # visibility timeout for a crashed worker
POLL_SEC = _env_float("AUTOMATION_POLL_SEC", 2.0)
MAX_AMOUNT = 999_999_999.99
LARGE_CREDIT = 1_000_000          # Rs. 10 lakh -> senior officer review (policy 8.5)
LOW_BALANCE = 1_000


# ----------------------------------------------------------------------------- errors
class PermanentError(Exception):
    """Retrying can never help (bad data, missing account). Goes straight to the DLQ."""


class TransientError(Exception):
    """Temporary problem (DB hiccup, downstream outage). Will be retried with backoff."""


class InvalidEvent(ValueError):
    """Rejected at the door (HTTP 422): unknown trigger or invalid payload."""


# ----------------------------------------------------------------------------- DB helpers
def _conn():
    # Raw connection on purpose: the polling loop must not spam the audit log.
    return mysql.connector.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD, database=DB_NAME, autocommit=False
    )


def _close(cur, conn) -> None:
    try:
        if cur is not None:
            cur.close()
    finally:
        if conn is not None:
            conn.close()


def _clean(row: Optional[dict]) -> Optional[dict]:
    if row is None:
        return None
    out = {}
    for k, v in row.items():
        if hasattr(v, "isoformat"):
            v = v.isoformat(sep=" ", timespec="seconds")
        out[k] = v
    for k in ("payload", "steps_done", "result", "error_history"):
        if k in out and isinstance(out[k], str):
            try:
                out[k] = json.loads(out[k])
            except ValueError:
                pass
    return out


def init_automation_tables() -> None:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS automation_events (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                event_key VARCHAR(160) NOT NULL,
                source VARCHAR(40) NOT NULL,
                event_type VARCHAR(60) NOT NULL,
                payload TEXT NOT NULL,
                status VARCHAR(12) NOT NULL DEFAULT 'PENDING',
                attempts INT NOT NULL DEFAULT 0,
                max_attempts INT NOT NULL DEFAULT 5,
                next_attempt_at DATETIME(6) NOT NULL,
                locked_at DATETIME(6) NULL,
                steps_done TEXT NULL,
                result TEXT NULL,
                last_error TEXT NULL,
                error_history TEXT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                UNIQUE KEY uq_event_key (event_key),
                KEY idx_status_due (status, next_attempt_at)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS automation_dlq (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                event_key VARCHAR(160) NOT NULL,
                source VARCHAR(40) NOT NULL,
                event_type VARCHAR(60) NOT NULL,
                payload TEXT NOT NULL,
                attempts INT NOT NULL,
                reason VARCHAR(20) NOT NULL,
                last_error TEXT NULL,
                error_history TEXT NULL,
                status VARCHAR(12) NOT NULL DEFAULT 'DEAD',
                failed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                replayed_at TIMESTAMP NULL,
                UNIQUE KEY uq_dlq_event_key (event_key)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS automation_actions (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                event_key VARCHAR(160) NOT NULL,
                action_ref VARCHAR(60) NOT NULL,
                action_type VARCHAR(30) NOT NULL,
                severity VARCHAR(10) NOT NULL DEFAULT 'INFO',
                account_id VARCHAR(32) NULL,
                message VARCHAR(500) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_action (event_key, action_ref)
            )
            """
        )
        conn.commit()
        logger.info("Automation tables ready (events, dlq, actions)")
    finally:
        _close(cur, conn)


def record_action(event_key: str, ref: str, action_type: str, message: str,
                  account_id: Optional[str] = None, severity: str = "INFO") -> None:
    """Side effect of a step (SMS, alert, follow-up task). UNIQUE(event_key, ref) -> never done twice."""
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT IGNORE INTO automation_actions (event_key, action_ref, action_type, severity, account_id, message) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (event_key, ref, action_type, severity, account_id, message[:500]),
        )
        conn.commit()
    finally:
        _close(cur, conn)


# ----------------------------------------------------------------------------- workflows (trigger -> steps)
@dataclass
class Ctx:
    event_key: str
    event_type: str
    payload: dict[str, Any]
    attempt: int
    results: dict[str, Any]   # outputs of steps already finished (also restored after a retry)


@dataclass
class Step:
    name: str
    fn: Callable[[Ctx], Optional[dict]]


@dataclass
class Workflow:
    name: str
    trigger: str
    steps: list[Step]
    validate: Callable[[dict], None]
    description: str = ""


def _need_str(p: dict, key: str, max_len: int = 64) -> str:
    v = p.get(key)
    if not isinstance(v, str) or not v.strip() or len(v) > max_len:
        raise InvalidEvent(f"'{key}' is required (text, max {max_len} characters).")
    return v.strip()


def _need_money(p: dict, key: str) -> float:
    v = p.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise InvalidEvent(f"'{key}' must be a number.")
    try:
        d = Decimal(str(v))
        if not d.is_finite() or d <= 0 or d > Decimal(str(MAX_AMOUNT)) or d != d.quantize(Decimal("0.01")):
            raise ValueError
    except (InvalidOperation, ValueError):
        raise InvalidEvent(f"'{key}' must be greater than 0, at most {MAX_AMOUNT} with max 2 decimals.") from None
    return float(d)


def _acct(p: dict, key: str = "account_id") -> str:
    v = _need_str(p, key, 32).upper()
    if not re.fullmatch(r"[A-Z0-9_-]{3,32}", v):
        raise InvalidEvent(f"'{key}' must be 3-32 characters: letters, digits, '-' or '_'.")
    return v


# --- payment.received (external webhook: payment gateway credits a customer) ---
def _v_payment(p: dict) -> None:
    _acct(p); _need_money(p, "amount"); _need_str(p, "reference")


def _s_credit(c: Ctx) -> dict:
    res = credit_account_in_db(
        account_id=_acct(c.payload), amount=Decimal(str(c.payload["amount"])),
        idempotency_key=f"webhook:{c.event_key}", reference=c.payload["reference"],
    )  # ValueError (missing/closed account) -> permanent -> DLQ
    return {"balance": res["balance"], "txn_id": res["txn_id"], "replay": res["replay"], "message": res["message"]}


def _s_notify_credit(c: Ctx) -> dict:
    msg = c.results["credit_account"]["message"]
    record_action(c.event_key, "notify_customer", "SMS", f"SMS to holder of {_acct(c.payload)}: {msg}", _acct(c.payload))
    return {"sent": True}


def _s_large_credit_review(c: Ctx) -> dict:
    if float(c.payload["amount"]) >= LARGE_CREDIT:
        record_action(c.event_key, "large_credit", "ALERT",
                      f"Large inbound credit ₹{c.payload['amount']} on {_acct(c.payload)} (ref {c.payload['reference']}). "
                      "Senior Operations Officer review required (Policy 8.5).", _acct(c.payload), "HIGH")
        return {"flagged": True}
    return {"flagged": False}


# --- transfer.completed (internal, emitted by the banking workflow) ---
def _v_transfer(p: dict) -> None:
    _acct(p, "from_account"); _acct(p, "to_account"); _need_money(p, "amount")


def _s_notify_transfer(c: Ctx) -> dict:
    p = c.payload
    record_action(c.event_key, "notify_sender", "SMS", f"₹{p['amount']} debited from {p['from_account']} to {p['to_account']}. "
                  f"Balance ₹{p.get('from_balance')}", p["from_account"])
    record_action(c.event_key, "notify_receiver", "SMS", f"₹{p['amount']} credited to {p['to_account']} from {p['from_account']}. "
                  f"Balance ₹{p.get('to_balance')}", p["to_account"])
    return {"sent": 2}


def _s_fraud_screen(c: Ctx) -> dict:
    p = c.payload
    if float(p["amount"]) >= LARGE_CREDIT:
        record_action(c.event_key, "fraud_screen", "ALERT",
                      f"High value transfer ₹{p['amount']} ({p['from_account']} -> {p['to_account']}). "
                      "Needs senior Operations Officer review (Policy 8.5, FIU-IND monitoring).", p["from_account"], "HIGH")
        return {"flagged": True}
    return {"flagged": False}


def _s_low_balance(c: Ctx) -> dict:
    bal = c.payload.get("from_balance")
    if isinstance(bal, (int, float)) and bal < LOW_BALANCE:
        record_action(c.event_key, "low_balance", "ALERT",
                      f"Low balance alert: {c.payload['from_account']} now has ₹{bal}.", c.payload["from_account"], "WARN")
        return {"low": True}
    return {"low": False}


# --- account.opened / account.closed (internal) ---
def _v_account(p: dict) -> None:
    _acct(p)


def _s_welcome(c: Ctx) -> dict:
    record_action(c.event_key, "welcome", "SMS",
                  f"Welcome to Regex Bank, Jaipur! Account {_acct(c.payload)} is active.", _acct(c.payload))
    return {"sent": True}


def _s_kyc_followup(c: Ctx) -> dict:
    record_action(c.event_key, "kyc_followup", "TASK",
                  f"Verify KYC documents of {_acct(c.payload)} within 7 days.", _acct(c.payload))
    return {"scheduled": True}


def _s_closure_notice(c: Ctx) -> dict:
    record_action(c.event_key, "closure_notice", "SMS",
                  f"Account {_acct(c.payload)} has been closed. Balance settled to the holder.", _acct(c.payload))
    return {"sent": True}


def _s_retention(c: Ctx) -> dict:
    record_action(c.event_key, "retention", "TASK",
                  f"Retain records of closed account {_acct(c.payload)} for 8 years (Policy 9.4).", _acct(c.payload))
    return {"scheduled": True}


# --- demo.flaky : shows retry, step resume and DLQ without touching money ---
def _v_demo(p: dict) -> None:
    ft = p.get("fail_times", 0)
    if isinstance(ft, bool) or not isinstance(ft, int) or not 0 <= ft <= 20:
        raise InvalidEvent("'fail_times' must be an integer between 0 and 20.")


def _s_demo_prepare(c: Ctx) -> dict:
    record_action(c.event_key, "prepare", "TASK", "Demo step 1 finished (runs once, even when step 2 is retried).")
    return {"ok": True}


def _s_demo_flaky(c: Ctx) -> dict:
    if c.payload.get("permanent"):
        raise PermanentError("Simulated permanent failure (poison message).")
    if c.attempt <= int(c.payload.get("fail_times", 0)):
        raise TransientError(f"Simulated outage on attempt {c.attempt}")
    return {"recovered_on_attempt": c.attempt}


def _s_demo_finish(c: Ctx) -> dict:
    record_action(c.event_key, "finish", "TASK", f"Demo workflow completed on attempt {c.attempt}.")
    return {"ok": True}


WORKFLOWS: list[Workflow] = [
    Workflow("PaymentReceivedWorkflow", "payment.received",
             [Step("credit_account", _s_credit), Step("notify_customer", _s_notify_credit),
              Step("large_credit_review", _s_large_credit_review)], _v_payment,
             "Webhook payment -> credit account (idempotent) -> SMS -> large credit review"),
    Workflow("TransferCompletedWorkflow", "transfer.completed",
             [Step("notify_both", _s_notify_transfer), Step("fraud_screen", _s_fraud_screen),
              Step("low_balance_check", _s_low_balance)], _v_transfer,
             "After a 2-approval transfer -> notify -> fraud screen -> low balance alert"),
    Workflow("AccountOpenedWorkflow", "account.opened",
             [Step("send_welcome", _s_welcome), Step("schedule_kyc_followup", _s_kyc_followup)], _v_account,
             "New account -> welcome SMS -> KYC follow-up task"),
    Workflow("AccountClosedWorkflow", "account.closed",
             [Step("send_closure_notice", _s_closure_notice), Step("schedule_retention", _s_retention)], _v_account,
             "Closed account -> notice -> 8-year record retention task"),
    Workflow("DemoFlakyWorkflow", "demo.flaky",
             [Step("prepare", _s_demo_prepare), Step("flaky_step", _s_demo_flaky), Step("finish", _s_demo_finish)],
             _v_demo, "Demo: fails N times (retry/backoff), or permanently (DLQ)"),
]
TRIGGERS: dict[str, Workflow] = {w.trigger: w for w in WORKFLOWS}
SIMULATABLE = {"demo.flaky"}  # event types the unsigned /automation/simulate endpoint may create (no money)


# ----------------------------------------------------------------------------- ingress (webhook -> queue)
def verify_signature(secret: str, body: bytes, header: str) -> bool:
    """X-Signature: sha256=<hex HMAC-SHA256 of the raw body>."""
    if not secret or not header:
        return False
    given = header.split("=", 1)[1] if header.lower().startswith("sha256=") else header
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(given.strip().lower(), expected)


def enqueue_event(source: str, event_type: str, payload: dict, event_id: Optional[str] = None) -> dict:
    """Put an event on the durable queue. Returns quickly; the worker agent does the work.

    The same (source, event_id) is accepted once: later copies return duplicate=True.
    """
    wf = TRIGGERS.get(event_type)
    if not wf:
        raise InvalidEvent(f"No workflow is registered for trigger '{event_type}'.")
    wf.validate(payload)
    if not event_id or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", event_id):
        raw = json.dumps({"t": event_type, "p": payload, "id": event_id}, sort_keys=True)
        event_id = hashlib.sha256(raw.encode()).hexdigest()[:40]
    event_key = f"{source}:{event_id}"

    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute(
                """
                INSERT INTO automation_events
                    (event_key, source, event_type, payload, status, attempts, max_attempts,
                     next_attempt_at, steps_done, error_history)
                VALUES (%s, %s, %s, %s, 'PENDING', 0, %s, NOW(6), '{}', '[]')
                """,
                (event_key, source, event_type, json.dumps(payload, ensure_ascii=False), MAX_ATTEMPTS),
            )
            conn.commit()
        except mysql_errors.IntegrityError:
            conn.rollback()
            cur.execute("SELECT status, attempts FROM automation_events WHERE event_key = %s", (event_key,))
            row = cur.fetchone() or {}
            logger.warning("Duplicate event ignored (idempotent): %s", event_key)
            log_metric("automation_duplicate", event_key=event_key, event_type=event_type)
            return {"event_key": event_key, "duplicate": True, "status": row.get("status", "UNKNOWN")}
    finally:
        _close(cur, conn)

    logger.info("Event queued | %s | trigger=%s", event_key, event_type)
    log_metric("automation_queued", event_key=event_key, event_type=event_type, source=source)
    AGENT.wake()
    return {"event_key": event_key, "duplicate": False, "status": "PENDING"}


def emit_event(event_type: str, payload: dict, event_id: str) -> None:
    """Called by our own banking workflow. Must never break the banking operation itself."""
    if not AUTOMATION_ENABLED:
        return
    try:
        enqueue_event("internal", event_type, payload, event_id)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not emit event %s (%s): %s", event_type, event_id, exc)


# ----------------------------------------------------------------------------- the agent (workers)
def _backoff_seconds(attempt: int) -> float:
    base = min(BACKOFF_BASE * (2 ** max(attempt - 1, 0)), BACKOFF_CAP)
    return round(base * random.uniform(0.8, 1.2), 3)  # jitter: many failed events never retry in lock-step


class AutomationAgent:
    def __init__(self) -> None:
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._wake = threading.Event()

    def start(self, workers: int = WORKERS) -> None:
        if self._threads:
            return
        self._stop.clear()
        for i in range(max(workers, 1)):
            t = threading.Thread(target=self._loop, name=f"automation-worker-{i + 1}", daemon=True)
            t.start()
            self._threads.append(t)
        logger.info("Automation agent started with %d worker(s)", len(self._threads))

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        for t in self._threads:
            t.join(timeout=5)
        self._threads.clear()
        logger.info("Automation agent stopped")

    def wake(self) -> None:
        self._wake.set()

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                ev = self._claim()
            except Exception as exc:  # noqa: BLE001 - DB down: keep the worker alive
                logger.error("Automation claim failed: %s", exc)
                ev = None
                self._stop.wait(POLL_SEC * 2)
            if ev is None:
                self._wake.wait(POLL_SEC)
                self._wake.clear()
                continue
            self._process(ev)

    def _claim(self) -> Optional[dict]:
        conn = _conn()
        cur = None
        try:
            cur = conn.cursor(dictionary=True)
            cur.execute(
                """
                SELECT id FROM automation_events
                WHERE (status IN ('PENDING', 'RETRY') AND next_attempt_at <= NOW(6))
                   OR (status = 'PROCESSING' AND locked_at < DATE_SUB(NOW(6), INTERVAL %s SECOND))
                ORDER BY next_attempt_at, id
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """,
                (STALE_SEC,),
            )
            row = cur.fetchone()
            if not row:
                conn.rollback()
                return None
            cur.execute(
                "UPDATE automation_events SET status = 'PROCESSING', locked_at = NOW(6), attempts = attempts + 1 WHERE id = %s",
                (row["id"],),
            )
            cur.execute("SELECT * FROM automation_events WHERE id = %s", (row["id"],))
            ev = cur.fetchone()
            conn.commit()
            return ev
        finally:
            _close(cur, conn)

    def _process(self, ev: dict) -> None:
        token = request_id_var.set(ev["event_key"])
        try:
            with Timer() as t:
                logger.info("Agent picked event | %s | trigger=%s | attempt %s/%s",
                            ev["event_key"], ev["event_type"], ev["attempts"], ev["max_attempts"])
                try:
                    results = self._run_workflow(ev)
                except Exception as exc:  # noqa: BLE001
                    self._on_failure(ev, exc)
                    return
                self._mark_done(ev, results)
                log_metric("automation_done", event_key=ev["event_key"], event_type=ev["event_type"],
                           attempts=ev["attempts"], ms=t.ms)
        finally:
            request_id_var.reset(token)

    def _run_workflow(self, ev: dict) -> dict:
        wf = TRIGGERS.get(ev["event_type"])
        if not wf:
            raise PermanentError(f"No workflow registered for '{ev['event_type']}'.")
        payload = json.loads(ev["payload"])
        done: dict[str, Any] = json.loads(ev["steps_done"] or "{}")
        for step in wf.steps:
            if step.name in done:  # finished in an earlier attempt -> never run again
                logger.info("Step '%s' already done, skipping", step.name)
                continue
            logger.info("Running step '%s' of %s", step.name, wf.name)
            ctx = Ctx(ev["event_key"], ev["event_type"], payload, ev["attempts"], done)
            done[step.name] = step.fn(ctx) or {}
            self._save_progress(ev["id"], done)
        return done

    def _save_progress(self, event_id: int, done: dict) -> None:
        conn = _conn()
        cur = None
        try:
            cur = conn.cursor()
            cur.execute("UPDATE automation_events SET steps_done = %s WHERE id = %s", (json.dumps(done), event_id))
            conn.commit()
        finally:
            _close(cur, conn)

    def _mark_done(self, ev: dict, results: dict) -> None:
        conn = _conn()
        cur = None
        try:
            cur = conn.cursor()
            cur.execute(
                "UPDATE automation_events SET status = 'DONE', result = %s, locked_at = NULL, last_error = NULL WHERE id = %s",
                (json.dumps(results), ev["id"]),
            )
            conn.commit()
            logger.info("Event DONE | %s", ev["event_key"])
        finally:
            _close(cur, conn)

    def _on_failure(self, ev: dict, exc: Exception) -> None:
        permanent = isinstance(exc, (PermanentError, ValueError, KeyError, TypeError))
        kind = "PERMANENT" if permanent else "TRANSIENT"
        history = json.loads(ev["error_history"] or "[]")
        history.append({"attempt": ev["attempts"], "type": kind, "error": f"{type(exc).__name__}: {exc}"[:300],
                        "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        err = history[-1]["error"]
        exhausted = ev["attempts"] >= ev["max_attempts"]
        conn = _conn()
        cur = None
        try:
            cur = conn.cursor()
            if permanent or exhausted:
                reason = "PERMANENT_ERROR" if permanent else "MAX_RETRIES"
                cur.execute(
                    """
                    INSERT INTO automation_dlq (event_key, source, event_type, payload, attempts, reason, last_error, error_history, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'DEAD')
                    ON DUPLICATE KEY UPDATE attempts = VALUES(attempts), reason = VALUES(reason),
                        last_error = VALUES(last_error), error_history = VALUES(error_history),
                        status = 'DEAD', replayed_at = NULL, failed_at = CURRENT_TIMESTAMP
                    """,
                    (ev["event_key"], ev["source"], ev["event_type"], ev["payload"], ev["attempts"], reason,
                     err, json.dumps(history)),
                )
                cur.execute(
                    "UPDATE automation_events SET status = 'DEAD', last_error = %s, error_history = %s, locked_at = NULL WHERE id = %s",
                    (err, json.dumps(history), ev["id"]),
                )
                conn.commit()
                logger.error("Event moved to DLQ | %s | reason=%s | %s", ev["event_key"], reason, err)
                log_metric("automation_dlq", event_key=ev["event_key"], reason=reason, attempts=ev["attempts"])
            else:
                delay = _backoff_seconds(ev["attempts"])
                cur.execute(
                    """
                    UPDATE automation_events
                    SET status = 'RETRY', last_error = %s, error_history = %s, locked_at = NULL,
                        next_attempt_at = DATE_ADD(NOW(6), INTERVAL %s MICROSECOND)
                    WHERE id = %s
                    """,
                    (err, json.dumps(history), int(delay * 1_000_000), ev["id"]),
                )
                conn.commit()
                logger.warning("Event will RETRY in %.1fs | %s | attempt %s/%s | %s",
                               delay, ev["event_key"], ev["attempts"], ev["max_attempts"], err)
                log_metric("automation_retry", event_key=ev["event_key"], attempt=ev["attempts"], delay_sec=delay)
        finally:
            _close(cur, conn)


AGENT = AutomationAgent()


def init_automation() -> None:
    init_automation_tables()
    if AUTOMATION_ENABLED:
        AGENT.start()
    else:
        logger.warning("AUTOMATION_ENABLED=false: events are queued but no worker runs")


def shutdown_automation() -> None:
    AGENT.stop()


# ----------------------------------------------------------------------------- read / admin API
def get_status() -> dict:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT status, COUNT(*) AS n FROM automation_events GROUP BY status")
        counts = {"PENDING": 0, "PROCESSING": 0, "RETRY": 0, "DONE": 0, "DEAD": 0}
        counts.update({r["status"]: int(r["n"]) for r in cur.fetchall()})
        cur.execute("SELECT COUNT(*) AS n FROM automation_dlq WHERE status = 'DEAD'")
        dead = int(cur.fetchone()["n"])
    finally:
        _close(cur, conn)
    return {
        "worker_running": AGENT.running, "workers": len(AGENT._threads), "counts": counts, "dlq_open": dead,
        "config": {"max_attempts": MAX_ATTEMPTS, "backoff_base_sec": BACKOFF_BASE, "backoff_cap_sec": BACKOFF_CAP,
                   "visibility_timeout_sec": STALE_SEC},
        "workflows": [{"name": w.name, "trigger": w.trigger, "steps": [s.name for s in w.steps],
                       "description": w.description} for w in WORKFLOWS],
    }


def list_events(status: Optional[str] = None, limit: int = 25) -> list[dict]:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        sql = ("SELECT id, event_key, source, event_type, payload, status, attempts, max_attempts, next_attempt_at, "
               "steps_done, last_error, created_at, updated_at FROM automation_events")
        args: tuple = ()
        if status:
            sql += " WHERE status = %s"
            args = (status.upper(),)
        cur.execute(sql + " ORDER BY id DESC LIMIT %s", args + (max(1, min(limit, 200)),))
        return [_clean(r) for r in cur.fetchall()]
    finally:
        _close(cur, conn)


def get_event(event_key: str) -> Optional[dict]:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM automation_events WHERE event_key = %s", (event_key,))
        return _clean(cur.fetchone())
    finally:
        _close(cur, conn)


def list_dlq(limit: int = 50) -> list[dict]:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM automation_dlq ORDER BY id DESC LIMIT %s", (max(1, min(limit, 200)),))
        return [_clean(r) for r in cur.fetchall()]
    finally:
        _close(cur, conn)


def list_actions(limit: int = 25) -> list[dict]:
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM automation_actions ORDER BY id DESC LIMIT %s", (max(1, min(limit, 200)),))
        return [_clean(r) for r in cur.fetchall()]
    finally:
        _close(cur, conn)


def replay_dead_event(event_key: str) -> dict:
    """Operator fixed the cause -> put a DLQ event back on the queue.

    Steps that already finished are kept and skipped; the ledger idempotency key stops double credits.
    """
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT id, status, error_history FROM automation_events WHERE event_key = %s FOR UPDATE", (event_key,))
        row = cur.fetchone()
        if not row:
            conn.rollback()
            raise LookupError(f"Event '{event_key}' not found.")
        if row["status"] != "DEAD":
            conn.rollback()
            raise ValueError(f"Event '{event_key}' is {row['status']}, only DEAD events can be replayed.")
        history = json.loads(row["error_history"] or "[]")
        history.append({"attempt": 0, "type": "REPLAY", "error": "Replayed from DLQ by operator",
                        "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        cur.execute(
            "UPDATE automation_events SET status = 'PENDING', attempts = 0, next_attempt_at = NOW(6), "
            "locked_at = NULL, error_history = %s WHERE id = %s",
            (json.dumps(history), row["id"]),
        )
        cur.execute("UPDATE automation_dlq SET status = 'REPLAYED', replayed_at = NOW() WHERE event_key = %s", (event_key,))
        conn.commit()
    finally:
        _close(cur, conn)
    logger.info("DLQ event replayed | %s", event_key)
    log_metric("automation_replay", event_key=event_key)
    AGENT.wake()
    return {"event_key": event_key, "status": "PENDING"}


def create_stuck_demo_event() -> dict:
    """Demo only: fake a worker that crashed. The event stays PROCESSING with an old lock time,
    so the agent must detect it, reclaim it and finish it (at-least-once delivery)."""
    key = f"simulate:stuck-{int(time.time())}"
    conn = _conn()
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO automation_events (event_key, source, event_type, payload, status, attempts, max_attempts,
                                           next_attempt_at, locked_at, steps_done, error_history)
            VALUES (%s, 'simulate', 'demo.flaky', '{"fail_times": 0}', 'PROCESSING', 1, %s,
                    NOW(6), DATE_SUB(NOW(6), INTERVAL %s SECOND), '{}', '[]')
            """,
            (key, MAX_ATTEMPTS, STALE_SEC + 60),
        )
        conn.commit()
    finally:
        _close(cur, conn)
    AGENT.wake()
    return {"event_key": key, "status": "PROCESSING"}
