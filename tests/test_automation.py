"""End-to-end test of the 5 automation points against a RUNNING server.

    1. python main.py                       (in one terminal)
    2. python tests/test_automation.py      (in another terminal, from the banking/ folder)

Options:  --skip-slow   skips the "retries exhausted -> DLQ" test (takes ~15 x AUTOMATION_BACKOFF_BASE seconds)
Env    :  BASE_URL (default http://127.0.0.1:8000), WEBHOOK_SECRET (or put it in .env)
Only needs the Python standard library + python-dotenv + mysql-connector (already in requirements.txt).
"""
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import string
import sys
import threading
import time
import urllib.error
import urllib.request

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
ENV = {**dotenv_values(ROOT / ".env"), **os.environ}
BASE = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SECRET = ENV.get("WEBHOOK_SECRET", "")
SKIP_SLOW = "--skip-slow" in sys.argv
RUN = "".join(random.choices(string.ascii_uppercase + string.digits, k=5))  # unique ids -> safe to re-run

passed, failed = [], []


def check(name: str, cond: bool, detail: str = "") -> bool:
    (passed if cond else failed).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {detail}" if detail and not cond else ""))
    return cond


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def http(method, path, body=None, headers=None, raw: bytes = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            txt = r.read().decode()
            return r.status, (json.loads(txt) if txt else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode()
        try:
            return e.code, json.loads(txt)
        except ValueError:
            return e.code, {"raw": txt}


def sign(raw: bytes, secret: str = None) -> str:
    return "sha256=" + hmac.new((secret or SECRET).encode(), raw, hashlib.sha256).hexdigest()


def webhook(body: dict = None, raw: bytes = None, secret: str = None, signed: bool = True, source="upi", event_id=None):
    raw = raw if raw is not None else json.dumps(body).encode()
    headers = {"X-Signature": sign(raw, secret)} if signed else {}
    if event_id:
        headers["X-Event-ID"] = event_id
    return http("POST", f"/webhooks/{source}", headers=headers, raw=raw)


def pay(event_id, account, amount, ref=None):
    return {"event_id": event_id, "event_type": "payment.received",
            "data": {"account_id": account, "amount": amount, "reference": ref or f"REF-{event_id}"}}


def wait_event(key, statuses, timeout=20):
    end, ev = time.time() + timeout, {}
    while time.time() < end:
        s, ev = http("GET", f"/automation/events/{key}")
        if s == 200 and ev.get("status") in statuses:
            return ev
        time.sleep(0.25)
    return ev


def open_acct(suffix, deposit):
    aid = f"T{RUN}{suffix}"
    s, r = http("POST", "/accounts/open", {"account_id": aid, "holder_name": f"Test {suffix}",
                                           "initial_deposit": deposit, "thread_id": f"open-{aid}"})
    assert s == 200, f"cannot open {aid}: {r}"
    return aid


def balance(aid):
    _, r = http("GET", "/accounts")
    return next(a["balance"] for a in r["accounts"] if a["account_id"] == aid)


def actions_of(key):
    _, r = http("GET", "/automation/actions?limit=200")
    return [a for a in r["actions"] if a["event_key"] == key]


def transfer(frm, to, amount, tid):
    http("POST", "/transfers/start", {"thread_id": tid, "from_account": frm, "to_account": to, "amount": amount})
    http("POST", "/transfers/resume", {"thread_id": tid, "stage": "CUSTOMER", "decision": "yes"})
    return http("POST", "/transfers/resume", {"thread_id": tid, "stage": "BANK", "decision": "yes"})[1]


# ---------------------------------------------------------------------------------------------
def main() -> int:
    print(f"Server: {BASE} | run id: {RUN}")
    s, st = http("GET", "/automation/status")
    if s != 200 or not st.get("worker_running"):
        print("Server is not running or the agent is stopped (AUTOMATION_ENABLED=false?). Start: python main.py")
        return 2
    if not SECRET:
        print("WEBHOOK_SECRET is missing. Put it in .env (same value the server uses).")
        return 2
    base_sec = st["config"]["backoff_base_sec"]
    max_att = st["config"]["max_attempts"]

    # ============ 1. Event-triggered automation agent (internal triggers) ============
    section("1. EVENT-TRIGGERED AGENT: banking actions trigger workflows")
    a = open_acct("A", 10000)
    ev = wait_event(f"internal:open:open-{a}", {"DONE", "DEAD"})
    check("account.opened event created and DONE", ev.get("status") == "DONE", str(ev.get("status")))
    refs = {x["action_ref"] for x in actions_of(f"internal:open:open-{a}")}
    check("welcome SMS + KYC follow-up task created", {"welcome", "kyc_followup"} <= refs, str(refs))

    b = open_acct("B", 100)
    tid = f"tx-{RUN}-1"
    out = transfer(a, b, 2500.75, tid)
    check("transfer completed (2 approvals)", out.get("status") == "COMPLETED", str(out.get("reaction")))
    ev = wait_event(f"internal:transfer:{tid}", {"DONE", "DEAD"})
    check("transfer.completed event DONE with 3 steps",
          ev.get("status") == "DONE" and list(ev.get("steps_done", {})) == ["notify_both", "fraud_screen", "low_balance_check"],
          str(ev.get("steps_done")))
    refs = {x["action_ref"] for x in actions_of(f"internal:transfer:{tid}")}
    check("sender + receiver notified", {"notify_sender", "notify_receiver"} <= refs, str(refs))

    big = open_acct("C", 2000000)
    tid = f"tx-{RUN}-2"
    transfer(big, b, 1500000, tid)
    ev = wait_event(f"internal:transfer:{tid}", {"DONE", "DEAD"})
    check("15 lakh transfer -> fraud_screen flagged", ev.get("steps_done", {}).get("fraud_screen", {}).get("flagged") is True)
    check("HIGH severity alert recorded",
          any(x["severity"] == "HIGH" for x in actions_of(f"internal:transfer:{tid}")))
    tid = f"tx-{RUN}-3"
    transfer(a, b, balance(a) - 500, tid)  # leaves Rs.500 -> below Rs.1000
    ev = wait_event(f"internal:transfer:{tid}", {"DONE", "DEAD"})
    check("balance < Rs.1000 -> low_balance alert", ev.get("steps_done", {}).get("low_balance_check", {}).get("low") is True)

    s, _ = http("DELETE", f"/accounts/{b}?thread_id=del-{RUN}")
    ev = wait_event(f"internal:close:del-{RUN}", {"DONE", "DEAD"})
    check("account.closed event DONE", s == 200 and ev.get("status") == "DONE", str(ev.get("status")))

    # ============ 2. Listen to webhook and queue ============
    section("2. WEBHOOK LISTENER + QUEUE: security and validation")
    w = open_acct("W", 1000)
    good = pay(f"evt-{RUN}-1", w, 500.50)
    t0 = time.time()
    s, r = webhook(good)
    ms = round((time.time() - t0) * 1000)
    check("valid signed webhook -> 202 queued", s == 202 and r.get("status") == "PENDING", f"{s} {r}")
    check(f"webhook answers fast (queue, not inline work): {ms} ms", ms < 1500, f"{ms} ms")
    raw = json.dumps(good).encode()
    check("no signature -> 401", http("POST", "/webhooks/upi", raw=raw)[0] == 401)
    check("wrong secret -> 401", webhook(raw=raw, secret="wrong-secret")[0] == 401)
    tampered = json.dumps(pay(f"evt-{RUN}-t", w, 999999)).encode()
    s, _ = http("POST", "/webhooks/upi", raw=tampered, headers={"X-Signature": sign(raw)})
    check("body changed after signing -> 401", s == 401)
    check("unknown trigger -> 422", webhook({"event_id": "x1", "event_type": "nope.nope", "data": {}})[0] == 422)
    check("negative amount -> 422", webhook(pay(f"e-{RUN}-n", w, -5))[0] == 422)
    check("3 decimal places -> 422", webhook(pay(f"e-{RUN}-d", w, 1.234))[0] == 422)
    check("missing reference -> 422",
          webhook({"event_id": "x2", "event_type": "payment.received", "data": {"account_id": w, "amount": 5}})[0] == 422)
    check("body not JSON -> 400", webhook(raw=b"hello world")[0] == 400)
    check("bad source name -> 400", webhook(good, source="Bad_Source")[0] == 400)
    check("oversize body (70 KB) -> 413", webhook(raw=json.dumps({"x": "a" * 70000}).encode())[0] == 413)

    # ============ 3. Executes workflows of triggers ============
    section("3. WORKFLOW EXECUTION: steps run, money moves")
    ev = wait_event(f"upi:evt-{RUN}-1", {"DONE", "DEAD"})
    check("webhook event DONE", ev.get("status") == "DONE", str(ev.get("last_error")))
    check("steps credit_account > notify_customer > large_credit_review ran in order",
          list(ev.get("steps_done", {})) == ["credit_account", "notify_customer", "large_credit_review"])
    check("balance = 1000 + 500.50", abs(balance(w) - 1500.50) < 0.001, str(balance(w)))
    _, tx = http("GET", "/transactions")
    check("ledger has a WEBHOOK_CREDIT entry",
          any(t["txn_type"] == "WEBHOOK_CREDIT" and t["to_account"] == w for t in tx["transactions"]))
    webhook(pay(f"evt-{RUN}-big", w, 1000000))
    ev = wait_event(f"upi:evt-{RUN}-big", {"DONE", "DEAD"})
    check("Rs.10 lakh credit -> large_credit HIGH alert",
          any(x["action_ref"] == "large_credit" and x["severity"] == "HIGH" for x in actions_of(f"upi:evt-{RUN}-big")))

    # ============ 4. Idempotent execution ============
    section("4. IDEMPOTENCY: same event never executes twice")
    before = balance(w)
    s, r = webhook(good)
    check("same event_id again -> 200 duplicate=true", s == 200 and r.get("duplicate") is True, f"{s} {r}")
    s, r = webhook(pay(f"evt-{RUN}-1", w, 99999))  # same id, different amount: first one wins
    check("same event_id with different body -> still duplicate", s == 200 and r.get("duplicate") is True)
    time.sleep(1)
    check("balance unchanged after duplicates", abs(balance(w) - before) < 0.001)

    par = pay(f"evt-{RUN}-par", w, 10)
    codes = []
    ts = [threading.Thread(target=lambda: codes.append(webhook(par)[0])) for _ in range(10)]
    [t.start() for t in ts]; [t.join() for t in ts]
    check("10 parallel identical webhooks -> exactly one 202", codes.count(202) == 1 and codes.count(200) == 9, str(sorted(codes)))
    wait_event(f"upi:evt-{RUN}-par", {"DONE"})
    check("...and money credited exactly once (+10)", abs(balance(w) - (before + 10)) < 0.001, str(balance(w) - before))

    nid = {"event_type": "payment.received", "data": {"account_id": w, "amount": 3, "reference": f"NOID-{RUN}"}}
    s1, r1 = webhook(nid); s2, r2 = webhook(nid)
    check("no event_id: same body is de-duplicated by content hash", s1 == 202 and s2 == 200 and r2["duplicate"])

    b2 = open_acct("D", 5000)
    tid = f"tx-{RUN}-dbl"
    sa = http("POST", "/transfers/start", {"thread_id": tid, "from_account": a, "to_account": b2, "amount": 1})[1]
    sb = http("POST", "/transfers/start", {"thread_id": tid, "from_account": a, "to_account": b2, "amount": 1})[1]
    check("transfer start twice with same thread_id -> replay", sb.get("idempotent_replay") is True)
    s, _ = http("POST", "/transfers/start", {"thread_id": tid, "from_account": a, "to_account": b2, "amount": 2})
    check("same thread_id, different amount -> 409 conflict", s == 409)
    r1 = http("POST", "/transfers/resume", {"thread_id": tid, "stage": "CUSTOMER", "decision": "yes"})[1]
    r2 = http("POST", "/transfers/resume", {"thread_id": tid, "stage": "CUSTOMER", "decision": "yes"})[1]
    check("double-click on CUSTOMER approve is ignored (still waiting for BANK)",
          r2.get("idempotent_replay") is True and r2.get("waiting_for") == "BANK")

    # ============ 5. Retry + DLQ ============
    section("5. RETRY WITH BACKOFF + DEAD LETTER QUEUE")
    t0 = time.time()
    s, r = http("POST", "/automation/simulate", {"fail_times": 2})
    ev = wait_event(r["event_key"], {"DONE", "DEAD"}, timeout=base_sec * 10 + 15)
    took = time.time() - t0
    check("fails twice then succeeds on attempt 3", ev.get("status") == "DONE" and ev.get("attempts") == 3, str(ev.get("attempts")))
    hist = [h["type"] for h in ev.get("error_history", [])]
    check("error history = 2 transient failures", hist == ["TRANSIENT", "TRANSIENT"], str(hist))
    check(f"backoff really waited (>= {0.8 * 3 * base_sec:.1f}s, took {took:.1f}s)", took >= 0.8 * 3 * base_sec * 0.9)
    prep = [x for x in actions_of(r["event_key"]) if x["action_ref"] == "prepare"]
    check("step 1 ran only once (finished steps are skipped on retry)", len(prep) == 1, str(len(prep)))

    s, r = http("POST", "/automation/simulate", {"permanent": True})
    ev = wait_event(r["event_key"], {"DEAD"}, 15)
    check("permanent error -> DLQ immediately (1 attempt, no retries)", ev.get("status") == "DEAD" and ev.get("attempts") == 1)
    _, dlq = http("GET", "/automation/dlq")
    row = next((d for d in dlq["dead_letters"] if d["event_key"] == r["event_key"]), {})
    check("DLQ row has reason PERMANENT_ERROR", row.get("reason") == "PERMANENT_ERROR", str(row.get("reason")))

    ghost = f"G{RUN}X"
    webhook(pay(f"evt-{RUN}-ghost", ghost, 77))
    ev = wait_event(f"upi:evt-{RUN}-ghost", {"DEAD"}, 15)
    check("credit to non-existing account -> DLQ", ev.get("status") == "DEAD", str(ev.get("last_error")))
    http("POST", "/accounts/open", {"account_id": ghost, "holder_name": "Ghost", "initial_deposit": 0, "thread_id": f"open-{ghost}"})
    s, _ = http("POST", "/automation/dlq/replay", {"event_key": f"upi:evt-{RUN}-ghost"})
    check("replay from DLQ accepted", s == 200)
    ev = wait_event(f"upi:evt-{RUN}-ghost", {"DONE", "DEAD"}, 15)
    check("replayed event now DONE", ev.get("status") == "DONE", str(ev.get("last_error")))
    check("ghost account credited exactly Rs.77", abs(balance(ghost) - 77) < 0.001, str(balance(ghost)))
    check("replaying a non-DEAD event is refused (400)",
          http("POST", "/automation/dlq/replay", {"event_key": f"upi:evt-{RUN}-ghost"})[0] == 400)
    _, dlq = http("GET", "/automation/dlq")
    row = next((d for d in dlq["dead_letters"] if d["event_key"] == f"upi:evt-{RUN}-ghost"), {})
    check("DLQ row marked REPLAYED", row.get("status") == "REPLAYED", str(row.get("status")))
    check("replay of unknown event -> 404", http("POST", "/automation/dlq/replay", {"event_key": "upi:does-not-exist"})[0] == 404)

    if SKIP_SLOW:
        print("  (skipped) retries exhausted -> DLQ [--skip-slow]")
    else:
        print(f"  ... waiting for {max_att} attempts (about {15 * base_sec:.0f}s) ...")
        s, r = http("POST", "/automation/simulate", {"fail_times": 20})
        ev = wait_event(r["event_key"], {"DEAD"}, timeout=base_sec * 15 * 1.4 + 20)
        check(f"fails every time -> DEAD after {max_att} attempts", ev.get("status") == "DEAD" and ev.get("attempts") == max_att,
              f"{ev.get('status')} {ev.get('attempts')}")
        _, dlq = http("GET", "/automation/dlq")
        row = next((d for d in dlq["dead_letters"] if d["event_key"] == r["event_key"]), {})
        check("DLQ reason MAX_RETRIES", row.get("reason") == "MAX_RETRIES", str(row.get("reason")))

    # crash recovery (needs direct DB access)
    try:
        import mysql.connector
        cn = mysql.connector.connect(host=ENV.get("MYSQL_HOST", "localhost"), port=int(ENV.get("MYSQL_PORT", 3306)),
                                     user=ENV.get("MYSQL_USER", "root"), password=ENV.get("MYSQL_PASSWORD", "Root@12345"),
                                     database=ENV.get("MYSQL_DATABASE", "regexbankjaipur"))
        cu = cn.cursor()
        key = f"simulate:crashed-{RUN}"
        cu.execute("INSERT INTO automation_events (event_key,source,event_type,payload,status,attempts,max_attempts,"
                   "next_attempt_at,locked_at,steps_done,error_history) VALUES (%s,'simulate','demo.flaky','{\"fail_times\":0}',"
                   "'PROCESSING',1,5,NOW(6),DATE_SUB(NOW(6),INTERVAL 10 MINUTE),'{}','[]')", (key,))
        cn.commit(); cn.close()
        ev = wait_event(key, {"DONE"}, 20)
        check("worker crashed mid-event -> stuck PROCESSING event is reclaimed and finished",
              ev.get("status") == "DONE" and ev.get("attempts") == 2, f"{ev.get('status')} {ev.get('attempts')}")
    except Exception as exc:  # noqa: BLE001
        print(f"  (skipped) crash-recovery test: {exc}")

    print(f"\nRESULT: {len(passed)} passed, {len(failed)} failed")
    for f in failed:
        print("  FAILED:", f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
