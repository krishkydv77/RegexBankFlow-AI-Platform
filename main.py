from contextlib import asynccontextmanager
from decimal import Decimal
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
from typing import Literal, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator
import uvicorn

import automation
from banking import (
    IdempotencyConflict,
    ThreadNotFound,
    blank_state,
    get_thread_checkpoints,
    get_thread_status,
    invoke_banking_action,
    resume_banking_action,
)
from chatbot import rag
from logger import Timer, log_metric, logger, request_id_var
from sql import init_db, list_accounts_from_db, list_transactions_from_db

BASE_DIR = Path(__file__).resolve().parent
MAX_AMOUNT = 999_999_999.99
ID_RE = re.compile(r"^[A-Z0-9_-]{3,32}$")
THREAD_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Regex Bank, Jaipur Startup: MySQL + FAISS knowledge base ===")
    init_db()
    automation.init_automation()  # tables + background worker agent (queue consumer)
    try:
        rag.init_knowledge_base()  # loads saved FAISS indexes + warms up the embedder
    except Exception as exc:  # noqa: BLE001 - banking must still work if the chatbot cannot start
        logger.error("Chatbot knowledge base failed to start: %s", exc)
    logger.info("=== Regex Bank, Jaipur Ready on http://127.0.0.1:8000 ===")
    yield
    automation.shutdown_automation()
    logger.info("=== Regex Bank, Jaipur Shutdown ===")


app = FastAPI(title="Regex Bank, Jaipur — AI Banking & RAG Portal", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # "*" together with credentials is invalid/unsafe
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:8]}"
    token = request_id_var.set(req_id)
    logger.info("HTTP IN  -> %s %s", request.method, request.url.path)
    with Timer() as t:
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            logger.info("HTTP OUT <- %s %s | status=%s | ms=%s", request.method, request.url.path, response.status_code, t.ms)
            log_metric("api_request", method=request.method, path=request.url.path,
                       status_code=response.status_code, ms=t.ms)
            return response
        except Exception as exc:
            logger.exception("HTTP ERR <- %s %s | ms=%s | err=%s", request.method, request.url.path, t.ms, exc)
            raise
        finally:
            request_id_var.reset(token)


# ----------------------------------------------------------------------------- validation helpers
def _money(v: float) -> float:
    """Any amount is fine (e.g. 23456.10000, 10012, 0.5) as long as it has at most 2 real decimals."""
    d = Decimal(str(v))
    if d != d.quantize(Decimal("0.01")):
        raise ValueError("Amount can have at most 2 decimal places (paise).")
    return float(d)


def _thread(v: str) -> str:
    if not THREAD_RE.match(v):
        raise ValueError("thread_id may contain only letters, digits, '-' and '_' (max 64).")
    return v


def _account_id(v: str) -> str:
    v = v.strip().upper()
    if not ID_RE.match(v):
        raise ValueError("Account ID must be 3-32 characters: letters, digits, '-' or '_'.")
    return v


class OpenAccountRequest(BaseModel):
    thread_id: str = Field(default_factory=lambda: f"acc-{uuid.uuid4().hex[:6]}")
    account_id: str
    holder_name: str = Field(..., min_length=2, max_length=120)
    phone: str = ""
    email: str = ""
    branch: str = "MI Road, Jaipur"
    account_type: Literal["SAVINGS", "CURRENT"] = "SAVINGS"
    initial_deposit: float = Field(..., ge=0, le=MAX_AMOUNT)

    _t = field_validator("thread_id")(_thread)
    _a = field_validator("account_id")(_account_id)
    _m = field_validator("initial_deposit")(_money)

    @field_validator("account_type", mode="before")
    @classmethod
    def _upper(cls, v):
        return str(v).strip().upper()

    @field_validator("holder_name", "branch")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @field_validator("phone")
    @classmethod
    def _phone(cls, v: str) -> str:
        v = re.sub(r"[\s-]", "", v)
        if v and not re.fullmatch(r"\+?\d{10,13}", v):
            raise ValueError("Mobile number must have 10-13 digits.")
        return v

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip()
        if v and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", v):
            raise ValueError("Invalid email address.")
        return v


class StartTransferRequest(BaseModel):
    thread_id: str = Field(default_factory=lambda: f"txn-{uuid.uuid4().hex[:6]}")
    from_account: str
    to_account: str
    amount: float = Field(..., gt=0, le=MAX_AMOUNT)  # no "nearest multiple" rule; balance is checked in the workflow

    _t = field_validator("thread_id")(_thread)
    _f = field_validator("from_account", "to_account")(_account_id)
    _m = field_validator("amount")(_money)

    @model_validator(mode="after")
    def _different(self):
        if self.from_account == self.to_account:
            raise ValueError("Sender and receiver account cannot be the same.")
        return self


class ResumeApprovalRequest(BaseModel):
    thread_id: str
    stage: Literal["CUSTOMER", "BANK"]  # which approval the screen was showing (stops double-click mix-ups)
    decision: Literal["yes", "no"]

    _t = field_validator("thread_id")(_thread)


class ChatAskRequest(BaseModel):
    chat_thread_id: str = Field(default_factory=lambda: f"chat-{uuid.uuid4().hex[:6]}")
    session_id: Optional[str] = None
    query: str = Field(..., min_length=1, max_length=500)

    _t = field_validator("chat_thread_id")(_thread)

    @field_validator("query")
    @classmethod
    def _q(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Question is empty.")
        return v

    @field_validator("session_id")
    @classmethod
    def _s(cls, v):
        return _thread(v) if v else v


class ChatResumeRequest(BaseModel):
    chat_thread_id: str
    decision: Literal["yes", "no"]

    _t = field_validator("chat_thread_id")(_thread)


class ReplayRequest(BaseModel):
    event_key: str = Field(..., min_length=3, max_length=160)


def _call(fn, *args, **kwargs):
    """Map errors to proper HTTP codes; never leak DB internals to the browser."""
    try:
        return fn(*args, **kwargs)
    except (IdempotencyConflict, rag.IdempotencyConflict) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ThreadNotFound, rag.ThreadNotFound, LookupError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unhandled error in %s: %s", getattr(fn, "__name__", fn), exc)
        raise HTTPException(status_code=500, detail="Internal error. Please try again.") from exc


# ----------------------------------------------------------------------------- routes
@app.get("/")
def serve_frontend():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/accounts/open")
def open_account(req: OpenAccountRequest):
    logger.info("Endpoint /accounts/open | account_id=%s | thread=%s", req.account_id, req.thread_id)
    payload = blank_state(
        action="open_account", account_id=req.account_id, holder_name=req.holder_name, phone=req.phone,
        email=req.email, branch=req.branch, account_type=req.account_type, initial_deposit=req.initial_deposit,
    )
    return _call(invoke_banking_action, req.thread_id, payload)


@app.delete("/accounts/{account_id}")
def delete_account(account_id: str, thread_id: str = ""):
    try:
        aid = _account_id(account_id)
        tid = _thread(thread_id) if thread_id else f"del-{uuid.uuid4().hex[:6]}"
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info("Endpoint DELETE /accounts/%s | thread=%s", aid, tid)
    return _call(invoke_banking_action, tid, blank_state(action="delete_account", account_id=aid))


@app.get("/accounts")
def get_accounts():
    return {"accounts": _call(list_accounts_from_db)}


@app.get("/transactions")
def get_transactions():
    return {"transactions": _call(list_transactions_from_db)}


@app.post("/transfers/start")
def start_transfer(req: StartTransferRequest):
    logger.info("Endpoint /transfers/start | thread=%s | %s -> %s | ₹%s",
                req.thread_id, req.from_account, req.to_account, req.amount)
    payload = blank_state(
        action="transfer", from_account=req.from_account, to_account=req.to_account, amount=req.amount,
        current_approval_stage="WAITING_CUSTOMER",
        last_reaction="Transfer initiated. Validating balance before approvals.",
    )
    return _call(invoke_banking_action, req.thread_id, payload)


@app.post("/transfers/resume")
def resume_transfer(req: ResumeApprovalRequest):
    logger.info("Endpoint /transfers/resume | thread=%s | stage=%s | decision=%s", req.thread_id, req.stage, req.decision)
    return _call(resume_banking_action, req.thread_id, req.decision, req.stage)


@app.get("/transfers/{thread_id}")
def transfer_status(thread_id: str):
    return _call(get_thread_status, _thread(thread_id))


@app.get("/checkpoints/{thread_id}")
def checkpoints(thread_id: str):
    return {"thread_id": thread_id, "checkpoints": _call(get_thread_checkpoints, thread_id)}


@app.post("/chatbot/ask")
def chatbot_ask(req: ChatAskRequest):
    logger.info("Endpoint /chatbot/ask | thread=%s", req.chat_thread_id)
    return _call(rag.ask_bank_chatbot, chat_thread_id=req.chat_thread_id, query=req.query, session_id=req.session_id)


@app.post("/chatbot/resume")
def chatbot_resume(req: ChatResumeRequest):
    logger.info("Endpoint /chatbot/resume | thread=%s | decision=%s", req.chat_thread_id, req.decision)
    return _call(rag.resume_bank_chatbot, chat_thread_id=req.chat_thread_id, decision=req.decision)


# ----------------------------------------------------------------------------- webhook + automation agent
SOURCE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,38}$")
MAX_WEBHOOK_BYTES = 64 * 1024


def _ingest_webhook(source: str, body: bytes, signature: str,
                    event_id_hdr: Optional[str], event_type_hdr: Optional[str]) -> tuple[int, dict]:
    """Whole webhook pipeline: signature -> JSON -> validation -> queue. Raises HTTPException on rejection."""
    if not SOURCE_RE.match(source):
        raise HTTPException(status_code=400, detail="Invalid webhook source name.")
    secret = os.getenv("WEBHOOK_SECRET", "")
    if not secret:  # fail closed: an unsigned webhook endpoint could credit money
        raise HTTPException(status_code=503, detail="WEBHOOK_SECRET is not configured on the server.")
    if len(body) > MAX_WEBHOOK_BYTES:
        raise HTTPException(status_code=413, detail="Webhook body too large.")
    if not automation.verify_signature(secret, body, signature):
        logger.warning("Webhook rejected: bad signature | source=%s", source)
        raise HTTPException(status_code=401, detail="Invalid signature - webhook rejected.")
    try:
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=400, detail="Body must be a JSON object.") from None

    event_type = event_type_hdr or data.get("event_type") or ""
    event_id = event_id_hdr or data.get("event_id")
    payload = data.get("data") if isinstance(data.get("data"), dict) else {
        k: v for k, v in data.items() if k not in {"event_id", "event_type"}
    }
    try:
        res = automation.enqueue_event(source, str(event_type), payload, str(event_id) if event_id else None)
    except automation.InvalidEvent as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Webhook enqueue failed: %s", exc)
        raise HTTPException(status_code=503, detail="Could not queue the event. Please retry.") from exc
    # 202 = newly queued, 200 = duplicate (already received earlier). Both mean "stop retrying" to the sender.
    return (200 if res["duplicate"] else 202), res


@app.post("/webhooks/{source}")
async def receive_webhook(source: str, request: Request):
    """Listen to a webhook and queue it. Replies fast (202); the agent does the work in the background.

    Headers : X-Signature: sha256=<HMAC-SHA256(raw body, WEBHOOK_SECRET)>,  X-Event-ID (idempotency key)
    Body    : {"event_id": "...", "event_type": "payment.received", "data": {...}}
    """
    body = await request.body()
    code, res = await run_in_threadpool(
        _ingest_webhook, source, body, request.headers.get("X-Signature", ""),
        request.headers.get("X-Event-ID"), request.headers.get("X-Event-Type"),
    )
    return JSONResponse(res, status_code=code)


# ----- Dashboard "Test Lab": lets you test the webhook from the browser (no code, no curl). -----
# Needs AUTOMATION_DEMO_UI=true in .env. The server signs the test webhook itself with WEBHOOK_SECRET and
# sends it through exactly the same pipeline as a real webhook (signature check, validation, queue).
def _demo_enabled() -> bool:
    return os.getenv("AUTOMATION_DEMO_UI", "false").lower() == "true"


class DemoWebhookRequest(BaseModel):
    account_id: str
    amount: float = Field(..., gt=0, le=MAX_AMOUNT)
    event_id: str = Field(..., min_length=1, max_length=100)
    wrong_signature: bool = False
    repeat: int = Field(default=1, ge=1, le=20)  # send the same event N times at once

    _a = field_validator("account_id")(_account_id)


@app.post("/automation/demo/webhook")
def automation_demo_webhook(req: DemoWebhookRequest):
    if not _demo_enabled():
        raise HTTPException(status_code=403, detail="Set AUTOMATION_DEMO_UI=true in .env to use the Test Lab.")
    secret = os.getenv("WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(status_code=503, detail="WEBHOOK_SECRET is not configured on the server.")
    body = json.dumps({
        "event_id": req.event_id, "event_type": "payment.received",
        "data": {"account_id": req.account_id, "amount": req.amount, "reference": f"TESTLAB-{req.event_id}"[:64]},
    }).encode()
    key = ("wrong-" + secret) if req.wrong_signature else secret
    sig = "sha256=" + hmac.new(key.encode(), body, hashlib.sha256).hexdigest()

    def one(_):
        try:
            code, res = _ingest_webhook("testlab", body, sig, None, None)
            return {"http_status": code, **res}
        except HTTPException as exc:
            return {"http_status": exc.status_code, "detail": exc.detail}

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=req.repeat) as pool:
        results = list(pool.map(one, range(req.repeat)))
    summary: dict = {}
    for r in results:
        summary[r["http_status"]] = summary.get(r["http_status"], 0) + 1
    return {"sent": req.repeat, "http_status_counts": summary, "first_response": results[0],
            "event_key": f"testlab:{req.event_id}"}


@app.post("/automation/demo/stuck")
def automation_demo_stuck():
    if not _demo_enabled():
        raise HTTPException(status_code=403, detail="Set AUTOMATION_DEMO_UI=true in .env to use the Test Lab.")
    return _call(automation.create_stuck_demo_event)


class SimulateRequest(BaseModel):
    event_type: Literal["demo.flaky"] = "demo.flaky"
    fail_times: int = Field(default=2, ge=0, le=20)
    permanent: bool = False


@app.post("/automation/simulate")
def automation_simulate(req: SimulateRequest):
    """Unsigned demo trigger for the dashboard. Only money-free demo events are allowed here."""
    payload = {"fail_times": req.fail_times, "permanent": req.permanent}
    return _call(automation.enqueue_event, "simulate", req.event_type, payload, f"sim-{uuid.uuid4().hex[:10]}")


@app.get("/automation/status")
def automation_status():
    return {**_call(automation.get_status), "demo_ui": _demo_enabled()}


@app.get("/automation/events")
def automation_events(status: Optional[str] = None, limit: int = 25):
    return {"events": _call(automation.list_events, status, limit)}


@app.get("/automation/events/{event_key:path}")
def automation_event(event_key: str):
    ev = _call(automation.get_event, event_key)
    if not ev:
        raise HTTPException(status_code=404, detail="Event not found.")
    return ev


@app.get("/automation/dlq")
def automation_dlq():
    return {"dead_letters": _call(automation.list_dlq)}


@app.post("/automation/dlq/replay")
def automation_replay(req: ReplayRequest):
    return _call(automation.replay_dead_event, req.event_key)


@app.get("/automation/actions")
def automation_actions(limit: int = 25):
    return {"actions": _call(automation.list_actions, limit)}


@app.get("/chatbot/kb-info")
def chatbot_kb_info():
    return rag.get_kb_info()


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
