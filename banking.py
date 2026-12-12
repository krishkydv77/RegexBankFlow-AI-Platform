from decimal import Decimal
import threading
from typing import Any, Literal, Optional, TypedDict
import weakref

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from automation import emit_event
from logger import Timer, log_metric, log_step, logger, request_id_var
from sql import (
    delete_account_in_db,
    execute_transfer_in_db,
    open_account_in_db,
    validate_transfer_in_db,
)


class IdempotencyConflict(ValueError):
    """Same thread_id re-used for a different request."""


class ThreadNotFound(LookupError):
    """thread_id has no workflow."""


class BankingState(TypedDict):
    thread_id: Optional[str]
    action: Literal["open_account", "delete_account", "transfer"]
    account_id: Optional[str]
    holder_name: Optional[str]
    phone: Optional[str]
    email: Optional[str]
    branch: Optional[str]
    account_type: Optional[str]
    initial_deposit: Optional[float]
    from_account: Optional[str]
    from_balance: Optional[float]
    to_account: Optional[str]
    to_balance: Optional[float]
    amount: Optional[float]
    current_approval_stage: Optional[str]
    customer_decision: Optional[str]
    bank_decision: Optional[str]
    customer_reaction: Optional[str]
    bank_reaction: Optional[str]
    last_reaction: Optional[str]
    status_message: str


def _is_approved(decision: Optional[str]) -> bool:
    return (decision or "").strip().lower() in {"yes", "y", "true", "approve", "approved"}


def blank_state(**overrides: Any) -> dict[str, Any]:
    """Full BankingState with every key present, so callers only pass what they need."""
    state: dict[str, Any] = {
        "thread_id": None, "action": None, "account_id": None, "holder_name": None, "phone": None,
        "email": None, "branch": None, "account_type": None, "initial_deposit": None,
        "from_account": None, "from_balance": None, "to_account": None, "to_balance": None,
        "amount": None, "current_approval_stage": "NOT_APPLICABLE", "customer_decision": None,
        "bank_decision": None, "customer_reaction": None, "bank_reaction": None,
        "last_reaction": None, "status_message": "",
    }
    state.update(overrides)
    return state


# ----------------------------------------------------------------------------- routing
def route_action(
    state: BankingState,
) -> Literal["open_account_node", "delete_account_node", "validate_transfer_node"]:
    action = state["action"]
    if action == "open_account":
        next_node = "open_account_node"
    elif action == "delete_account":
        next_node = "delete_account_node"
    else:
        next_node = "validate_transfer_node"
    logger.info("Conditional Route [START] -> action='%s' routed to '%s'", action, next_node)
    return next_node


@log_step("Graph Node: open_account_node")
def open_account_node(state: BankingState) -> dict:
    msg = open_account_in_db(
        account_id=state["account_id"] or "",
        holder_name=state["holder_name"] or "",
        initial_deposit=Decimal(str(state.get("initial_deposit") or 0)),
        account_type=state.get("account_type") or "SAVINGS",
        phone=state.get("phone") or "",
        email=state.get("email") or "",
        branch=state.get("branch") or "MI Road, Jaipur",
    )
    # trigger for the automation agent (deduplicated by thread_id, never breaks the banking call)
    emit_event("account.opened", {"account_id": state["account_id"], "holder_name": state["holder_name"],
                                  "initial_deposit": state.get("initial_deposit")}, f"open:{state.get('thread_id')}")
    return {"current_approval_stage": "NOT_APPLICABLE", "last_reaction": msg, "status_message": msg}


@log_step("Graph Node: delete_account_node")
def delete_account_node(state: BankingState) -> dict:
    msg = delete_account_in_db(account_id=state["account_id"] or "")
    if "closed cleanly" in msg:
        emit_event("account.closed", {"account_id": state["account_id"]}, f"close:{state.get('thread_id')}")
    return {"current_approval_stage": "NOT_APPLICABLE", "last_reaction": msg, "status_message": msg}


@log_step("Graph Node: validate_transfer_node (pre-approval balance check)")
def validate_transfer_node(state: BankingState) -> dict:
    check = validate_transfer_in_db(
        from_account=state["from_account"] or "",
        to_account=state["to_account"] or "",
        amount=Decimal(str(state.get("amount") or 0)),
    )
    if not check["ok"]:
        logger.warning("Transfer validation failed | %s", check["message"])
        return {
            "current_approval_stage": "VALIDATION_FAILED",
            "from_balance": check.get("from_balance"),
            "last_reaction": check["message"],
            "status_message": check["message"],
        }
    msg = (
        f"Validated: {state['from_account']} has ₹{check['from_balance']} available. "
        "Waiting for 1st approval from CUSTOMER."
    )
    return {
        "current_approval_stage": "WAITING_CUSTOMER",
        "from_balance": check["from_balance"],
        "last_reaction": msg,
        "status_message": msg,
    }


def after_validation_route(state: BankingState) -> Literal["customer_approval_node", "__end__"]:
    if state.get("current_approval_stage") == "VALIDATION_FAILED":
        return END
    return "customer_approval_node"


@log_step("Graph Node: customer_approval_node (1st Approval: CUSTOMER)")
def customer_approval_node(state: BankingState) -> dict:
    decision = interrupt(
        {
            "approval_number": 1,
            "approver_role": "CUSTOMER",
            "stage": "CUSTOMER_APPROVAL",
            "waiting_for": "CUSTOMER",
            "from_account": state["from_account"],
            "to_account": state["to_account"],
            "amount": state["amount"],
            "available_balance": state.get("from_balance"),
            "message": (
                f"[1st Approval - CUSTOMER] Confirm transfer of ₹{state['amount']} "
                f"from {state['from_account']} to {state['to_account']}."
            ),
        }
    )
    normalized = str(decision).strip().lower()
    if _is_approved(normalized):
        reaction = (
            f"Customer Reaction: APPROVED ('{normalized}'). "
            f"Customer approved ₹{state['amount']} transfer. Forwarding to BANK for 2nd approval."
        )
    else:
        reaction = (
            f"Customer Reaction: REJECTED ('{normalized}'). "
            f"Customer cancelled ₹{state['amount']} transfer. No funds deducted."
        )
    logger.info("[1st APPROVAL - CUSTOMER] %s", reaction)
    log_metric("approval_customer", decision=normalized, amount=state["amount"])
    return {
        "customer_decision": normalized,
        "customer_reaction": reaction,
        "last_reaction": reaction,
        "current_approval_stage": "CUSTOMER_DECIDED",
        "status_message": reaction,
    }


def after_customer_route(state: BankingState) -> Literal["bank_approval_node", "rejected_node"]:
    if _is_approved(state.get("customer_decision")):
        logger.info("Route [After CUSTOMER] -> YES -> Moving to 2nd Approval ('bank_approval_node')")
        return "bank_approval_node"
    logger.warning("Route [After CUSTOMER] -> NO -> Moving to 'rejected_node'")
    return "rejected_node"


@log_step("Graph Node: bank_approval_node (2nd Approval: BANK)")
def bank_approval_node(state: BankingState) -> dict:
    decision = interrupt(
        {
            "approval_number": 2,
            "approver_role": "BANK",
            "stage": "BANK_APPROVAL",
            "waiting_for": "BANK",
            "from_account": state["from_account"],
            "to_account": state["to_account"],
            "amount": state["amount"],
            "available_balance": state.get("from_balance"),
            "customer_decision": state.get("customer_decision"),
            "customer_reaction": state.get("customer_reaction"),
            "message": (
                f"[2nd Approval - REGEX BANK] Customer approved. Bank Officer verification required "
                f"for ₹{state['amount']} ({state['from_account']} -> {state['to_account']})."
            ),
        }
    )
    normalized = str(decision).strip().lower()
    if _is_approved(normalized):
        reaction = (
            f"Bank Reaction: APPROVED ('{normalized}'). "
            f"Regex Bank Jaipur authorized transfer. Updating MySQL balances now."
        )
    else:
        reaction = (
            f"Bank Reaction: REJECTED ('{normalized}'). "
            f"Regex Bank Jaipur declined transfer. Customer funds remain untouched."
        )
    logger.info("[2nd APPROVAL - BANK] %s", reaction)
    log_metric("approval_bank", decision=normalized, amount=state["amount"])
    return {
        "bank_decision": normalized,
        "bank_reaction": reaction,
        "last_reaction": reaction,
        "current_approval_stage": "BANK_DECIDED",
        "status_message": reaction,
    }


def after_bank_route(state: BankingState) -> Literal["execute_transfer_node", "rejected_node"]:
    if _is_approved(state.get("bank_decision")):
        logger.info("Route [After BANK] -> YES -> Executing transfer ('execute_transfer_node')")
        return "execute_transfer_node"
    logger.warning("Route [After BANK] -> NO -> Moving to 'rejected_node'")
    return "rejected_node"


@log_step("Graph Node: execute_transfer_node")
def execute_transfer_node(state: BankingState) -> dict:
    res = execute_transfer_in_db(
        from_account=state["from_account"] or "",
        to_account=state["to_account"] or "",
        amount=Decimal(str(state.get("amount") or 0)),
        customer_approved=True,
        bank_approved=True,
        idempotency_key=state.get("thread_id"),  # ledger-level duplicate protection
    )
    if res["completed"]:
        emit_event(
            "transfer.completed",
            {"from_account": state["from_account"], "to_account": state["to_account"], "amount": state["amount"],
             "from_balance": res["from_balance"], "to_balance": res["to_balance"]},
            f"transfer:{state.get('thread_id')}",
        )
    combined = f"{state.get('bank_reaction') or ''} | {res['message']}".strip(" |")
    return {
        "current_approval_stage": (
            "APPROVED_BY_BOTH_AND_COMPLETED" if res["completed"] else "FAILED_AT_EXECUTION"
        ),
        "from_balance": res["from_balance"],
        "to_balance": res["to_balance"],
        "last_reaction": combined,
        "status_message": res["message"],
    }


@log_step("Graph Node: rejected_node")
def rejected_node(state: BankingState) -> dict:
    cust_ok = _is_approved(state.get("customer_decision"))
    rejected_by = "CUSTOMER (1st Approval)" if not cust_ok else "BANK (2nd Approval)"
    reason = state.get("customer_reaction") if not cust_ok else state.get("bank_reaction")
    msg = f"Transfer STOPPED — Rejected by {rejected_by}. {reason or ''}".strip()
    logger.warning("Workflow ended in rejected_node | %s", msg)
    return {
        "current_approval_stage": f"REJECTED_BY_{rejected_by.split()[0]}",
        "last_reaction": msg,
        "status_message": msg,
    }


logger.info("Compiling Regex Bank StateGraph with MemorySaver checkpointer")
checkpointer = MemorySaver()

builder = StateGraph(BankingState)
builder.add_node("open_account_node", open_account_node)
builder.add_node("delete_account_node", delete_account_node)
builder.add_node("validate_transfer_node", validate_transfer_node)
builder.add_node("customer_approval_node", customer_approval_node)
builder.add_node("bank_approval_node", bank_approval_node)
builder.add_node("execute_transfer_node", execute_transfer_node)
builder.add_node("rejected_node", rejected_node)

builder.add_conditional_edges(
    START,
    route_action,
    {
        "open_account_node": "open_account_node",
        "delete_account_node": "delete_account_node",
        "validate_transfer_node": "validate_transfer_node",
    },
)
builder.add_edge("open_account_node", END)
builder.add_edge("delete_account_node", END)
builder.add_conditional_edges(
    "validate_transfer_node",
    after_validation_route,
    {"customer_approval_node": "customer_approval_node", END: END},
)
builder.add_conditional_edges(
    "customer_approval_node",
    after_customer_route,
    {"bank_approval_node": "bank_approval_node", "rejected_node": "rejected_node"},
)
builder.add_conditional_edges(
    "bank_approval_node",
    after_bank_route,
    {"execute_transfer_node": "execute_transfer_node", "rejected_node": "rejected_node"},
)
builder.add_edge("execute_transfer_node", END)
builder.add_edge("rejected_node", END)

banking_graph = builder.compile(checkpointer=checkpointer)

_WAITING_NODE_TO_ROLE = {"customer_approval_node": "CUSTOMER", "bank_approval_node": "BANK"}


# ----------------------------------------------------------------------------- output shaping
def _build_approval_progress(state_values: dict[str, Any], waiting_for: Optional[str]) -> dict[str, Any]:
    cust = state_values.get("customer_decision")
    bank = state_values.get("bank_decision")
    stage = state_values.get("current_approval_stage")
    if waiting_for == "CUSTOMER":
        summary = "Step 1/2 Pending: Waiting for CUSTOMER approval."
    elif waiting_for == "BANK":
        summary = f"Step 1/2 Done (Customer='{cust}'). Step 2/2 Pending: Waiting for BANK approval."
    elif stage == "VALIDATION_FAILED":
        summary = f"Transfer not started. {state_values.get('status_message')}"
    elif stage == "FAILED_AT_EXECUTION":
        summary = f"Both approved, but the transfer could not be completed. {state_values.get('status_message')}"
    elif stage == "APPROVED_BY_BOTH_AND_COMPLETED":
        summary = f"Both Approved (Customer='{cust}', Bank='{bank}'). Balances updated."
    elif state_values.get("action") == "transfer":
        summary = f"Transfer Rejected (Customer='{cust or 'pending'}', Bank='{bank or 'not_reached'}')."
    else:
        summary = "Direct account operation completed."

    return {
        "waiting_for": waiting_for,
        "stage": stage,
        "customer_decision": cust,
        "customer_reaction": state_values.get("customer_reaction"),
        "bank_decision": bank,
        "bank_reaction": state_values.get("bank_reaction"),
        "last_reaction": state_values.get("last_reaction"),
        "summary": summary,
    }


def _format_graph_output(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    state_values = {k: v for k, v in result.items() if k != "__interrupt__"}
    interrupts = result.get("__interrupt__")

    if interrupts:
        payload = interrupts[0].value
        waiting_for = payload.get("waiting_for")
        progress = _build_approval_progress(state_values, waiting_for=waiting_for)
        return {
            "thread_id": thread_id,
            "status": "PAUSED_FOR_APPROVAL",
            "waiting_for": waiting_for,
            "reaction": progress["last_reaction"],
            "approval_progress": progress,
            "interrupt": payload,
            "state": state_values,
        }

    progress = _build_approval_progress(state_values, waiting_for=None)
    balances_summary = None
    if state_values.get("from_account") or state_values.get("to_account"):
        balances_summary = {
            "from_account": state_values.get("from_account"),
            "from_balance": state_values.get("from_balance"),
            "to_account": state_values.get("to_account"),
            "to_balance": state_values.get("to_balance"),
        }
    return {
        "thread_id": thread_id,
        "status": "COMPLETED",
        "waiting_for": None,
        "reaction": progress["last_reaction"],
        "approval_progress": progress,
        "interrupt": None,
        "balances": balances_summary,
        "state": state_values,
    }


def _format_snapshot(thread_id: str, snap) -> dict[str, Any]:
    """Rebuild the API response of an existing thread from its checkpoint (used for idempotent replays)."""
    result = dict(snap.values)
    if snap.next:
        pending = [i for task in snap.tasks for i in (task.interrupts or ())]
        if pending:
            result["__interrupt__"] = pending
    return _format_graph_output(thread_id, result)


# ----------------------------------------------------------------------------- thread safety / idempotency
_locks: "weakref.WeakValueDictionary[str, threading.Lock]" = weakref.WeakValueDictionary()
_locks_guard = threading.Lock()
_CORE_KEYS = (
    "action", "account_id", "holder_name", "initial_deposit", "account_type", "branch",
    "from_account", "to_account", "amount",
)


def _thread_lock(thread_id: str) -> threading.Lock:
    """One lock per thread_id: double clicks / retries are processed one after another."""
    with _locks_guard:
        lock = _locks.get(thread_id)
        if lock is None:
            lock = threading.Lock()
            _locks[thread_id] = lock
        return lock


def _assert_same_request(existing: dict[str, Any], payload: dict[str, Any], thread_id: str) -> None:
    for key in _CORE_KEYS:
        if key in payload and existing.get(key) != payload.get(key):
            raise IdempotencyConflict(
                f"thread_id '{thread_id}' was already used for a different request "
                f"({key} differs). Use a new thread_id."
            )


@log_step("Invoke Banking Graph")
def invoke_banking_action(thread_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    token = request_id_var.set(thread_id)
    try:
        with Timer() as t, _thread_lock(thread_id):
            config = {"configurable": {"thread_id": thread_id}}
            snap = banking_graph.get_state(config)
            if snap.values:  # thread already used -> never start a second run (double submit / retry)
                _assert_same_request(snap.values, payload, thread_id)
                crashed = bool(snap.next) and not any(n in _WAITING_NODE_TO_ROLE for n in snap.next)
                if crashed:
                    # previous run failed half-way (e.g. DB down): continue it from the failed node
                    logger.warning("Retrying failed run for thread_id='%s' from %s", thread_id, snap.next)
                    banking_graph.invoke(None, config=config)
                    replay = False
                else:
                    logger.warning("Idempotent replay for thread_id='%s' (no new run started)", thread_id)
                    replay = True
            else:
                logger.info("Invoking graph for thread_id='%s' | action='%s'", thread_id, payload.get("action"))
                banking_graph.invoke({**payload, "thread_id": thread_id}, config=config)
                replay = False

            # Always read the outcome from the checkpoint: invoke() does not reliably return the interrupt
            output = _format_snapshot(thread_id, banking_graph.get_state(config))
            output["idempotent_replay"] = replay
            log_metric("graph_invoke", thread_id=thread_id, status=output["status"], replay=replay, ms=t.ms)
            return output
    finally:
        request_id_var.reset(token)


@log_step("Resume Banking Graph Checkpoint")
def resume_banking_action(thread_id: str, decision: str, stage: str) -> dict[str, Any]:
    """`stage` is the approver the client was looking at (CUSTOMER or BANK).

    It protects against a double click: the 2nd click of the CUSTOMER button must never be
    taken as the BANK's decision.
    """
    token = request_id_var.set(thread_id)
    try:
        with Timer() as t, _thread_lock(thread_id):
            config = {"configurable": {"thread_id": thread_id}}
            snap = banking_graph.get_state(config)
            if not snap.values:
                raise ThreadNotFound(f"No transfer found for thread_id '{thread_id}'.")

            waiting = next((_WAITING_NODE_TO_ROLE[n] for n in snap.next if n in _WAITING_NODE_TO_ROLE), None)
            if waiting is None or waiting != stage:
                logger.warning(
                    "Ignored stale/duplicate approval | thread_id=%s | client_stage=%s | waiting=%s",
                    thread_id, stage, waiting,
                )
                out = _format_snapshot(thread_id, snap)
                out["idempotent_replay"] = True
                return out

            logger.info("Resuming graph for thread_id='%s' stage=%s decision='%s'", thread_id, stage, decision)
            banking_graph.invoke(Command(resume=decision), config=config)
            output = _format_snapshot(thread_id, banking_graph.get_state(config))
            output["idempotent_replay"] = False
            log_metric("graph_resume", thread_id=thread_id, status=output["status"], ms=t.ms)
            return output
    finally:
        request_id_var.reset(token)


@log_step("Get Banking Thread Status")
def get_thread_status(thread_id: str) -> dict[str, Any]:
    snap = banking_graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snap.values:
        raise ThreadNotFound(f"No transfer found for thread_id '{thread_id}'.")
    return _format_snapshot(thread_id, snap)


@log_step("Inspect Thread Checkpoints")
def get_thread_checkpoints(thread_id: str) -> list[dict[str, Any]]:
    token = request_id_var.set(thread_id)
    try:
        config = {"configurable": {"thread_id": thread_id}}
        snapshots = [
            {
                "checkpoint_id": snap.config.get("configurable", {}).get("checkpoint_id"),
                "next_nodes": list(snap.next),
                "values": snap.values,
            }
            for snap in banking_graph.get_state_history(config)
        ]
        logger.info("Fetched %d checkpoints for thread_id='%s'", len(snapshots), thread_id)
        return snapshots
    finally:
        request_id_var.reset(token)
