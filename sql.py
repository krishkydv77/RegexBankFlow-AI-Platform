from decimal import Decimal
import os
from typing import Iterable, Optional

from dotenv import load_dotenv
import mysql.connector
from mysql.connector import errors as mysql_errors

from logger import Timer, log_metric, log_step, logger

# .env must be loaded BEFORE reading os.getenv (main.py imports this module first)
load_dotenv()

DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = int(os.getenv("MYSQL_PORT", "3306"))
DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "Root@12345")
DB_NAME = os.getenv("MYSQL_DATABASE", "regexbankjaipur")

MONEY_STEP = Decimal("0.01")


def to_money(value) -> Decimal:
    """Convert any numeric input to a 2-decimal Decimal (e.g. 23456.10000 -> 23456.10)."""
    return Decimal(str(value)).quantize(MONEY_STEP)


def _close(cur, conn) -> None:
    if cur is not None:
        try:
            cur.close()
        except Exception:  # noqa: BLE001
            pass
    if conn is not None:
        conn.close()


@log_step("MySQL Server Connection")
def get_server_connection():
    return mysql.connector.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD, autocommit=False
    )


@log_step("MySQL Database Connection")
def get_db_connection():
    return mysql.connector.connect(
        host=DB_HOST, port=DB_PORT, user=DB_USER, password=DB_PASSWORD,
        database=DB_NAME, autocommit=False,
    )


def _column_exists(cur, table: str, column: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM information_schema.COLUMNS "
        "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND COLUMN_NAME = %s",
        (DB_NAME, table, column),
    )
    return cur.fetchone()[0] > 0


def _index_exists(cur, table: str, index: str) -> bool:
    cur.execute(
        "SELECT COUNT(*) FROM information_schema.STATISTICS "
        "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND INDEX_NAME = %s",
        (DB_NAME, table, index),
    )
    return cur.fetchone()[0] > 0


@log_step("Initialize Regex Bank Database & Auto-Create Tables")
def init_db() -> None:
    with Timer() as total_t:
        server_conn = get_server_connection()
        cur = None
        try:
            cur = server_conn.cursor()
            logger.info("Step 1/4: Ensuring database `%s` exists", DB_NAME)
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}`")
            server_conn.commit()
        finally:
            _close(cur, server_conn)

        conn = get_db_connection()
        cur = None
        try:
            cur = conn.cursor()
            logger.info("Step 2/4: Ensuring `accounts` table exists")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id VARCHAR(32) PRIMARY KEY,
                    holder_name VARCHAR(120) NOT NULL,
                    phone VARCHAR(20) NOT NULL DEFAULT '',
                    email VARCHAR(120) NOT NULL DEFAULT '',
                    branch VARCHAR(80) NOT NULL DEFAULT 'MI Road, Jaipur',
                    account_type VARCHAR(30) NOT NULL DEFAULT 'SAVINGS',
                    balance DECIMAL(14, 2) NOT NULL DEFAULT 0.00,
                    status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                )
                """
            )
            logger.info("Step 3/4: Ensuring `transactions` table exists")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    txn_id INT AUTO_INCREMENT PRIMARY KEY,
                    from_account VARCHAR(32) NULL,
                    to_account VARCHAR(32) NULL,
                    amount DECIMAL(14, 2) NOT NULL,
                    txn_type VARCHAR(30) NOT NULL,
                    status VARCHAR(30) NOT NULL,
                    customer_approved BOOLEAN NOT NULL DEFAULT FALSE,
                    bank_approved BOOLEAN NOT NULL DEFAULT FALSE,
                    idempotency_key VARCHAR(80) NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE KEY uq_txn_idempotency (idempotency_key)
                )
                """
            )
            # Migration for databases created by the older version of this project
            logger.info("Step 4/4: Migrating `transactions` (idempotency_key + unique index)")
            if not _column_exists(cur, "transactions", "idempotency_key"):
                cur.execute("ALTER TABLE transactions ADD COLUMN idempotency_key VARCHAR(80) NULL")
            if not _index_exists(cur, "transactions", "uq_txn_idempotency"):
                cur.execute("ALTER TABLE transactions ADD UNIQUE KEY uq_txn_idempotency (idempotency_key)")
            conn.commit()
            log_metric("db_init", database=DB_NAME, tables=["accounts", "transactions"], ms=total_t.ms)
        except Exception:
            conn.rollback()
            raise
        finally:
            _close(cur, conn)


@log_step("DB Open Account")
def open_account_in_db(
    account_id: str,
    holder_name: str,
    initial_deposit: Decimal,
    account_type: str = "SAVINGS",
    phone: str = "",
    email: str = "",
    branch: str = "MI Road, Jaipur",
) -> str:
    deposit = to_money(initial_deposit)
    if deposit < 0:
        raise ValueError("Initial deposit cannot be negative.")

    conn = get_db_connection()
    cur = None
    try:
        with Timer() as t:
            cur = conn.cursor(dictionary=True)
            cur.execute("SELECT account_id FROM accounts WHERE account_id = %s", (account_id,))
            if cur.fetchone():
                conn.rollback()
                logger.warning("Account %s already exists in Regex Bank", account_id)
                raise ValueError(f"Account ID '{account_id}' already exists. Please use a unique Account ID.")

            logger.info(
                "Opening account %s | holder='%s' | branch='%s' | type=%s | deposit=₹%s",
                account_id, holder_name, branch, account_type, deposit,
            )
            try:
                cur.execute(
                    """
                    INSERT INTO accounts (account_id, holder_name, phone, email, branch, account_type, balance, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'ACTIVE')
                    """,
                    (account_id, holder_name, phone, email, branch, account_type, deposit),
                )
            except mysql_errors.IntegrityError as exc:  # two parallel requests with the same ID
                conn.rollback()
                raise ValueError(
                    f"Account ID '{account_id}' already exists. Please use a unique Account ID."
                ) from exc
            cur.execute(
                """
                INSERT INTO transactions (
                    from_account, to_account, amount, txn_type, status, customer_approved, bank_approved
                )
                VALUES (NULL, %s, %s, 'OPEN_ACCOUNT', 'COMPLETED', TRUE, TRUE)
                """,
                (account_id, deposit),
            )
            conn.commit()
            log_metric("db_open_account", account_id=account_id, initial_deposit=float(deposit), ms=t.ms)
            return f"Account {account_id} ({holder_name}) opened at Regex Bank {branch} with balance ₹{deposit}."
    except Exception:
        conn.rollback()
        logger.error("Rolled back open_account transaction for %s", account_id)
        raise
    finally:
        _close(cur, conn)


@log_step("DB Delete/Close Account")
def delete_account_in_db(account_id: str) -> str:
    conn = get_db_connection()
    cur = None
    try:
        with Timer() as t:
            cur = conn.cursor(dictionary=True)
            logger.info("Closing account %s in Regex Bank MySQL", account_id)
            cur.execute(
                "SELECT balance, status FROM accounts WHERE account_id = %s FOR UPDATE",
                (account_id,),
            )
            row = cur.fetchone()
            if not row or row["status"] != "ACTIVE":
                conn.rollback()
                logger.warning("Account %s not found or already closed", account_id)
                return f"Account {account_id} not found or already closed."

            payout = to_money(row["balance"])
            cur.execute(
                "UPDATE accounts SET status = 'CLOSED', balance = 0.00 WHERE account_id = %s",
                (account_id,),
            )
            # The ledger records the paid-out balance, so money never "disappears" silently
            cur.execute(
                """
                INSERT INTO transactions (
                    from_account, to_account, amount, txn_type, status, customer_approved, bank_approved
                )
                VALUES (%s, NULL, %s, 'CLOSE_ACCOUNT', 'COMPLETED', TRUE, TRUE)
                """,
                (account_id, payout),
            )
            conn.commit()
            log_metric("db_delete_account", account_id=account_id, payout=float(payout), ms=t.ms)
            return (
                f"Account {account_id} closed cleanly in Regex Bank, Jaipur. "
                f"Remaining balance ₹{payout} paid out to the account holder."
            )
    except Exception:
        conn.rollback()
        logger.error("Rolled back delete_account transaction for %s", account_id)
        raise
    finally:
        _close(cur, conn)


@log_step("DB Validate Transfer (pre-approval check)")
def validate_transfer_in_db(from_account: str, to_account: str, amount: Decimal) -> dict:
    """Read-only check done BEFORE asking anybody for approval.

    Only rule on the amount: it must not exceed the sender's available balance.
    """
    amount = to_money(amount)

    def fail(msg: str, from_balance: Optional[float] = None) -> dict:
        return {"ok": False, "message": msg, "from_balance": from_balance}

    if from_account == to_account:
        return fail("Transfer failed: Sender and receiver account cannot be the same.")
    if amount <= 0:
        return fail("Transfer failed: Amount must be greater than zero.")

    conn = get_db_connection()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT account_id, balance, status FROM accounts WHERE account_id IN (%s, %s)",
            (from_account, to_account),
        )
        rows = {r["account_id"]: r for r in cur.fetchall()}
    finally:
        _close(cur, conn)

    sender, receiver = rows.get(from_account), rows.get(to_account)
    if not sender or sender["status"] != "ACTIVE":
        return fail(f"Transfer failed: Sender account {from_account} is missing or inactive.")
    if not receiver or receiver["status"] != "ACTIVE":
        return fail(
            f"Transfer failed: Receiver account {to_account} is missing or inactive.",
            float(sender["balance"]),
        )
    balance = to_money(sender["balance"])
    if balance < amount:
        return fail(
            f"Transfer failed: Insufficient balance in {from_account} (Available: ₹{balance}, Requested: ₹{amount}).",
            float(balance),
        )
    return {"ok": True, "message": "Validated", "from_balance": float(balance)}


@log_step("DB Execute Atomic Transfer")
def execute_transfer_in_db(
    from_account: str,
    to_account: str,
    amount: Decimal,
    customer_approved: bool,
    bank_approved: bool,
    idempotency_key: Optional[str] = None,
) -> dict:
    amount = to_money(amount)

    def result(done: bool, msg: str, fb=None, tb=None, replay: bool = False) -> dict:
        return {
            "completed": done,
            "message": msg,
            "from_account": from_account,
            "from_balance": None if fb is None else float(fb),
            "to_account": to_account,
            "to_balance": None if tb is None else float(tb),
            "idempotent_replay": replay,
        }

    if from_account == to_account:
        return result(False, "Transfer failed: Sender and receiver account cannot be the same.")

    conn = get_db_connection()
    cur = None
    try:
        with Timer() as t:
            cur = conn.cursor(dictionary=True)

            # Lock both rows in a fixed (sorted) order -> A->B and B->A transfers can never deadlock
            logger.info("Step 1/4: Locking sender %s and receiver %s (sorted order)", from_account, to_account)
            cur.execute(
                "SELECT account_id, balance, status FROM accounts "
                "WHERE account_id IN (%s, %s) ORDER BY account_id FOR UPDATE",
                (from_account, to_account),
            )
            rows = {r["account_id"]: r for r in cur.fetchall()}

            # Idempotency check AFTER the lock: a parallel duplicate waits here and then sees the first commit
            if idempotency_key:
                cur.execute("SELECT txn_id FROM transactions WHERE idempotency_key = %s", (idempotency_key,))
                prior = cur.fetchone()
                if prior:
                    conn.rollback()
                    logger.warning("Idempotent replay: key=%s already completed as txn #%s", idempotency_key, prior["txn_id"])
                    fb = rows.get(from_account, {}).get("balance")
                    tb = rows.get(to_account, {}).get("balance")
                    return result(
                        True,
                        f"Transfer already processed earlier (Txn #{prior['txn_id']}). No money was moved again.",
                        fb, tb, replay=True,
                    )

            sender, receiver = rows.get(from_account), rows.get(to_account)
            if not sender or sender["status"] != "ACTIVE":
                conn.rollback()
                return result(False, f"Transfer failed: Sender account {from_account} is missing or inactive.")
            sender_balance = to_money(sender["balance"])
            if sender_balance < amount:
                conn.rollback()
                return result(
                    False,
                    f"Transfer failed: Insufficient balance in {from_account} (Available: ₹{sender_balance}).",
                    sender_balance,
                )
            if not receiver or receiver["status"] != "ACTIVE":
                conn.rollback()
                return result(
                    False,
                    f"Transfer failed: Receiver account {to_account} is missing or inactive.",
                    sender_balance,
                )

            new_from_bal = sender_balance - amount
            new_to_bal = to_money(receiver["balance"]) + amount
            logger.info(
                "Step 2/4: Updating balances (-₹%s from %s, +₹%s to %s)", amount, from_account, amount, to_account
            )
            cur.execute("UPDATE accounts SET balance = %s WHERE account_id = %s", (new_from_bal, from_account))
            cur.execute("UPDATE accounts SET balance = %s WHERE account_id = %s", (new_to_bal, to_account))

            logger.info("Step 3/4: Writing ledger entry (idempotency_key=%s)", idempotency_key)
            try:
                cur.execute(
                    """
                    INSERT INTO transactions (
                        from_account, to_account, amount, txn_type, status,
                        customer_approved, bank_approved, idempotency_key
                    )
                    VALUES (%s, %s, %s, 'TRANSFER', 'COMPLETED', %s, %s, %s)
                    """,
                    (from_account, to_account, amount, customer_approved, bank_approved, idempotency_key),
                )
            except mysql_errors.IntegrityError:
                conn.rollback()
                logger.warning("Duplicate idempotency_key=%s blocked by UNIQUE constraint", idempotency_key)
                return result(
                    True, "Transfer already processed earlier. No money was moved again.", replay=True
                )

            logger.info("Step 4/4: Commit")
            conn.commit()
            logger.info(
                "Current Balances Updated | %s: ₹%s | %s: ₹%s", from_account, new_from_bal, to_account, new_to_bal
            )
            log_metric(
                "db_transfer",
                from_account=from_account, from_balance=float(new_from_bal),
                to_account=to_account, to_balance=float(new_to_bal),
                amount=float(amount), ms=t.ms,
            )
            return result(
                True,
                f"Transfer of ₹{amount} from {from_account} to {to_account} completed. "
                f"Current Balance -> {from_account}: ₹{new_from_bal} | {to_account}: ₹{new_to_bal}",
                new_from_bal, new_to_bal,
            )
    except Exception:
        conn.rollback()
        logger.error("Rolled back transfer %s -> %s (₹%s)", from_account, to_account, amount)
        raise
    finally:
        _close(cur, conn)


@log_step("DB Credit Account (inbound webhook payment)")
def credit_account_in_db(account_id: str, amount: Decimal, idempotency_key: str, reference: str = "") -> dict:
    """Credit money that arrived from outside (e.g. a payment gateway webhook).

    Safe to call many times with the same idempotency_key: the ledger has a UNIQUE key, so the money
    is added at most once, no matter how often the event is retried or replayed from the DLQ.
    """
    amount = to_money(amount)
    if amount <= 0:
        raise ValueError("Credit amount must be greater than zero.")
    conn = get_db_connection()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT account_id, balance, status FROM accounts WHERE account_id = %s FOR UPDATE", (account_id,)
        )
        acc = cur.fetchone()
        cur.execute("SELECT txn_id FROM transactions WHERE idempotency_key = %s", (idempotency_key,))
        prior = cur.fetchone()
        if prior:
            conn.rollback()
            bal = to_money(acc["balance"]) if acc else None
            logger.warning("Idempotent credit replay: key=%s already applied (txn #%s)", idempotency_key, prior["txn_id"])
            return {"credited": True, "replay": True, "txn_id": prior["txn_id"], "balance": float(bal) if bal is not None else None,
                    "message": f"Credit already applied earlier (Txn #{prior['txn_id']})."}
        if not acc or acc["status"] != "ACTIVE":
            conn.rollback()
            raise ValueError(f"Credit failed: account {account_id} is missing or inactive.")

        new_balance = to_money(acc["balance"]) + amount
        cur.execute("UPDATE accounts SET balance = %s WHERE account_id = %s", (new_balance, account_id))
        try:
            cur.execute(
                """
                INSERT INTO transactions (
                    from_account, to_account, amount, txn_type, status,
                    customer_approved, bank_approved, idempotency_key
                )
                VALUES (NULL, %s, %s, 'WEBHOOK_CREDIT', 'COMPLETED', FALSE, FALSE, %s)
                """,
                (account_id, amount, idempotency_key),
            )
        except mysql_errors.IntegrityError:
            conn.rollback()
            return {"credited": True, "replay": True, "txn_id": None, "balance": None,
                    "message": "Credit already applied earlier."}
        txn_id = cur.lastrowid
        conn.commit()
        log_metric("db_webhook_credit", account_id=account_id, amount=float(amount), reference=reference)
        return {"credited": True, "replay": False, "txn_id": txn_id, "balance": float(new_balance),
                "message": f"₹{amount} credited to {account_id} (ref {reference or '-'}). New balance ₹{new_balance}."}
    except Exception:
        conn.rollback()
        raise
    finally:
        _close(cur, conn)


@log_step("DB Fetch All Accounts")
def list_accounts_from_db() -> list[dict]:
    conn = get_db_connection()
    cur = None
    try:
        with Timer() as t:
            cur = conn.cursor(dictionary=True)
            cur.execute(
                """
                SELECT account_id, holder_name, phone, email, branch, account_type, balance, status, created_at
                FROM accounts
                ORDER BY created_at DESC, account_id
                """
            )
            rows = cur.fetchall()
            for r in rows:
                r["balance"] = float(r["balance"])
                if r.get("created_at"):
                    r["created_at"] = str(r["created_at"])
            log_metric("db_list_accounts", row_count=len(rows), ms=t.ms)
            return rows
    finally:
        _close(cur, conn)


@log_step("DB Fetch All Transactions")
def list_transactions_from_db(limit: int = 30) -> list[dict]:
    conn = get_db_connection()
    cur = None
    try:
        with Timer() as t:
            cur = conn.cursor(dictionary=True)
            cur.execute(
                """
                SELECT txn_id, from_account, to_account, amount, txn_type, status,
                       customer_approved, bank_approved, created_at
                FROM transactions
                ORDER BY txn_id DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
            for r in rows:
                r["amount"] = float(r["amount"])
                if r.get("created_at"):
                    r["created_at"] = str(r["created_at"])
            log_metric("db_list_transactions", row_count=len(rows), ms=t.ms)
            return rows
    finally:
        _close(cur, conn)


# --- Helpers used by the chatbot (read-only) ---------------------------------
def get_accounts_by_ids(account_ids: Iterable[str]) -> list[dict]:
    ids = sorted({a.strip().upper() for a in account_ids if a and a.strip()})
    if not ids:
        return []
    conn = get_db_connection()
    cur = None
    try:
        cur = conn.cursor(dictionary=True)
        placeholders = ", ".join(["%s"] * len(ids))
        cur.execute(
            f"SELECT account_id, holder_name, phone, email, branch, account_type, balance, status "
            f"FROM accounts WHERE account_id IN ({placeholders})",
            tuple(ids),
        )
        rows = cur.fetchall()
        for r in rows:
            r["balance"] = float(r["balance"])
        return rows
    finally:
        _close(cur, conn)


def find_existing_account_ids(candidates: Iterable[str]) -> list[str]:
    return [r["account_id"] for r in get_accounts_by_ids(list(candidates)[:12])]
