from contextvars import ContextVar
from functools import wraps
import json
import logging
from pathlib import Path
import threading
import time
from typing import Callable
from langgraph.errors import GraphInterrupt

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
MD_LOG_FILE = LOG_DIR / "banking.md"
JSONL_METRIC_FILE = LOG_DIR / "metrics.jsonl"

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_metric_lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get("-")
        return True


class MarkdownFileHandler(logging.FileHandler):
    def __init__(self, filename: Path, encoding: str = "utf-8"):
        file_exists = filename.exists() and filename.stat().st_size > 0
        super().__init__(filename, mode="a", encoding=encoding)
        if not file_exists:
            self.stream.write(
                "# Regex Bank, Jaipur — Execution & Audit Logs\n\n"
                "| Timestamp | Level | Request/Thread ID | Module.Function | Message |\n"
                "| :--- | :--- | :--- | :--- | :--- |\n"
            )
            self.flush()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.created))
            req_id = getattr(record, "request_id", "-")
            loc = f"{record.module}.{record.funcName}"
            msg = record.getMessage().replace("\n", " <br> ").replace("|", "\\|")
            line = f"| {ts} | `{record.levelname}` | `{req_id}` | `{loc}` | {msg} |\n"
            self.stream.write(line)
            self.flush()
        except Exception:
            self.handleError(record)


def setup_logger() -> logging.Logger:
    log = logging.getLogger("regex_bank")
    if log.handlers:
        return log

    log.setLevel(logging.INFO)
    log.propagate = False

    ctx_filter = ContextFilter()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(request_id)s | %(module)s.%(funcName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(ctx_filter)

    md_handler = MarkdownFileHandler(MD_LOG_FILE)
    md_handler.addFilter(ctx_filter)

    log.addHandler(console_handler)
    log.addHandler(md_handler)
    return log


logger = setup_logger()


class Timer:
    def __init__(self):
        self.start = 0.0
        self.ms = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.ms = round((time.perf_counter() - self.start) * 1000, 2)


def log_metric(event: str, **fields) -> None:
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "request_id": request_id_var.get("-"),
        "event": event.upper(),
        **fields,
    }
    logger.info("[%s] %s", event.upper(), json.dumps(fields, ensure_ascii=False))
    with _metric_lock, JSONL_METRIC_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def log_step(step_label: str) -> Callable:
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            logger.info("START -> %s", step_label)
            with Timer() as t:
                try:
                    result = func(*args, **kwargs)
                    logger.info("DONE  -> %s (took %s ms)", step_label, t.ms)
                    return result
                except GraphInterrupt:
                    logger.info("PAUSED (Interrupt) -> %s (after %s ms)", step_label, t.ms)
                    raise
                except Exception as exc:
                    logger.exception("FAIL  -> %s (after %s ms): %s", step_label, t.ms, exc)
                    raise

        return wrapper

    return decorator