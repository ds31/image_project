"""Logging that cannot leak: a fixed set of fields, exceptions by type only."""

import json
import logging
import sys

ALLOWED_FIELDS = ("event", "job_id", "app", "key_id", "status", "duration_ms", "error_type")


def log_event(event: str, **fields) -> None:
    """One JSON line to stdout; fields outside ALLOWED_FIELDS are dropped silently."""
    rec = {"event": event}
    rec.update({k: v for k, v in fields.items() if k in ALLOWED_FIELDS and k != "event"})
    sys.stdout.write(json.dumps(rec, default=str) + "\n")
    sys.stdout.flush()


class _TypeOnlyHandler(logging.Handler):
    """Turns log records into events: no message, no traceback, only the exception type."""

    def emit(self, record: logging.LogRecord) -> None:
        exc = record.exc_info[0] if record.exc_info else None
        if exc is not None:
            log_event("error", error_type=exc.__name__)
        elif record.levelno >= logging.ERROR:
            log_event("error")


def install_safe_logging() -> None:
    """Silence uvicorn access logs (they carry request paths) and keep only types of errors."""
    handler = _TypeOnlyHandler(level=logging.ERROR)
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.ERROR)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = name != "uvicorn.access"
        lg.setLevel(logging.ERROR)
    logging.getLogger("uvicorn.access").disabled = True
