"""JSON logging, request IDs and the one-line-per-request access log.

Privacy rule: input texts and embeddings are never logged. The middleware
below never reads request or response bodies, and logs the path without
the query string.
"""

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import datetime, timezone

from fastapi import Request, Response

REQUEST_ID_HEADER = "X-Request-ID"
# Client-supplied IDs end up in logs and headers; only allow a safe charset.
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_HANDLER_NAME = "app-json"

# The current request's ID, readable from any code running for that request.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
# Extra fields for the current request's access line, filled by route handlers.
_log_fields_var: ContextVar[dict[str, object] | None] = ContextVar(
    "log_fields", default=None
)

access_logger = logging.getLogger("app.access")


def add_log_fields(**fields: object) -> None:
    """Add fields to the current request's access line. No-op outside a request."""
    current = _log_fields_var.get()
    if current is not None:
        current.update(fields)


def resolve_request_id(header_value: str | None) -> str:
    """Reuse the client's request ID if it is safe, otherwise generate one."""
    if header_value is not None and _SAFE_REQUEST_ID.fullmatch(header_value):
        return header_value
    return str(uuid.uuid4())


class JsonFormatter(logging.Formatter):
    """Format each record as a single JSON line.

    Structured fields are passed as `extra={"fields": {...}}`.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id is not None:
            entry["request_id"] = request_id
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exc_info"] = self.formatException(record.exc_info)
        # json.dumps escapes newlines, so one record is always one line.
        return json.dumps(entry, default=str)


def configure_logging(level: str) -> None:
    """Send all logs, uvicorn's included, to stdout as JSON. Safe to call twice."""
    root = logging.getLogger()
    # Replace only our own handler, so repeated calls (one per app in tests)
    # don't stack handlers or remove ones installed by others (e.g. pytest).
    for handler in [h for h in root.handlers if h.name == _HANDLER_NAME]:
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)

    # uvicorn installs its own plain-text handlers; route its logs through ours.
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.handlers.clear()
    uvicorn_logger.propagate = True
    # Our middleware writes the access line; uvicorn's would be a duplicate.
    logging.getLogger("uvicorn.access").disabled = True


async def log_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Assign a request ID, return it as a header, and log one line per request."""
    request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
    token = request_id_var.set(request_id)
    # The handler mutates this same dict, so its fields are visible here after.
    extra_fields: dict[str, object] = {}
    fields_token = _log_fields_var.set(extra_fields)
    start = time.perf_counter()
    # Crashes become a 500 response further in (errors.py). This default only
    # applies if call_next itself raises, e.g. on cancellation.
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
    finally:
        access_logger.info(
            "request",
            extra={
                "fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                    **extra_fields,
                }
            },
        )
        _log_fields_var.reset(fields_token)
        request_id_var.reset(token)
