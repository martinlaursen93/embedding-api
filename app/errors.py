"""Error responses: every error body carries the request ID and never user input."""

import logging
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.logging_setup import request_id_var
from app.schemas import ErrorResponse, ValidationErrorItem, ValidationErrorResponse

logger = logging.getLogger(__name__)

# Allow-list, not deny-list: a key added by a future FastAPI/Pydantic version
# can't start leaking data. Limits (e.g. max length) are already in "msg".
_SAFE_ERROR_KEYS = ("type", "loc", "msg")


def _current_request_id() -> str:
    # Always set: these handlers run inside the log_requests middleware.
    return request_id_var.get() or ""


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """422 without the rejected values.

    FastAPI's default echoes each invalid value back. That value may be a user's
    text, and error bodies tend to end up in logs of proxies and clients. `loc`
    still says exactly which field or text failed.
    """
    body = ValidationErrorResponse(
        detail=[
            ValidationErrorItem(**{key: error[key] for key in _SAFE_ERROR_KEYS})
            for error in exc.errors()
        ],
        request_id=_current_request_id(),
    )
    return JSONResponse(status_code=422, content=body.model_dump())


async def http_error_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Our own HTTPExceptions (e.g. 503) and Starlette's 404/405, with the request ID."""
    body = ErrorResponse(detail=str(exc.detail), request_id=_current_request_id())
    return JSONResponse(
        status_code=exc.status_code, content=body.model_dump(), headers=exc.headers
    )


async def catch_unhandled_errors(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Turn a crash into a generic 500 that carries the request ID.

    Must run inside log_requests. Starlette's own catch-all runs outside all
    middleware, where the request ID is already gone, and it re-raises, so the
    traceback would be logged twice.
    """
    try:
        return await call_next(request)
    except Exception:
        # The traceback goes to the log only. Our code never puts input texts in
        # exception messages; a library's message could, which we accept.
        logger.exception("unhandled error")
        body = ErrorResponse(
            detail="Internal server error.", request_id=_current_request_id()
        )
        return JSONResponse(status_code=500, content=body.model_dump())
