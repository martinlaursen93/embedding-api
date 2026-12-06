"""Exception handlers that shape error responses."""

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

# Allow-list, not deny-list: a key added by a future FastAPI/Pydantic version
# can't start leaking data. Limits (e.g. max length) are already in "msg".
_SAFE_ERROR_KEYS = ("type", "loc", "msg")


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """FastAPI's 422, without the rejected values.

    The default echoes each invalid value back. That value may be a user's text,
    and error bodies tend to end up in logs of proxies and clients. `loc` still
    says exactly which field or text failed.
    """
    errors = [
        {key: error[key] for key in _SAFE_ERROR_KEYS if key in error}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})
