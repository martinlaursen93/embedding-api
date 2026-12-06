"""Application factory and routes."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings
from app.embedder import Embedder
from app.errors import (
    catch_unhandled_errors,
    http_error_handler,
    validation_error_handler,
)
from app.logging_setup import add_log_fields, configure_logging, log_requests
from app.schemas import (
    EmbedRequest,
    EmbedResponse,
    ErrorResponse,
    StatusResponse,
    ValidationErrorResponse,
)

# Not read from package metadata: this is an uninstalled app, so
# importlib.metadata cannot see it. Keep in sync with pyproject.toml.
VERSION = "0.1.0"


def get_embedder(request: Request) -> Embedder:
    """The app's Embedder, for use as a route dependency."""
    return request.app.state.embedder


EmbedderDep = Annotated[Embedder, Depends(get_embedder)]


def create_app(
    settings: Settings | None = None, embedder: Embedder | None = None
) -> FastAPI:
    """Build the FastAPI application.

    Settings come from env vars unless given. Tests pass a fake embedder,
    so the real model is never loaded.
    """
    settings = settings or Settings()
    configure_logging(settings.log_level)
    if embedder is None:
        embedder = Embedder(
            model_name=settings.model_name,
            revision=settings.model_revision,
            device=settings.device,
            batch_size=settings.encode_batch_size,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        embedder.start_loading()
        yield

    app = FastAPI(
        title="Embedding API",
        version=VERSION,
        description=(
            "Multilingual text embeddings from intfloat/multilingual-e5-large."
        ),
        lifespan=lifespan,
    )
    app.state.embedder = embedder
    # The middleware added last runs outermost. log_requests must wrap
    # catch_unhandled_errors, so a crash's 500 still has the request ID.
    app.middleware("http")(catch_unhandled_errors)
    app.middleware("http")(log_requests)
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, http_error_handler)  # type: ignore[arg-type]
    # Bounds parallel model calls: each one uses many CPU threads and its own memory.
    inference_slots = asyncio.Semaphore(settings.max_concurrent_inferences)

    @app.get(
        "/health",
        summary="Liveness check",
        responses={503: {"model": StatusResponse, "description": "Model loading failed."}},
    )
    def health(response: Response, embedder: EmbedderDep) -> StatusResponse:
        """Whether the process is alive. Stays 200 while the model is loading."""
        if embedder.state == "failed":
            response.status_code = 503
            return StatusResponse(status="failed")
        return StatusResponse(status="ok")

    @app.get(
        "/ready",
        summary="Readiness check",
        responses={
            503: {"model": StatusResponse, "description": "Model loading or failed."}
        },
    )
    def ready(response: Response, embedder: EmbedderDep) -> StatusResponse:
        """Whether the model is loaded and /embed can serve requests."""
        if embedder.state != "ready":
            response.status_code = 503
            return StatusResponse(status=embedder.state)
        return StatusResponse(status="ready")

    @app.post(
        "/embed",
        summary="Embed texts",
        responses={
            422: {
                "model": ValidationErrorResponse,
                "description": "Invalid request. `loc` says which field or text.",
            },
            503: {
                "model": ErrorResponse,
                "description": "Model not ready, or server busy. Retry later.",
            },
            500: {"model": ErrorResponse, "description": "Unexpected server error."},
        },
    )
    async def embed(body: EmbedRequest, embedder: EmbedderDep) -> EmbedResponse:
        """Turn each text into an embedding vector, returned in input order.

        Pick `input_type` as described on that field: the model needs it.
        """
        add_log_fields(n_texts=len(body.texts), input_type=body.input_type)
        if embedder.state != "ready":
            raise HTTPException(status_code=503, detail="Model is not ready.")

        # Only the model call holds a slot; everything else runs concurrently.
        # Waiting for a slot is bounded: under load, a fast 503 beats a hang.
        queued_at = time.perf_counter()
        try:
            async with asyncio.timeout(settings.queue_timeout_seconds):
                await inference_slots.acquire()
        except TimeoutError:
            waited_ms = round((time.perf_counter() - queued_at) * 1000, 2)
            add_log_fields(queue_wait_ms=waited_ms)
            raise HTTPException(
                status_code=503, detail="Server busy, retry later."
            ) from None
        try:
            started_at = time.perf_counter()
            vectors, truncated = await run_in_threadpool(
                embedder.encode, body.texts, body.input_type
            )
            finished_at = time.perf_counter()
        finally:
            inference_slots.release()

        add_log_fields(
            n_truncated=sum(truncated),
            queue_wait_ms=round((started_at - queued_at) * 1000, 2),
            inference_ms=round((finished_at - started_at) * 1000, 2),
        )
        return EmbedResponse(
            model=settings.model_name,
            dimension=len(vectors[0]),
            embeddings=vectors,
            truncated=truncated,
        )

    return app


app = create_app()
