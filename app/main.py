"""Application factory and routes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response

from app.config import Settings
from app.embedder import Embedder
from app.logging_setup import configure_logging, log_requests
from app.schemas import StatusResponse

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
    app.middleware("http")(log_requests)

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

    return app


app = create_app()
