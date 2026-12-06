"""Application factory and routes."""

from fastapi import FastAPI

from app.config import Settings
from app.logging_setup import configure_logging, log_requests

# Not read from package metadata: this is an uninstalled app, so
# importlib.metadata cannot see it. Keep in sync with pyproject.toml.
VERSION = "0.1.0"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application. Settings come from env vars unless given."""
    settings = settings or Settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title="Embedding API",
        version=VERSION,
        description=(
            "Multilingual text embeddings from intfloat/multilingual-e5-large."
        ),
    )
    app.middleware("http")(log_requests)

    @app.get("/health", summary="Liveness check")
    def health() -> dict[str, str]:
        """Report that the process is up."""
        return {"status": "ok"}

    return app


app = create_app()
