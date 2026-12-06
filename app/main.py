"""Application factory and routes."""

from fastapi import FastAPI

# Not read from package metadata: this is an uninstalled app, so
# importlib.metadata cannot see it. Keep in sync with pyproject.toml.
VERSION = "0.1.0"


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(
        title="Embedding API",
        version=VERSION,
        description=(
            "Multilingual text embeddings from intfloat/multilingual-e5-large."
        ),
    )

    @app.get("/health", summary="Liveness check")
    def health() -> dict[str, str]:
        """Report that the process is up."""
        return {"status": "ok"}

    return app


app = create_app()
