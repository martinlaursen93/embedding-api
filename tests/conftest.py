"""Shared test fixtures."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.fakes import FakeEmbedder


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def client(fake_embedder: FakeEmbedder) -> Iterator[TestClient]:
    """A client for a fresh app instance, with lifespan events run."""
    # Explicit settings, so a LOG_LEVEL in the developer's shell can't change tests.
    app = create_app(Settings(log_level="INFO"), embedder=fake_embedder)  # type: ignore[arg-type]
    with TestClient(app) as test_client:
        yield test_client
