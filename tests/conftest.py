"""Shared test fixtures."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A client for a fresh app instance, with lifespan events run."""
    # Explicit settings, so a LOG_LEVEL in the developer's shell can't change tests.
    with TestClient(create_app(Settings(log_level="INFO"))) as test_client:
        yield test_client
