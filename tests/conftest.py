"""Shared test fixtures."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A client for a fresh app instance, with lifespan events run."""
    with TestClient(create_app()) as test_client:
        yield test_client
