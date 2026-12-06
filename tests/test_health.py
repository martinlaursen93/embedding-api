"""Tests for the /health and /ready endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.embedder import State
from tests.fakes import FakeEmbedder


@pytest.mark.parametrize(
    ("state", "expected_code", "expected_status"),
    [
        ("loading", 200, "ok"),  # alive while loading: don't get restarted
        ("ready", 200, "ok"),
        ("failed", 503, "failed"),
    ],
)
def test_health_by_model_state(
    client: TestClient,
    fake_embedder: FakeEmbedder,
    state: State,
    expected_code: int,
    expected_status: str,
) -> None:
    fake_embedder.state = state

    response = client.get("/health")

    assert response.status_code == expected_code
    assert response.json() == {"status": expected_status}


@pytest.mark.parametrize(
    ("state", "expected_code"),
    [
        ("loading", 503),
        ("ready", 200),
        ("failed", 503),
    ],
)
def test_ready_by_model_state(
    client: TestClient, fake_embedder: FakeEmbedder, state: State, expected_code: int
) -> None:
    fake_embedder.state = state

    response = client.get("/ready")

    assert response.status_code == expected_code
    assert response.json() == {"status": state}
