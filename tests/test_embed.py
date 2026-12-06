"""Tests for POST /embed (with the FakeEmbedder, never the real model)."""

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from tests.fakes import EMBEDDING_DIM, FakeEmbedder

ReadLines = Callable[[], list[dict[str, object]]]

# The schema read its limits from Settings at import; use the same values here,
# so these tests follow the defaults when they are tuned.
LIMITS = Settings()
MAX_TEXTS = LIMITS.max_texts_per_request
MAX_CHARS = LIMITS.max_text_chars


def test_returns_one_vector_per_text_in_input_order(client: TestClient) -> None:
    response = client.post(
        "/embed", json={"texts": ["en", "to", "tre"], "input_type": "query"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == LIMITS.model_name
    assert body["dimension"] == EMBEDDING_DIM
    assert all(len(vector) == EMBEDDING_DIM for vector in body["embeddings"])
    # The fake gives text i the unit vector along axis i, so this checks order.
    assert [vector.index(1.0) for vector in body["embeddings"]] == [0, 1, 2]
    assert body["truncated"] == [False, False, False]


def test_texts_and_input_type_reach_the_model_unchanged(
    client: TestClient, fake_embedder: FakeEmbedder
) -> None:
    client.post("/embed", json={"texts": ["  Hej  ", "verden"], "input_type": "passage"})

    # The prefix itself is added inside Embedder.encode (see test_embedder.py).
    assert fake_embedder.calls == [(["  Hej  ", "verden"], "passage")]


def test_truncation_flags_are_passed_through(
    client: TestClient, fake_embedder: FakeEmbedder
) -> None:
    fake_embedder.truncated = [False, True]

    response = client.post("/embed", json={"texts": ["a", "b"], "input_type": "query"})

    assert response.json()["truncated"] == [False, True]


def test_returns_503_while_model_is_loading(
    client: TestClient, fake_embedder: FakeEmbedder
) -> None:
    fake_embedder.state = "loading"

    response = client.post("/embed", json={"texts": ["a"], "input_type": "query"})

    assert response.status_code == 503
    assert fake_embedder.calls == []


def test_adds_embed_fields_to_access_line(
    client: TestClient, fake_embedder: FakeEmbedder, log_lines: ReadLines
) -> None:
    fake_embedder.truncated = [True, False, True]

    client.post("/embed", json={"texts": ["a", "b", "c"], "input_type": "passage"})

    [line] = [line for line in log_lines() if line["logger"] == "app.access"]
    assert line["n_texts"] == 3
    assert line["input_type"] == "passage"
    assert line["n_truncated"] == 2
    assert isinstance(line["queue_wait_ms"], float)
    assert isinstance(line["inference_ms"], float)


@pytest.mark.parametrize(
    "texts",
    [
        ["a"],
        ["a"] * (MAX_TEXTS - 1),
        ["a"] * MAX_TEXTS,
        ["x" * (MAX_CHARS - 1)],
        ["x" * MAX_CHARS],
        [" padded "],
    ],
    ids=["one", "under-max-texts", "max-texts", "under-max-chars", "max-chars", "padded"],
)
def test_accepts_texts_within_limits(client: TestClient, texts: list[str]) -> None:
    response = client.post("/embed", json={"texts": texts, "input_type": "query"})

    assert response.status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"texts": [], "input_type": "query"},
        {"texts": ["a"] * (MAX_TEXTS + 1), "input_type": "query"},
        {"texts": [""], "input_type": "query"},
        {"texts": [" \n\t "], "input_type": "query"},
        {"texts": ["x" * (MAX_CHARS + 1)], "input_type": "query"},
        {"texts": "not a list", "input_type": "query"},
        {"texts": ["a"], "input_type": "document"},
        {"texts": ["a"]},
        {"texts": ["a"], "input_type": "query", "normalize": False},
    ],
    ids=[
        "empty-list",
        "too-many-texts",
        "empty-string",
        "whitespace-only",
        "too-long",
        "not-a-list",
        "wrong-input-type",
        "missing-input-type",
        "extra-field",
    ],
)
def test_rejects_invalid_requests_with_422(
    client: TestClient, fake_embedder: FakeEmbedder, body: dict[str, object]
) -> None:
    response = client.post("/embed", json=body)

    assert response.status_code == 422
    assert fake_embedder.calls == []


def test_422_does_not_echo_the_rejected_text(client: TestClient) -> None:
    secret = "PRIVATE-TEXT-" + "x" * MAX_CHARS

    response = client.post("/embed", json={"texts": ["ok", secret], "input_type": "query"})

    assert response.status_code == 422
    assert "PRIVATE-TEXT" not in response.text
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "texts", 1]  # still says which text failed
