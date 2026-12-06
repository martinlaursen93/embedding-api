"""End-to-end check of Embedder against the real model.

Slow: downloads (~2.2 GB, first run only) and loads the model.
Skipped by default; run with `uv run pytest -m slow`.
"""

import math

import pytest

from app.config import Settings
from app.embedder import Embedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    settings = Settings()
    embedder = Embedder(
        model_name=settings.model_name,
        revision=settings.model_revision,
        device=settings.device,
        batch_size=settings.encode_batch_size,
    )
    embedder.start_loading().join()
    assert embedder.state == "ready"
    return embedder


def test_vectors_are_1024d_and_unit_length(embedder: Embedder) -> None:
    vectors, _ = embedder.encode(["hello world", "hej verden"], "query")

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == 1024
        assert math.isclose(math.fsum(x * x for x in vector), 1.0, abs_tol=1e-4)


def test_danish_query_ranks_relevant_passage_first(embedder: Embedder) -> None:
    # Deliberately obvious, so a failure points at our wiring (vector order,
    # wrong model, unloaded weights), not at the model's quality. Scores are
    # compared with each other, not with fixed numbers: only order is meaningful.
    [query], _ = embedder.encode(["Hvordan laver man rugbrød?"], "query")
    passages, _ = embedder.encode(
        [
            "Rugbrød bages af rugmel, vand, salt og surdej og skal hæve i mange timer.",
            "Københavns Lufthavn ligger på Amager.",
        ],
        "passage",
    )

    relevant, irrelevant = (
        math.fsum(q * p for q, p in zip(query, passage)) for passage in passages
    )
    assert relevant > irrelevant


def test_long_text_is_flagged_as_truncated(embedder: Embedder) -> None:
    _, truncated = embedder.encode(["a short text", "word " * 600], "passage")

    assert truncated == [False, True]
