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


def test_long_text_is_flagged_as_truncated(embedder: Embedder) -> None:
    _, truncated = embedder.encode(["a short text", "word " * 600], "passage")

    assert truncated == [False, True]
