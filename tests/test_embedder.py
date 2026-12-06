"""Tests for the Embedder's pure helpers and its loading states (no real model)."""

import logging

import pytest

from app.embedder import Embedder, InputType, add_prefix, is_truncated


@pytest.mark.parametrize(
    ("texts", "input_type", "expected"),
    [
        (["hello"], "query", ["query: hello"]),
        (["hello"], "passage", ["passage: hello"]),
        (["a", "b", "c"], "passage", ["passage: a", "passage: b", "passage: c"]),
        ([], "query", []),
        # The text itself must never change, whatever it contains.
        ([""], "query", ["query: "]),
        (["  padded  \n"], "query", ["query:   padded  \n"]),
        (["Æble 南瓜"], "passage", ["passage: Æble 南瓜"]),
        # Already-prefixed text is not special-cased: the client sent it as data.
        (["query: hi"], "query", ["query: query: hi"]),
    ],
)
def test_add_prefix(
    texts: list[str], input_type: InputType, expected: list[str]
) -> None:
    assert add_prefix(texts, input_type) == expected


@pytest.mark.parametrize(
    ("token_count", "expected"),
    [
        (1, False),
        (511, False),
        (512, False),  # exactly at the limit still fits
        (513, True),
        (10_000, True),
    ],
)
def test_is_truncated(token_count: int, expected: bool) -> None:
    assert is_truncated(token_count, max_seq_length=512) is expected


def make_embedder() -> Embedder:
    return Embedder(model_name="some/model", revision="abc123", device="cpu", batch_size=8)


def test_starts_in_loading_state() -> None:
    assert make_embedder().state == "loading"


def test_successful_load_becomes_ready_and_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        "app.embedder.SentenceTransformer",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    caplog.set_level(logging.INFO)
    embedder = make_embedder()

    embedder.start_loading().join()

    assert embedder.state == "ready"
    assert calls == [(("some/model",), {"revision": "abc123", "device": "cpu"})]
    assert "model loaded" in caplog.messages


def test_failed_load_becomes_failed_and_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken_model(*args: object, **kwargs: object) -> None:
        raise OSError("download failed")

    monkeypatch.setattr("app.embedder.SentenceTransformer", broken_model)
    embedder = make_embedder()

    embedder.start_loading().join()

    assert embedder.state == "failed"
    [record] = [r for r in caplog.records if r.message == "model load failed"]
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None


def test_encode_before_ready_raises() -> None:
    with pytest.raises(RuntimeError):
        make_embedder().encode(["hello"], "query")
