"""Tests for JSON logging, request IDs and the access log."""

import io
import json
import logging
import sys
import uuid
from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.logging_setup import (
    JsonFormatter,
    configure_logging,
    request_id_var,
    resolve_request_id,
)
from app.main import create_app
from tests.fakes import FakeEmbedder

ReadLines = Callable[[], list[dict[str, object]]]


@pytest.fixture
def log_lines() -> Iterator[ReadLines]:
    """Capture everything logged during the test, as parsed JSON lines."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield lambda: [json.loads(line) for line in stream.getvalue().splitlines()]
    finally:
        root.removeHandler(handler)


def access_lines(read: ReadLines) -> list[dict[str, object]]:
    return [line for line in read() if line["logger"] == "app.access"]


def is_uuid4(value: str) -> bool:
    try:
        return uuid.UUID(value).version == 4
    except ValueError:
        return False


# --- resolve_request_id -----------------------------------------------------


@pytest.mark.parametrize(
    "header_value",
    ["abc-123", "a.b_c-D", "0", "x" * 64],
)
def test_safe_request_id_is_kept(header_value: str) -> None:
    assert resolve_request_id(header_value) == header_value


@pytest.mark.parametrize(
    "header_value",
    [
        None,
        "",
        "x" * 65,
        "has space",
        "a/b",
        "æøå",
        "abc\nforged-log-line",
    ],
)
def test_unsafe_or_missing_request_id_is_replaced(header_value: str | None) -> None:
    result = resolve_request_id(header_value)

    assert result != header_value
    assert is_uuid4(result)


# --- middleware --------------------------------------------------------------


def test_valid_request_id_is_echoed_and_logged(
    client: TestClient, log_lines: ReadLines
) -> None:
    response = client.get("/health", headers={"X-Request-ID": "abc-123"})

    assert response.headers["X-Request-ID"] == "abc-123"
    assert access_lines(log_lines)[0]["request_id"] == "abc-123"


def test_invalid_request_id_is_replaced_in_response(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "not valid!"})

    assert is_uuid4(response.headers["X-Request-ID"])


def test_each_request_gets_its_own_id(client: TestClient) -> None:
    first = client.get("/health").headers["X-Request-ID"]
    second = client.get("/health").headers["X-Request-ID"]

    assert first != second


def test_one_access_line_per_request(client: TestClient, log_lines: ReadLines) -> None:
    response = client.get("/health")

    [line] = access_lines(log_lines)
    assert line["request_id"] == response.headers["X-Request-ID"]
    assert line["method"] == "GET"
    assert line["path"] == "/health"
    assert line["status"] == 200
    assert isinstance(line["latency_ms"], float)
    assert line["latency_ms"] >= 0


def test_query_string_is_not_logged(client: TestClient, log_lines: ReadLines) -> None:
    client.get("/health?secret=do-not-log-me")

    # Only the access line: the test's own HTTP client logs the full URL.
    [line] = access_lines(log_lines)
    assert line["path"] == "/health"
    assert "do-not-log-me" not in json.dumps(line)


def test_crashing_handler_is_logged_as_500(log_lines: ReadLines) -> None:
    app = create_app(Settings(log_level="INFO"), embedder=FakeEmbedder())  # type: ignore[arg-type]

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/boom")

    assert response.status_code == 500
    [line] = access_lines(log_lines)
    assert line["path"] == "/boom"
    assert line["status"] == 500


# --- JsonFormatter -----------------------------------------------------------


def make_record(
    fields: dict[str, object] | None = None, exc_info: object = None
) -> logging.LogRecord:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=exc_info,  # type: ignore[arg-type]
    )
    if fields is not None:
        record.fields = fields
    return record


def test_formatter_writes_one_json_line() -> None:
    output = JsonFormatter().format(make_record(fields={"status": 200}))

    assert "\n" not in output
    entry = json.loads(output)
    assert entry["level"] == "INFO"
    assert entry["logger"] == "test"
    assert entry["message"] == "hello world"
    assert entry["status"] == 200
    assert "ts" in entry
    assert "request_id" not in entry  # no request in progress


def test_formatter_includes_current_request_id() -> None:
    token = request_id_var.set("req-1")
    try:
        entry = json.loads(JsonFormatter().format(make_record()))
    finally:
        request_id_var.reset(token)

    assert entry["request_id"] == "req-1"


def test_formatter_keeps_traceback_on_one_line() -> None:
    try:
        raise ValueError("bad")
    except ValueError:
        output = JsonFormatter().format(make_record(exc_info=sys.exc_info()))

    assert "\n" not in output
    assert "ValueError: bad" in json.loads(output)["exc_info"]


# --- configure_logging -------------------------------------------------------


def test_configure_logging_is_idempotent_and_silences_uvicorn_access() -> None:
    configure_logging("WARNING")
    configure_logging("INFO")

    root = logging.getLogger()
    assert sum(h.name == "app-json" for h in root.handlers) == 1
    assert root.level == logging.INFO
    assert logging.getLogger("uvicorn.access").disabled
    assert logging.getLogger("uvicorn").propagate
