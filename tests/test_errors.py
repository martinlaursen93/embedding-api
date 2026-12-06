"""Tests for error responses: shape, request ID, no leaks, queue timeout."""

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from app.config import Settings
from app.embedder import InputType
from app.main import create_app
from tests.fakes import FakeEmbedder

ReadLines = Callable[[], list[dict[str, object]]]

MAX_CHARS = Settings().max_text_chars
VALID = {"texts": ["hej"], "input_type": "query"}


def test_422_has_request_id_and_no_input(client: TestClient) -> None:
    response = client.post("/embed", json={"texts": [" "], "input_type": "query"})

    assert response.status_code == 422
    body = response.json()
    assert body["request_id"] == response.headers["X-Request-ID"]
    [error] = body["detail"]
    assert set(error) == {"type", "loc", "msg"}
    assert error["loc"] == ["body", "texts", 0]


def test_503_while_loading_has_request_id(
    client: TestClient, fake_embedder: FakeEmbedder
) -> None:
    fake_embedder.state = "loading"

    response = client.post("/embed", json=VALID)

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Model is not ready.",
        "request_id": response.headers["X-Request-ID"],
    }


def test_404_has_request_id(client: TestClient) -> None:
    response = client.get("/nope")

    assert response.status_code == 404
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_crash_gives_generic_500_and_logs_traceback_once(
    client: TestClient, fake_embedder: FakeEmbedder, log_lines: ReadLines
) -> None:
    fake_embedder.error = RuntimeError("model exploded")

    response = client.post("/embed", json=VALID)

    request_id = response.headers["X-Request-ID"]
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error.", "request_id": request_id}
    assert "model exploded" not in response.text
    assert "Traceback" not in response.text

    lines = log_lines()
    [error_line] = [line for line in lines if "exc_info" in line]
    assert error_line["request_id"] == request_id
    assert "RuntimeError: model exploded" in str(error_line["exc_info"])
    [access_line] = [line for line in lines if line["logger"] == "app.access"]
    assert access_line["status"] == 500


def test_inference_slot_is_freed_after_a_crash(
    client: TestClient, fake_embedder: FakeEmbedder
) -> None:
    fake_embedder.error = RuntimeError("boom")
    assert client.post("/embed", json=VALID).status_code == 500

    fake_embedder.error = None
    # With a leaked slot this would wait out the queue timeout and get 503.
    assert client.post("/embed", json=VALID).status_code == 200


def test_input_text_never_appears_in_logs(
    client: TestClient, fake_embedder: FakeEmbedder, log_lines: ReadLines
) -> None:
    marker = "PRIVATE-MARKER-7f3a"

    client.post("/embed", json={"texts": [marker], "input_type": "query"})
    client.post("/embed", json={"texts": [marker + "x" * MAX_CHARS], "input_type": "query"})
    fake_embedder.error = RuntimeError("boom")
    client.post("/embed", json={"texts": [marker], "input_type": "query"})

    lines = log_lines()
    statuses = [line["status"] for line in lines if line["logger"] == "app.access"]
    assert statuses == [200, 422, 500]
    assert marker not in json.dumps(lines)


class BlockingEmbedder(FakeEmbedder):
    """Holds the inference slot until released, to make the next request queue."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def encode(
        self, texts: list[str], input_type: InputType
    ) -> tuple[list[list[float]], list[bool]]:
        self.started.set()
        self.release.wait(timeout=5)
        return super().encode(texts, input_type)


def test_queue_wait_times_out_with_503() -> None:
    embedder = BlockingEmbedder()
    settings = Settings(
        log_level="INFO", max_concurrent_inferences=1, queue_timeout_seconds=0.05
    )
    app = create_app(settings, embedder=embedder)  # type: ignore[arg-type]

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.post, "/embed", json=VALID)
        assert embedder.started.wait(timeout=5)  # first request holds the only slot
        second = client.post("/embed", json=VALID)
        embedder.release.set()
        assert first.result(timeout=5).status_code == 200

    assert second.status_code == 503
    assert second.json()["detail"] == "Server busy, retry later."
