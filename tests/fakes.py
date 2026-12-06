"""Test doubles."""

from app.embedder import InputType, State

EMBEDDING_DIM = 1024


class FakeEmbedder:
    """Stands in for Embedder: no model, deterministic output, records its inputs."""

    def __init__(self, state: State = "ready") -> None:
        self.state: State = state
        self.calls: list[tuple[list[str], InputType]] = []
        # Set to make encode() report these truncation flags instead of all False.
        self.truncated: list[bool] | None = None
        # Set to make encode() raise, as a crashing model would.
        self.error: Exception | None = None

    def start_loading(self) -> None:
        """No-op: tests set `state` directly."""

    def encode(
        self, texts: list[str], input_type: InputType
    ) -> tuple[list[list[float]], list[bool]]:
        if self.state != "ready":
            raise RuntimeError("encode() called before the model finished loading")
        self.calls.append((list(texts), input_type))
        if self.error is not None:
            raise self.error
        # Text i gets the unit vector along axis i: distinct and length 1.
        vectors = [
            [1.0 if axis == i % EMBEDDING_DIM else 0.0 for axis in range(EMBEDDING_DIM)]
            for i in range(len(texts))
        ]
        return vectors, self.truncated or [False] * len(texts)
