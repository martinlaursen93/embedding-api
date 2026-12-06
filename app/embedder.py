"""The embedding model: loading, prefixing, truncation check and encoding.

Plain Python on purpose: nothing here knows about HTTP or Pydantic.
"""

import logging
import threading
import time
from typing import Literal

from sentence_transformers import SentenceTransformer

InputType = Literal["query", "passage"]
State = Literal["loading", "ready", "failed"]

# From the model card: every input must carry one of these prefixes.
_PREFIXES: dict[InputType, str] = {"query": "query: ", "passage": "passage: "}

logger = logging.getLogger(__name__)


def add_prefix(texts: list[str], input_type: InputType) -> list[str]:
    """Prefix each text as the model expects for the given input type."""
    prefix = _PREFIXES[input_type]
    return [prefix + text for text in texts]


def is_truncated(token_count: int, max_seq_length: int) -> bool:
    """Whether the model will cut an input of this many tokens (special tokens included)."""
    return token_count > max_seq_length


class Embedder:
    """Loads the model once, in the background, and turns texts into vectors."""

    def __init__(
        self, model_name: str, revision: str, device: str, batch_size: int
    ) -> None:
        self._model_name = model_name
        self._revision = revision
        self._device = device
        self._batch_size = batch_size
        self._model: SentenceTransformer | None = None
        self.state: State = "loading"

    def start_loading(self) -> threading.Thread:
        """Load the model in a background thread, so the server can answer meanwhile.

        Daemon thread: stopping the server mid-load should not wait for it.
        """
        thread = threading.Thread(target=self._load, name="model-loader", daemon=True)
        thread.start()
        return thread

    def _load(self) -> None:
        fields = {"model": self._model_name, "revision": self._revision}
        start = time.perf_counter()
        try:
            model = SentenceTransformer(
                self._model_name, revision=self._revision, device=self._device
            )
        except Exception:
            logger.exception("model load failed", extra={"fields": fields})
            self.state = "failed"
            return
        self._model = model
        self.state = "ready"
        load_ms = round((time.perf_counter() - start) * 1000)
        logger.info("model loaded", extra={"fields": {**fields, "load_ms": load_ms}})

    def encode(
        self, texts: list[str], input_type: InputType
    ) -> tuple[list[list[float]], list[bool]]:
        """Embed texts. Returns unit-length vectors and, per text, whether it was truncated."""
        if self._model is None:
            raise RuntimeError("encode() called before the model finished loading")
        prefixed = add_prefix(texts, input_type)
        # Count tokens of the prefixed text, as the model sees it.
        token_ids = self._model.tokenizer(prefixed)["input_ids"]
        truncated = [
            is_truncated(len(ids), self._model.max_seq_length) for ids in token_ids
        ]
        vectors = self._model.encode(
            prefixed, batch_size=self._batch_size, normalize_embeddings=True
        )
        return vectors.tolist(), truncated
