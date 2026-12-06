"""Service configuration, read from environment variables."""

from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """All tunables of the service. Each field maps to an env var of the same name."""

    log_level: LogLevel = Field(
        default="INFO",
        description="Minimum level of log lines to emit (case-insensitive).",
    )
    model_name: str = Field(
        default="intfloat/multilingual-e5-large",
        description="Hugging Face model ID to load.",
    )
    model_revision: str = Field(
        default="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        description="Model commit hash. Pinned so every deploy gets the same weights.",
    )
    device: str = Field(
        default="cpu",
        description="Torch device to run the model on, e.g. 'cpu' or 'cuda'.",
    )
    encode_batch_size: int = Field(
        default=32,
        gt=0,
        description="Max texts per forward pass. Caps memory use per request.",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_log_level(cls, value: object) -> object:
        # People write LOG_LEVEL=debug; accept it instead of failing startup.
        return value.upper() if isinstance(value, str) else value
