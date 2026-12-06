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

    @field_validator("log_level", mode="before")
    @classmethod
    def _uppercase_log_level(cls, value: object) -> object:
        # People write LOG_LEVEL=debug; accept it instead of failing startup.
        return value.upper() if isinstance(value, str) else value
