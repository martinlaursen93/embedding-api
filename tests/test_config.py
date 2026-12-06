"""Tests for Settings."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def test_log_level_defaults_to_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    assert Settings().log_level == "INFO"


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        ("DEBUG", "DEBUG"),
        ("warning", "WARNING"),
        ("Error", "ERROR"),
    ],
)
def test_log_level_read_from_env_case_insensitively(
    monkeypatch: pytest.MonkeyPatch, env_value: str, expected: str
) -> None:
    monkeypatch.setenv("LOG_LEVEL", env_value)

    assert Settings().log_level == expected


@pytest.mark.parametrize("env_value", ["verbose", "", "INFO "])
def test_invalid_log_level_is_rejected(
    monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    monkeypatch.setenv("LOG_LEVEL", env_value)

    with pytest.raises(ValidationError):
        Settings()
