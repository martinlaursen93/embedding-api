"""Request and response bodies of the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field


class StatusResponse(BaseModel):
    """Body of /health and /ready."""

    status: Literal["ok", "ready", "loading", "failed"] = Field(
        description=(
            "'ok': process is alive. 'ready': model loaded, /embed can be used. "
            "'loading': model still loading. 'failed': model could not be loaded."
        ),
    )
