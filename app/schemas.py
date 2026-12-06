"""Request and response bodies of the HTTP API."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from app.config import Settings
from app.embedder import InputType

# Pydantic fixes field limits when the class is defined, so the request limits
# are read from the environment once, at import. They can't change at runtime.
_limits = Settings()


def _reject_blank(text: str) -> str:
    # Whitespace-only input embeds to noise; reject it instead of guessing.
    # The text is never modified.
    if not text.strip():
        raise ValueError("text must contain non-whitespace characters")
    return text


Text = Annotated[
    str,
    StringConstraints(min_length=1, max_length=_limits.max_text_chars),
    AfterValidator(_reject_blank),
]


class StatusResponse(BaseModel):
    """Body of /health and /ready."""

    status: Literal["ok", "ready", "loading", "failed"] = Field(
        description=(
            "'ok': process is alive. 'ready': model loaded, /embed can be used. "
            "'loading': model still loading. 'failed': model could not be loaded."
        ),
    )


class EmbedRequest(BaseModel):
    """Body of POST /embed."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "texts": [
                        "Hvor meget protein skal en voksen spise om dagen?",
                        "Hvordan laver man rugbrød?",
                    ],
                    "input_type": "query",
                }
            ]
        },
    )

    texts: list[Text] = Field(
        min_length=1,
        max_length=_limits.max_texts_per_request,
        description=(
            f"Texts to embed: 1-{_limits.max_texts_per_request} items, each "
            f"1-{_limits.max_text_chars} characters and not whitespace-only. "
            "Any language. Texts over 512 tokens are truncated (see `truncated`)."
        ),
    )
    input_type: InputType = Field(
        description=(
            "'query': search queries, and also symmetric tasks (semantic similarity, "
            "paraphrase or bitext matching) and embeddings used as features "
            "(classification, clustering). 'passage': documents to be retrieved by "
            "queries. For search, embed documents as 'passage' and the search text as "
            "'query'. Embeddings of different input types are not interchangeable."
        ),
    )


_REQUEST_ID_DESCRIPTION = (
    "ID of this request, also sent in the X-Request-ID header. "
    "Quote it when reporting a problem."
)


class ErrorResponse(BaseModel):
    """Body of every error response except 422."""

    detail: str = Field(description="What went wrong.")
    request_id: str = Field(description=_REQUEST_ID_DESCRIPTION)


class ValidationErrorItem(BaseModel):
    """One problem found in a request."""

    type: str = Field(description="Machine-readable error type, e.g. 'string_too_long'.")
    loc: list[str | int] = Field(
        description="Where the problem is, e.g. ['body', 'texts', 3] for the fourth text."
    )
    msg: str = Field(description="Human-readable explanation.")


class ValidationErrorResponse(BaseModel):
    """Body of a 422. The rejected values are deliberately not echoed back."""

    detail: list[ValidationErrorItem] = Field(description="One entry per problem found.")
    request_id: str = Field(description=_REQUEST_ID_DESCRIPTION)


class EmbedResponse(BaseModel):
    """Body of a successful POST /embed."""

    model: str = Field(description="Hugging Face ID of the model that made the embeddings.")
    dimension: int = Field(description="Length of each embedding vector.")
    embeddings: list[list[float]] = Field(
        description=(
            "One vector per input text, in input order. Vectors are L2-normalised, so "
            "the dot product is the cosine similarity. Scores typically fall between "
            "0.7 and 1.0 for this model; only their relative order is meaningful."
        ),
    )
    truncated: list[bool] = Field(
        description=(
            "Per input text, in input order: true if the text was longer than the "
            "model's 512-token limit and only its beginning was embedded."
        ),
    )
