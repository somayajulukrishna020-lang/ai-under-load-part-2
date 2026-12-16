"""What goes to an AI model and what comes back. Every model, mock or real, uses these shapes."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from refund_lab.files import DataError
from refund_lab.schemas import Case

PHOTO_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
               ".webp": "image/webp"}


class Shape(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Photo(Shape):
    """A photo, known by the fingerprint of its content. The path is never saved or sent."""

    sha256: str
    mime_type: str = "image/jpeg"
    path: Path | None = Field(default=None, exclude=True)


class Message(Shape):
    role: str = Field(pattern=r"^(user|model)$")
    text: str
    photo: Photo | None = None


class Request(Shape):
    """One complete call. Models remember nothing, so the whole chat is sent every time."""

    model: str
    system: str
    messages: list[Message]
    wants_json: bool
    max_output_tokens: int
    photo_resolution: str
    thinking_level: str

    def key(self, scope: str) -> str:
        """Same content and same scope give the same key, so the answer can be shared.

        The scope names the case, the kind of notes and the repeat. Without it, two photos that
        happened to get the same summary would share one decision and stop being separate cases.
        """
        return hashlib.sha256(f"{scope}\n{self.model_dump_json()}".encode()).hexdigest()


class Usage(Shape):
    """Tokens for one call. ``input_tokens`` already includes the cached and photo tokens."""

    input_tokens: int = Field(ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    photo_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    thinking_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _parts_fit(self) -> Usage:
        if max(self.cached_tokens, self.photo_tokens) > self.input_tokens:
            raise ValueError("cached and photo tokens can't be more than all input tokens")
        return self


class Response(Shape):
    text: str
    usage: Usage
    model_version: str
    finished: str = "stop"  # anything else means the answer was cut off or blocked
    raw: str | None = None  # everything the service sent back, kept for checking later


class ServiceError(Exception):
    """The service didn't give an answer.

    ``may_be_charged`` is True when we can't know, for example after a timeout. The spending
    record then assumes the worst.
    """

    def __init__(self, message: str, may_be_charged: bool) -> None:
        super().__init__(message)
        self.may_be_charged = may_be_charged


class ServiceRefused(Exception):
    """The service will refuse every call until a person fixes something, such as the key."""

    may_be_charged = False


class Model(Protocol):
    def send(self, request: Request, attempt: int) -> Response: ...


def load_photos(cases: list[Case], folder: Path) -> dict[str, Photo]:
    """Real photos, for a real run. Stops if any photo is missing."""
    missing = [c.photo_file for c in cases if not (folder / c.photo_file).exists()]
    if missing:
        raise DataError(f"{len(missing)} photos are missing, for example {missing[0]}")
    return {
        c.case_id: Photo(
            sha256=hashlib.sha256((folder / c.photo_file).read_bytes()).hexdigest(),
            mime_type=PHOTO_TYPES[Path(c.photo_file).suffix],
            path=folder / c.photo_file,
        )
        for c in cases
    }


def pretend_photos(cases: list[Case]) -> dict[str, Photo]:
    """Stand-ins for a mock run. No photo file is opened."""
    return {
        c.case_id: Photo(sha256=hashlib.sha256(f"pretend {c.case_id}".encode()).hexdigest())
        for c in cases
    }
