"""The only file that can reach Gemini. Everything else talks to the ``Model`` shape.

Nothing here runs unless every check in ``live.py`` passes.

Facts taken from Google's documentation in December 2026, to confirm with the first few calls:
- the prompt count already includes cached tokens
- thinking tokens are counted apart from the answer and charged as output
- the output limit covers the answer and the thinking together
- calls that fail with a 400 or 500 error aren't charged
"""

from __future__ import annotations

import hashlib
from typing import Any

import httpx2 as httpx  # the network library that Google's package uses
from google import genai
from google.genai import errors, types

from refund_lab.files import DataError
from refund_lab.model import Photo, Request, Response, ServiceError, ServiceRefused, Usage

BUSY = {429, 500, 502, 503, 504}  # worth trying again, and not charged
UNKNOWN = {408, 499}  # Google may have finished the work


class GeminiModel:
    def __init__(self, key: str, timeout_seconds: int, client_args: dict | None = None) -> None:
        self._key = key
        self._client = genai.Client(
            api_key=key,
            vertexai=False,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=timeout_seconds * 1000,
                # The library must never retry by itself. Hidden retries aren't saved or counted.
                retry_options=types.HttpRetryOptions(attempts=1),
                client_args=client_args,  # tests put a pretend network here
            ),
        )

    def send(self, request: Request, attempt: int) -> Response:
        contents = [
            types.Content(role=m.role, parts=[
                *([_photo_part(m.photo)] if m.photo else []), types.Part.from_text(text=m.text)])
            for m in request.messages
        ]
        config = types.GenerateContentConfig(
            system_instruction=request.system,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json" if request.wants_json else "text/plain",
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(request.thinking_level.upper())),
            media_resolution=types.MediaResolution(
                f"MEDIA_RESOLUTION_{request.photo_resolution.upper()}"),
        )
        try:
            answer = self._client.models.generate_content(
                model=request.model, contents=contents, config=config)
        except errors.APIError as exc:
            words = self._hide_key(f"{exc.code} {exc.status}: {exc.message}")
            if exc.code in BUSY:
                raise ServiceError(words, may_be_charged=False) from None
            if exc.code in UNKNOWN:
                raise ServiceError(words, may_be_charged=True) from None
            raise ServiceRefused(words) from None
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # The connection never opened, so nothing was sent.
            raise ServiceError(self._hide_key(f"no connection: {exc}"), False) from None
        except httpx.HTTPError as exc:
            raise ServiceError(
                self._hide_key(f"{type(exc).__name__}: {exc}"), may_be_charged=True) from None
        return to_response(answer)

    def _hide_key(self, text: str) -> str:
        return text.replace(self._key, "[key]")


def _photo_part(photo: Photo) -> types.Part:
    if photo.path is None:
        raise DataError("A real run needs real photos")
    data = photo.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise DataError(f"{photo.path.name} changed after the run started")
    return types.Part.from_bytes(data=data, mime_type=photo.mime_type)


def to_response(answer: Any) -> Response:
    """Turn Google's reply into ours, and keep the original beside it."""
    raw = answer.model_dump_json(exclude_none=True, exclude={"sdk_http_response"})
    meta = answer.usage_metadata
    if meta is None or meta.prompt_token_count is None:
        raise ServiceError(f"the reply had no token count: {raw[:500]}", may_be_charged=True)
    photo = sum(d.token_count or 0 for d in meta.prompt_tokens_details or []
                if d.modality == types.MediaModality.IMAGE)
    usage = Usage(
        input_tokens=meta.prompt_token_count,
        cached_tokens=meta.cached_content_token_count or 0,
        photo_tokens=photo,
        output_tokens=meta.candidates_token_count or 0,
        thinking_tokens=meta.thoughts_token_count or 0,
    )
    text, finished = "", "blocked"
    if answer.candidates:
        first = answer.candidates[0]
        parts = (first.content.parts if first.content else None) or []
        text = "".join(p.text for p in parts if p.text and not p.thought)
        finished = first.finish_reason.value.lower() if first.finish_reason else "unknown"
    elif answer.prompt_feedback and answer.prompt_feedback.block_reason:
        finished = f"blocked: {answer.prompt_feedback.block_reason.value.lower()}"
    return Response(text=text, usage=usage, model_version=answer.model_version or "not given",
                    finished=finished, raw=raw)
