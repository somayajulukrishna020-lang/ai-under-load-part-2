"""Turn tokens into rupees."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from refund_lab.config import ROOT
from refund_lab.model import Request, Usage


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    starts: date = Field(alias="from")
    input: float = Field(ge=0)
    cached_input: float = Field(ge=0)
    output: float = Field(ge=0)


class PriceBook:
    def __init__(self, prices: dict[str, list[Price]], inr_per_usd: float) -> None:
        self._prices = prices
        self._inr = inr_per_usd

    @classmethod
    def load(cls, inr_per_usd: float, path: Path = ROOT / "configs" / "prices.yaml") -> PriceBook:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls({m: [Price(**p) for p in ps] for m, ps in raw.items()}, inr_per_usd)

    def on(self, model: str, day: date) -> Price:
        """The price that applies on that day. Prices change on 1 January 2027."""
        valid = [p for p in self._prices.get(model, []) if p.starts <= day]
        if not valid:
            raise KeyError(f"No price for {model} on {day}")
        return max(valid, key=lambda p: p.starts)

    def cost_inr(self, usage: Usage, model: str, day: date) -> float:
        """(new input x price) + (cached input x lower price) + (output and thinking x price)"""
        p = self.on(model, day)
        usd = (
            (usage.input_tokens - usage.cached_tokens) * p.input
            + usage.cached_tokens * p.cached_input
            + (usage.output_tokens + usage.thinking_tokens) * p.output
        ) / 1_000_000
        return usd * self._inr

    def most_it_can_cost(self, request: Request, photo_tokens: int, day: date) -> float:
        """A deliberately high guess, made before the call, for the spending stop.

        English needs about 4 characters a token. This assumes 2, no caching, and that every
        allowed output token is used.
        """
        text = len(request.system) + sum(len(m.text) for m in request.messages)
        photos = sum(m.photo is not None for m in request.messages)
        usage = Usage(
            input_tokens=text // 2 + 1 + photos * photo_tokens,
            output_tokens=request.max_output_tokens,
        )
        return self.cost_inr(usage, request.model, day)
