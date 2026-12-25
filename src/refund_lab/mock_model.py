"""A pretend model for offline testing. It can't see photos and doesn't understand the case.

Its decisions are dice rolls fixed by the text of the request, and its token counts are guesses.
It exists to test the machinery. Nothing it says is a finding.
"""

from __future__ import annotations

import json
import random
import re

from refund_lab.model import Request, Response, ServiceError, Usage

NAME = "mock-model"


class MockModel:
    def __init__(
        self, photo_tokens: int, busy: float = 0.0, timeout: float = 0.0, garbled: float = 0.0
    ) -> None:
        self._photo_tokens = photo_tokens
        self._busy, self._timeout, self._garbled = busy, timeout, garbled

    def send(self, request: Request, attempt: int) -> Response:
        # Failures depend on the attempt, so a retry can work. Answers depend only on the request.
        luck = random.Random(f"{request.key('mock')} {attempt}").random()
        if luck < self._busy:
            raise ServiceError("MOCK: service busy", may_be_charged=False)
        if luck < self._busy + self._timeout:
            raise ServiceError("MOCK: timed out", may_be_charged=True)
        text = self._answer(request)
        if luck < self._busy + self._timeout + self._garbled:
            text = ""
        return Response(text=text, usage=self._usage(request, text), model_version=NAME)

    def _answer(self, request: Request) -> str:
        dice = random.Random(request.key("mock"))
        task = request.messages[-1].text
        if not request.wants_json:
            words = re.search(r"in about (\d+) words", task)
            return "MOCK text. " * (int(words[1]) // 2 if words else 4)
        if "- main_item" in task:
            return json.dumps({
                "main_item": "MOCK item", "visible_count": dice.randint(1, 8),
                "anything_hidden": dice.random() < 0.3, "label_text": None,
                "packaging_condition": "MOCK condition", "food_outside_packaging": None,
                "inside_view": None, "evidence_sufficient": dice.random() < 0.7,
            })
        value = float(re.search(r"Order value: ₹([\d.]+)", request.messages[0].text)[1])
        choices = ["full", "part", "reject", "ask"] + ["not_yet"] * ('"not_yet"' in task)
        decision = dice.choice(choices)
        return json.dumps({
            "deciding_fact": "MOCK fact",
            "fact_status": dice.choices(["stated", "unclear", "missing"], [8, 1, 1])[0],
            "evidence_conflicts": dice.random() < 0.05,
            "decision": decision,
            "refund_inr": {"full": value, "part": round(value / 4, 2)}.get(decision, 0),
            "reason": "MOCK reason", "reply": "MOCK reply",
        })

    def _usage(self, request: Request, text: str) -> Usage:
        photos = sum(m.photo is not None for m in request.messages) * self._photo_tokens
        total = photos + sum(len(m.text) for m in request.messages) // 4 + len(request.system) // 4
        later_turn = len(request.messages) > 1
        return Usage(
            input_tokens=total,
            cached_tokens=total // 2 if later_turn else 0,
            photo_tokens=photos,
            output_tokens=len(text) // 4,
            thinking_tokens=50 if request.wants_json else 0,
        )
