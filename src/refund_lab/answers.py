"""Check what a model wrote before anything uses it."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, StrictBool, ValidationError, model_validator

from refund_lab.files import explain
from refund_lab.schemas import Decision, Record, check_decision_and_amount

NOT_YET = "not_yet"


class UnusableAnswer(Exception):
    """The model answered, but the answer is empty, cut off, malformed or impossible."""


class FactStatus(StrEnum):
    STATED = "stated"
    UNCLEAR = "unclear"
    MISSING = "missing"


class Answer(Record):
    """The decision step. The first three fields drive System C's look-again rule."""

    deciding_fact: str = Field(min_length=1)
    fact_status: FactStatus
    evidence_conflicts: StrictBool
    decision: str = Field(pattern=r"^(full|part|reject|ask|not_yet)$")
    refund_inr: float = Field(ge=0)
    reason: str = Field(min_length=1)
    reply: str = Field(min_length=1)

    @model_validator(mode="after")
    def _amount(self) -> Answer:
        same_as = Decision.ASK if self.decision == NOT_YET else Decision(self.decision)
        check_decision_and_amount(same_as, self.refund_inr)
        return self


class Facts(Record):
    """System D's fixed record, used in place of a written summary."""

    main_item: str | None
    visible_count: int | None = Field(ge=0)
    anything_hidden: StrictBool | None
    label_text: str | None
    packaging_condition: str | None
    food_outside_packaging: str | None
    inside_view: str | None
    evidence_sufficient: StrictBool | None


def read_text(text: str) -> str:
    if not text.strip():
        raise UnusableAnswer("the answer is empty")
    return text.strip()


def read_facts(text: str) -> str:
    try:
        return Facts.model_validate_json(text).model_dump_json(indent=1)
    except ValidationError as exc:
        raise UnusableAnswer(explain(exc)) from exc


def read_answer(text: str, order_value: float, may_wait: bool) -> Answer:
    try:
        answer = Answer.model_validate_json(text)
    except ValidationError as exc:
        raise UnusableAnswer(explain(exc)) from exc
    if answer.decision == NOT_YET and not may_wait:
        raise UnusableAnswer("a decision was required, but the model said 'not_yet'")
    if answer.decision == Decision.FULL and answer.refund_inr != order_value:
        raise UnusableAnswer(f"'full' must refund {order_value:g}, not {answer.refund_inr:g}")
    if answer.decision == Decision.PART and answer.refund_inr >= order_value:
        raise UnusableAnswer("'part' must refund less than the order value")
    return answer
