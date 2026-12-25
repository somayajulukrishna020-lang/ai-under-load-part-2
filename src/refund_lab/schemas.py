"""The shape of every record in the study.

The study keeps three kinds of information apart:

1. ``Case``       what the AI systems and the labellers may see
2. ``Staging``    what really happened, known only to the author
3. ``Label``      what a human labeller decided from the photo and the policy

``extra="forbid"`` makes Python stop with an error if a file has a column that doesn't belong.
That is how the code prevents the staged truth from slipping into a ``Case`` by accident.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

CASE_ID = r"^CASE_\d{3}$"
PHOTO_FILE = r"^CASE_\d{3}\.(jpg|jpeg|png|webp)$"


class Decision(StrEnum):
    FULL = "full"
    PART = "part"
    REJECT = "reject"
    ASK = "ask"


class Evidence(StrEnum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    NOT_ENOUGH = "not_enough"


class Sureness(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Case(Record):
    """Everything an AI system or a labeller is allowed to see."""

    case_id: str = Field(pattern=CASE_ID)
    photo_file: str = Field(pattern=PHOTO_FILE)
    claim: str = Field(min_length=1)
    order_details: str = Field(min_length=1)
    order_value_inr: float = Field(gt=0)
    policy_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _photo_matches_case(self) -> Case:
        if self.photo_file.split(".")[0] != self.case_id:
            raise ValueError(f"photo {self.photo_file} doesn't belong to {self.case_id}")
        return self


def check_decision_and_amount(decision: Decision, refund: float) -> None:
    """A refund decision needs an amount. The other decisions must not have one."""
    if decision in (Decision.FULL, Decision.PART) and refund <= 0:
        raise ValueError(f"decision '{decision}' needs a refund amount above 0")
    if decision in (Decision.REJECT, Decision.ASK) and refund != 0:
        raise ValueError(f"decision '{decision}' must have a refund amount of 0")


class Staging(Record):
    """Private. What the author set up. Never sent to a model or a labeller."""

    case_id: str = Field(pattern=CASE_ID)
    setup_id: str = Field(min_length=1)
    group: str = Field(pattern=r"^(family|control)$")
    split: str = Field(pattern=r"^(pilot|main)$")
    photo_shows: str = Field(min_length=1)
    claim_is_genuine: bool
    planned_decision: Decision
    planned_refund_inr: float = Field(ge=0)
    truly_owed_inr: float = Field(ge=0)

    @model_validator(mode="after")
    def _amount(self) -> Staging:
        check_decision_and_amount(self.planned_decision, self.planned_refund_inr)
        if self.claim_is_genuine != (self.truly_owed_inr > 0):
            raise ValueError("a genuine claim is owed money, and a false claim is owed nothing")
        return self


class Label(Record):
    """One labeller's answer for one case."""

    case_id: str = Field(pattern=CASE_ID)
    evidence: Evidence
    decision: Decision
    refund_inr: float = Field(ge=0)
    reason: str = Field(min_length=1)
    sureness: Sureness

    @model_validator(mode="after")
    def _consistent(self) -> Label:
        check_decision_and_amount(self.decision, self.refund_inr)
        # The policy says: if the photo isn't enough, ask. If you ask, it's because of that.
        if (self.evidence is Evidence.NOT_ENOUGH) != (self.decision is Decision.ASK):
            raise ValueError("evidence 'not_enough' and decision 'ask' must be used together")
        return self


class Reference(Record):
    """The right answer under the policy, which every AI system is scored against."""

    case_id: str = Field(pattern=CASE_ID)
    decision: Decision
    refund_inr: float = Field(ge=0)
    settled_by: str = Field(pattern=r"^(agreement|majority|tie_breaker|published_date)$")
