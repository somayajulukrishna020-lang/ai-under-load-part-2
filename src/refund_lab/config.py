"""Read the settings files and stop early if a number makes no sense."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
Share = Annotated[float, Field(ge=0, le=1)]
Rupees = Annotated[float, Field(ge=0)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Model(Settings):
    name: str
    fx_inr_per_usd: float = Field(gt=0)
    photo_tokens: int = Field(gt=0)
    photo_resolution: Literal["low", "medium", "high"]
    thinking_level: Literal["minimal", "low", "medium", "high"]
    max_output_tokens: int = Field(gt=0)
    timeout_seconds: int = Field(gt=0)


class Retries(Settings):
    service_attempts: int = Field(ge=1)
    answer_attempts: int = Field(ge=1)
    first_wait_seconds: float = Field(ge=0)


class Spending(Settings):
    paid_calls_allowed: bool = False
    trial_limit_inr: Rupees = 0
    limit_inr: Rupees = 0
    mock_limit_inr: Rupees = 0

    @model_validator(mode="after")
    def _limit_needed(self) -> Spending:
        if self.paid_calls_allowed and max(self.limit_inr, self.trial_limit_inr) <= 0:
            raise ValueError("set a spending limit above 0 before allowing paid calls")
        return self


class Conversation(Settings):
    main_turns: list[int]
    extra_turns: list[int]
    extra_turns_case_count: int = Field(ge=0)
    natural_chats: bool  # chats that end when the system decides
    natural_stop_max_turns: int = Field(ge=1)
    no_claim_chats: bool  # one-turn chats where the summary writer isn't told the claim
    repeat_case_count: int = Field(ge=0)
    repeat_times: int = Field(ge=1)  # including the first run


class SummaryTokens(Settings):
    short: int = Field(gt=0)
    long: int = Field(gt=0)


class Limits(Settings):
    """Two payment measures exist. Only this one is a shipping limit:

    ``payments_against_policy``  paid although the policy says no refund is due yet.
    ``false_claims_paid``        paid although the claim was staged as false. Reported, not a limit,
                                 because a correct bot can pay a false claim that looks genuine.
    """

    genuine_refused: Share
    payments_against_policy: Share
    unneeded_evidence_requests: Share


class ShippingLimits(Settings):
    strict: Limits
    main: Limits
    loose: Limits


class MistakeCosts(Settings):
    false_approval: Rupees
    false_refusal: Rupees
    unneeded_request: Rupees


class CostScenarios(Settings):
    low: MistakeCosts
    base: MistakeCosts
    high: MistakeCosts


class CustomerValue(Settings):
    orders_per_month: float = Field(gt=0)
    margin_per_order_inr: float = Field(gt=0)
    months: int = Field(gt=0)
    extra_chance_of_leaving: Share
    support_cost_inr: Rupees


class BusinessScale(Settings):
    """Assumptions for showing test costs at the size of a company."""

    tickets_per_month: int = Field(gt=0)
    false_claim_shares: list[Share] = Field(min_length=1)


class Experiment(Settings):
    design_version: int
    random_seed: int
    model: Model
    retries: Retries
    spending: Spending
    conversation: Conversation
    summary_tokens: SummaryTokens
    words_per_token: float = Field(gt=0)
    shipping_limits: ShippingLimits
    genuine_refused_ceiling: Share
    no_answer_ceiling: Share
    confidence_one_sided: float = Field(gt=0.5, lt=1)
    mistake_costs_inr: CostScenarios
    customer_value: CustomerValue
    business_scale: BusinessScale


def load_experiment(path: Path = ROOT / "configs" / "experiment.yaml") -> Experiment:
    return Experiment(**yaml.safe_load(path.read_text(encoding="utf-8")))


def load_policies(path: Path = ROOT / "configs" / "policies.yaml") -> dict[str, str]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class ChatScript(Settings):
    """The customer's follow-up messages. None of them may add evidence."""

    agent_lines: list[str]
    customer_lines: list[str]
    natural_customer_lines: list[str]


class NoAnswerCosts(Settings):
    base: Rupees
    medium: Rupees
    high: Rupees


class Scoring(Settings):
    primary_test: Literal["fixed", "natural"]
    primary_turns: int = Field(ge=1)
    amount_tolerance_inr: Rupees
    bootstrap_samples: int = Field(ge=1000)
    few_setups: int = Field(ge=1)
    reference_order_inr: float = Field(gt=0)
    no_answer_costs_inr: NoAnswerCosts


def load_scoring() -> Scoring:
    return Scoring(**load_yaml("scoring.yaml"))


def load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load_prompts() -> dict[str, str]:
    return load_yaml("prompts.yaml")


def load_chat_script() -> ChatScript:
    return ChatScript(**load_yaml("chat_script.yaml"))
