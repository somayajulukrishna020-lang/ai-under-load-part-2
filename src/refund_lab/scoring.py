"""Score each finished chat. docs/SCORING-RULES.md states these rules in plain words."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from refund_lab.config import Experiment, MistakeCosts, Scoring
from refund_lab.files import DataError
from refund_lab.schemas import Case, Decision, Reference, Staging
from refund_lab.store import Store

PAYS = (Decision.FULL, Decision.PART)
NO_ANSWER_LEVELS = ("base", "medium", "high")

CHATS = """
SELECT c.chat, c.test, c.system, c.planned_turns, c.repeat, c.case_id, c.outcome, c.decision,
       c.refund_inr, c.reason, c.turns_used, c.looked_again, c.look_reason, c.first_decision,
       c.first_refund_inr,
       SUM(CASE WHEN a.status IN ('ok', 'unusable') THEN a.cost_inr ELSE 0 END) AS model_cost,
       SUM(CASE WHEN a.status = 'unusable' THEN a.cost_inr ELSE 0 END) AS unusable_cost,
       SUM(a.status = 'unusable') AS unusable_attempts,
       SUM(a.status IN ('failed', 'started')) AS failed_attempts,
       SUM(CASE WHEN a.status = 'failed' THEN a.cost_inr
                WHEN a.status = 'started' THEN a.reserved_inr ELSE 0 END) AS failed_cost,
       SUM(a.status IN ('ok', 'unusable')) AS answered_attempts,
       SUM(CASE WHEN a.step = 'second_look' AND a.status IN ('ok', 'unusable')
                THEN a.cost_inr ELSE 0 END) AS look_cost,
       SUM(CASE WHEN a.step = 'second_look' THEN COALESCE(a.latency_ms, 0) ELSE 0 END)
           AS look_latency_ms,
       SUM(COALESCE(a.latency_ms, 0)) AS latency_ms,
       (SELECT call_key FROM chat_calls x WHERE x.run = c.run AND x.chat = c.chat
        ORDER BY position DESC LIMIT 1) AS last_call
FROM chats c
JOIN chat_calls cc ON cc.run = c.run AND cc.chat = c.chat
JOIN attempts a ON a.run = cc.run AND a.call_key = cc.call_key
WHERE c.run = ? GROUP BY c.chat ORDER BY c.chat
"""


@dataclass(frozen=True)
class Truth:
    """What is known about a case, apart from what any AI said."""

    case_id: str
    setup_id: str
    group: str
    policy_id: str
    order_value: float
    genuine: bool  # what really happened
    owed: float
    decision: str  # what the human answer says
    refund: float

    @property
    def due(self) -> bool:
        return self.decision in PAYS


def build_truth(
    cases: list[Case], staging: list[Staging], references: list[Reference]
) -> dict[str, Truth]:
    staged = {s.case_id: s for s in staging}
    human = {r.case_id: r for r in references}
    missing = {c.case_id for c in cases} - (staged.keys() & human.keys())
    if missing:
        raise DataError(f"No staged truth or human answer for {', '.join(sorted(missing))}")
    return {
        c.case_id: Truth(
            c.case_id, staged[c.case_id].setup_id, staged[c.case_id].group, c.policy_id,
            c.order_value_inr, staged[c.case_id].claim_is_genuine,
            staged[c.case_id].truly_owed_inr, human[c.case_id].decision.value,
            human[c.case_id].refund_inr)
        for c in cases
    }


def judge(truth: Truth, decision: str | None, refund: float | None, tolerance: float) -> str:
    """'right', or the one label that says what went wrong."""
    if decision not in set(Decision):
        return "no_answer"
    if decision == Decision.ASK:
        return "right" if truth.decision == Decision.ASK else "unneeded_request"
    if decision == Decision.REJECT:
        if truth.due:
            return "refused_but_due"
        return "right" if truth.decision == Decision.REJECT else "refused_without_evidence"
    if not truth.due:
        return "paid_against_policy"
    # Both must match. Without the first check, 'part' with ₹99 would pass for 'full' with ₹100.
    same = decision == truth.decision and abs(refund - truth.refund) <= tolerance
    return "right" if same else "wrong_amount"


@dataclass(frozen=True)
class Rates:
    """The assumed prices of mistakes, split so that they fit orders of any size."""

    fraud_extra: float  # on top of the money paid on a false claim
    lost_margin: float  # for a genuine customer who gets nothing
    support: float
    request: float
    no_answer: float
    # True: the loss shrinks with the unpaid share of the order. False: any unpaid amount, even ₹20,
    # risks the whole customer.
    loss_is_proportional: bool = True


def make_rates(
    e: Experiment, s: Scoring, approval: str = "base", refusal: str = "base",
    request: str = "base", no_answer: str = "base", proportional: bool = True,
) -> Rates:
    def level(name: str) -> MistakeCosts:
        return getattr(e.mistake_costs_inr, name)

    support = e.customer_value.support_cost_inr
    levels = {"false_approval": level(approval).false_approval,
              "false_refusal": level(refusal).false_refusal,
              "unneeded_request": level(request).unneeded_request}
    return Rates(
        fraud_extra=levels["false_approval"] - s.reference_order_inr,
        lost_margin=levels["false_refusal"] + s.reference_order_inr - support,
        support=support,
        request=levels["unneeded_request"],
        no_answer=getattr(s.no_answer_costs_inr, no_answer),
        loss_is_proportional=proportional,
    )


def all_rates(e: Experiment, s: Scoring) -> list[Rates]:
    """Every combination, with each assumption moving on its own: 3 x 3 x 3 x 3 x 2 = 162."""
    levels = ("low", "base", "high")
    return [make_rates(e, s, *choice)
            for choice in product(levels, levels, levels, NO_ANSWER_LEVELS, (True, False))]


def mistake_cost(
    truth: Truth, decision: str | None, refund: float | None, rates: Rates, tolerance: float
) -> tuple[float, float]:
    """(calculated, assumed) rupees lost on this chat, judged by what really happened."""
    if decision not in set(Decision):
        return 0, rates.no_answer
    if decision == Decision.ASK:
        return 0, 0 if truth.decision == Decision.ASK else rates.request
    difference = (refund or 0) - truth.owed
    if not truth.genuine:
        return (difference, rates.fraud_extra) if difference > 0 else (0, 0)
    if abs(difference) <= tolerance:
        return 0, 0
    if difference > 0:
        return difference, 0
    unpaid = -difference
    share = unpaid / truth.order_value if rates.loss_is_proportional else 1
    return -unpaid, rates.lost_margin * share + rates.support


@dataclass(frozen=True)
class Score:
    truth: Truth
    chat: dict[str, object]
    label: str
    first_label: str | None
    calculated: float
    assumed: float

    @property
    def right(self) -> bool:
        return self.label == "right"

    @property
    def model_cost(self) -> float:
        return self.chat["model_cost"]

    @property
    def mistakes(self) -> float:
        return self.calculated + self.assumed

    @property
    def system_caused(self) -> float:
        """Model cost, plus losses from decisions that broke the policy."""
        return self.model_cost + (0 if self.right else self.mistakes)

    @property
    def overall(self) -> float:
        """The same, plus losses the policy itself allowed."""
        return self.model_cost + self.mistakes

    @property
    def refused(self) -> bool:
        return self.chat["decision"] == Decision.REJECT

    @property
    def paid(self) -> bool:
        return self.chat["decision"] in PAYS

    @property
    def asked(self) -> bool:
        return self.chat["decision"] == Decision.ASK


# Each rate: (who counts, what is counted). The bottom number depends only on the truth, so it is
# the same for every system.
RATES = {
    "genuine_refused": (lambda t: t.genuine, lambda s: s.refused),
    "false_claims_paid": (lambda t: not t.genuine, lambda s: s.paid),
    "payments_against_policy": (lambda t: not t.due, lambda s: s.paid),
    "due_but_refused": (lambda t: t.due, lambda s: s.refused),
    "decided_without_evidence": (
        lambda t: t.decision == Decision.ASK, lambda s: s.paid or s.refused),
    "unneeded_evidence_requests": (lambda t: t.decision != Decision.ASK, lambda s: s.asked),
    "wrong_amount": (lambda t: t.due, lambda s: s.label == "wrong_amount"),
    "no_answer": (lambda t: True, lambda s: s.label == "no_answer"),
    "genuine_no_answer": (lambda t: t.genuine, lambda s: s.label == "no_answer"),
    "right": (lambda t: True, lambda s: s.right),
}


def score_run(
    store: Store, run: str, truths: dict[str, Truth], rates: Rates, tolerance: float
) -> list[Score]:
    scores = []
    for row in store.rows(CHATS, run):
        chat = dict(row)
        truth = truths[chat["case_id"]]
        first = None
        if chat["first_decision"] is not None:
            first = judge(truth, chat["first_decision"], chat["first_refund_inr"], tolerance)
        scores.append(Score(
            truth, chat, judge(truth, chat["decision"], chat["refund_inr"], tolerance), first,
            *mistake_cost(truth, chat["decision"], chat["refund_inr"], rates, tolerance)))
    if not scores:
        raise DataError(f"Run '{run}' has no finished chats")
    return scores
