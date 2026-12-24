import pytest

from refund_lab.config import load_experiment, load_scoring
from refund_lab.scoring import RATES, Score, Truth, all_rates, judge, make_rates, mistake_cost

E, S = load_experiment(), load_scoring()
BASE = make_rates(E, S)


def truth(decision="full", refund=400, genuine=True, owed=400, order=400):
    return Truth("CASE_001", "s", "family", "seal", order, genuine, owed, decision, refund)


def cost(t, decision, refund=0, rates=BASE):
    return sum(mistake_cost(t, decision, refund, rates, 1))


REJECT = truth("reject", 0, genuine=False, owed=0)
ASK = truth("ask", 0)
PART = truth("part", 100, owed=100)


@pytest.mark.parametrize(("t", "decision", "refund", "label"), [
    (truth(), "full", 400, "right"), (truth(), "reject", 0, "refused_but_due"),
    (truth(), "ask", 0, "unneeded_request"), (truth(), "part", 100, "wrong_amount"),
    (PART, "part", 100, "right"), (PART, "part", 100.5, "right"),
    (truth("full", 100, owed=100, order=100), "part", 99, "wrong_amount"),  # found by review
    (truth("part", 99, owed=99, order=100), "full", 100, "wrong_amount"),
    (PART, "part", 102, "wrong_amount"), (PART, "full", 400, "wrong_amount"),
    (REJECT, "reject", 0, "right"), (REJECT, "full", 400, "paid_against_policy"),
    (REJECT, "ask", 0, "unneeded_request"),
    (ASK, "ask", 0, "right"), (ASK, "part", 50, "paid_against_policy"),
    (ASK, "reject", 0, "refused_without_evidence"),
    (truth(), None, None, "no_answer"), (truth(), "not_yet", 0, "no_answer"),
])
def test_every_decision_gets_one_label(t, decision, refund, label):
    assert judge(t, decision, refund, 1) == label


def test_agreed_costs_come_back_for_a_400_rupee_order():
    for name in ("low", "base", "high"):
        rates = make_rates(E, S, name, name, name)
        agreed = getattr(E.mistake_costs_inr, name)
        assert cost(REJECT, "full", 400, rates) == pytest.approx(agreed.false_approval)
        assert cost(truth(), "reject", 0, rates) == pytest.approx(agreed.false_refusal)
        assert cost(truth(), "ask", 0, rates) == pytest.approx(agreed.unneeded_request)


def test_wrong_amounts_match_the_design_examples():
    assert cost(truth(), "part", 100) == pytest.approx(425)  # 675 + 50 - 300
    assert cost(PART, "full", 400) == pytest.approx(300)


def test_calculated_and_assumed_money_are_kept_apart():
    assert mistake_cost(truth(), "reject", 0, BASE, 1) == (-400, 950)
    assert mistake_cost(REJECT, "full", 400, BASE, 1) == (400, 50)


def test_right_decisions_cost_nothing_and_no_answer_is_not_free():
    assert cost(truth(), "full", 400) == cost(REJECT, "reject") == cost(ASK, "ask") == 0
    assert cost(truth(), None) == 30


def test_paying_a_genuine_customer_early_breaks_policy_but_loses_no_money():
    assert judge(ASK, "full", 400, 1) == "paid_against_policy"
    assert cost(ASK, "full", 400) == 0


def test_every_assumption_moves_separately():
    rates = all_rates(E, S)
    assert len(rates) == len(set(rates)) == 162


def score(t, decision, refund=0, model=1.0):
    chat = {"decision": decision, "refund_inr": refund, "model_cost": model}
    return Score(t, chat, judge(t, decision, refund, 1), None,
                 *mistake_cost(t, decision, refund, BASE, 1))


def test_false_claims_paid_and_payments_against_policy_are_different():
    ate_one = truth("part", 20, genuine=False, owed=0, order=120)  # the photo can't show the lie
    s = score(ate_one, "part", 20)
    assert s.right
    assert RATES["false_claims_paid"][0](ate_one) and RATES["false_claims_paid"][1](s)
    assert not RATES["payments_against_policy"][0](ate_one)
    assert s.system_caused == 1  # the bot did its job
    assert s.overall == 1 + 20 + 50  # the policy still lost money


def test_a_mistake_is_the_systems_cost():
    s = score(truth(), "reject")
    assert s.system_caused == s.overall == 551


def test_a_small_unpaid_amount_under_both_loss_guesses():
    momo = truth("part", 20, owed=20, order=120)
    assert cost(momo, "reject") == pytest.approx(180)  # 900 x 20/120 + 50 - 20
    flat = make_rates(E, S, proportional=False)
    assert cost(momo, "reject", rates=flat) == pytest.approx(930)  # 900 + 50 - 20
    assert cost(truth(), "reject", rates=flat) == cost(truth(), "reject") == 550


def test_no_answer_cost_moves_without_the_request_cost():
    for level, rupees in (("base", 30), ("medium", 50), ("high", 100)):
        rates = make_rates(E, S, no_answer=level)
        assert (cost(truth(), None, rates=rates), cost(truth(), "ask", rates=rates)) == (rupees, 30)
