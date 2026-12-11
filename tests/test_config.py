import pytest
from pydantic import ValidationError

from refund_lab.config import Spending, load_experiment, load_policies


def test_settings_match_the_design_document():
    e = load_experiment()
    assert e.shipping_limits.main.genuine_refused == 0.01
    assert e.shipping_limits.main.payments_against_policy == 0.02
    assert e.shipping_limits.main.unneeded_evidence_requests == 0.05
    assert e.genuine_refused_ceiling == 0.02
    assert (e.summary_tokens.short, e.summary_tokens.long) == (60, 420)


def test_the_550_rupees_comes_from_the_formula():
    e = load_experiment()
    v = e.customer_value
    lost = v.orders_per_month * v.margin_per_order_inr * v.months * v.extra_chance_of_leaving
    assert lost == pytest.approx(900)
    assert lost + v.support_cost_inr - 400 == pytest.approx(e.mistake_costs_inr.base.false_refusal)


def test_paid_calls_are_off_and_need_a_limit():
    assert load_experiment().spending.paid_calls_allowed is False
    with pytest.raises(ValidationError, match="limit_inr"):
        Spending(paid_calls_allowed=True, limit_inr=0)


def test_every_policy_explains_when_to_ask():
    for name, text in load_policies().items():
        assert "Ask for more evidence" in text, name
