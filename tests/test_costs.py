from datetime import date

import pytest
from pydantic import ValidationError

from refund_lab.costs import PriceBook
from refund_lab.model import Message, Photo, Request, Usage

MODEL = "gemini-3.6-flash"
BOOK = PriceBook.load(inr_per_usd=85)
DEC, JAN = date(2026, 12, 31), date(2027, 1, 1)


def test_cost_worked_out_by_hand():
    usage = Usage(input_tokens=10_000, cached_tokens=4_000, output_tokens=300, thinking_tokens=700)
    # 6,000 new x $0.75 + 4,000 cached x $0.075 + 1,000 written x $3.75, per million, x ₹85
    by_hand = (6_000 * 0.75 + 4_000 * 0.075 + 1_000 * 3.75) / 1_000_000 * 85
    assert BOOK.cost_inr(usage, MODEL, DEC) == pytest.approx(by_hand) == pytest.approx(0.72675)


def test_price_doubles_on_1_january():
    usage = Usage(input_tokens=900, cached_tokens=100, output_tokens=50, thinking_tokens=5)
    assert BOOK.cost_inr(usage, MODEL, JAN) == pytest.approx(2 * BOOK.cost_inr(usage, MODEL, DEC))


def test_photo_tokens_are_not_charged_twice():
    with_photo = Usage(input_tokens=1_500, photo_tokens=1_120, output_tokens=0)
    without = Usage(input_tokens=1_500, output_tokens=0)
    assert BOOK.cost_inr(with_photo, MODEL, DEC) == BOOK.cost_inr(without, MODEL, DEC)


def test_a_photo_costs_what_the_design_says():
    one_look = Usage(input_tokens=1_120, photo_tokens=1_120, output_tokens=0)
    assert BOOK.cost_inr(one_look, MODEL, DEC) == pytest.approx(0.0714)


def test_unknown_model_or_date_has_no_price():
    usage = Usage(input_tokens=1, output_tokens=1)
    with pytest.raises(KeyError):
        BOOK.cost_inr(usage, "another-model", DEC)
    with pytest.raises(KeyError):
        BOOK.cost_inr(usage, MODEL, date(2025, 1, 1))


def test_cached_tokens_cannot_exceed_input():
    with pytest.raises(ValidationError):
        Usage(input_tokens=10, cached_tokens=11, output_tokens=0)


def test_reserve_covers_text_photo_and_the_longest_answer():
    request = Request(model=MODEL, system="s" * 100, wants_json=False, max_output_tokens=2_000,
                      photo_resolution="high", thinking_level="medium",
                      messages=[Message(role="user", text="t" * 300, photo=Photo(sha256="x"))])
    usual = Usage(input_tokens=400 // 4 + 1_120, output_tokens=2_000)
    assert BOOK.most_it_can_cost(request, 1_120, DEC) > BOOK.cost_inr(usual, MODEL, DEC)
