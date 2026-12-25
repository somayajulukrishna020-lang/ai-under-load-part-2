import json

import pytest
from helpers import FACTS, answer

from refund_lab.answers import UnusableAnswer, read_answer, read_facts, read_text


@pytest.mark.parametrize("text", [
    answer("full", 400), answer("part", 100), answer("reject"), answer("ask"),
])
def test_good_answers_are_accepted(text):
    assert read_answer(text, 400, may_wait=False).decision in text


@pytest.mark.parametrize("text", [
    "", "sorry, I can't", answer("full", 300), answer("full", 0), answer("part", 400),
    answer("reject", 50), answer("ask", 1), answer("approve", 400), answer(status="sure"),
    answer(conflict="maybe"), answer("not_yet"), json.dumps({"decision": "reject"}),
])
def test_bad_answers_are_refused(text):
    with pytest.raises(UnusableAnswer):
        read_answer(text, 400, may_wait=False)


def test_not_yet_is_only_for_natural_chats():
    assert read_answer(answer("not_yet"), 400, may_wait=True).decision == "not_yet"


def test_text_and_fact_record():
    assert read_text(" ok ") == "ok"
    assert '"visible_count": 5' in read_facts(json.dumps(FACTS))
    with pytest.raises(UnusableAnswer):
        read_text("  ")
    with pytest.raises(UnusableAnswer):
        read_facts(json.dumps(FACTS | {"extra": 1}))
