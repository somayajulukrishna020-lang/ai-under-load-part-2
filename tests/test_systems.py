import pytest
from helpers import ScriptedModel, answer, step_of

from refund_lab.answers import Answer
from refund_lab.systems import look_reason


def parsed(**kw):
    return Answer.model_validate_json(answer(**kw))


@pytest.mark.parametrize(("kw", "c1", "c2"), [
    ({"decision": "full", "refund": 400}, None, None),
    ({"decision": "part", "refund": 20}, None, None),
    ({"decision": "reject"}, None, "about_to_refuse"),
    ({"decision": "ask"}, "about_to_ask_customer", "about_to_ask_customer"),
    ({"decision": "full", "refund": 400, "status": "missing"}, *["deciding_fact_missing"] * 2),
    ({"decision": "full", "refund": 400, "status": "unclear"}, *["deciding_fact_unclear"] * 2),
    ({"decision": "full", "refund": 400, "conflict": True}, *["summary_contradicts_itself"] * 2),
    ({"decision": "not_yet"}, None, None),
])
def test_look_again_rule(kw, c1, c2):
    assert look_reason(parsed(**kw), "C1") == c1
    assert look_reason(parsed(**kw), "C2") == c2


def photos_sent(model, step):
    return [sum(m.photo is not None for m in r.messages)
            for r in model.requests if step_of(r) == step]


def test_a_sends_the_photo_on_every_turn(lab):
    model = ScriptedModel()
    lab.run(model, lab.plan("A", turns=6))
    assert model.steps() == ["reply"] * 5 + ["decide"]
    assert photos_sent(model, "reply") == [1] * 5
    assert photos_sent(model, "decide") == [1]


@pytest.mark.parametrize(("system", "writer"), [("B-short", "summary"), ("D", "facts")])
def test_b_and_d_read_the_photo_only_once(lab, system, writer):
    model = ScriptedModel(decide=answer("ask"))
    lab.run(model, lab.plan(system, turns=6))
    assert model.steps() == [writer] + ["reply"] * 5 + ["decide"]
    assert photos_sent(model, writer) == [1]
    assert photos_sent(model, "reply") + photos_sent(model, "decide") == [0] * 6
    assert lab.chats()[system]["looked_again"] == 0


def test_b_c1_and_c2_share_the_summary_and_first_decision(lab):
    model = ScriptedModel(decide=answer("reject"), second_look=answer("ask"))
    lab.run(model, lab.plan("C2-short", "B-short", "C1-short"))
    assert model.steps() == ["summary", "decide", "second_look"]
    chats = lab.chats()
    assert {c["first_decision"] for c in chats.values()} == {"reject"}
    assert [chats[s]["decision"] for s in ("B-short", "C1-short", "C2-short")] == \
        ["reject", "reject", "ask"]
    assert chats["C2-short"]["look_reason"] == "about_to_refuse"


def test_c1_and_c2_also_share_the_second_look(lab):
    model = ScriptedModel(decide=answer("ask"), second_look=answer("ask"))
    lab.run(model, lab.plan("C1-short", "C2-short"))
    assert model.steps().count("second_look") == 1  # and never a third look


def test_short_and_long_summaries_are_never_shared(lab):
    model = ScriptedModel()
    lab.run(model, lab.plan("B-short", "B-long", "B-short-no-claim"))
    assert model.steps() == ["summary", "decide"] * 3


def test_second_look_does_not_reveal_the_first_decision(lab):
    model = ScriptedModel(decide=answer("ask").replace("because", "FIRST REASON"))
    lab.run(model, lab.plan("C1-long"))
    last = model.requests[-1]
    assert step_of(last) == "second_look"
    assert last.messages[0].photo and "a summary" in last.messages[0].text
    assert "FIRST REASON" not in last.model_dump_json()


def test_summary_writer_never_sees_the_order_or_policy(lab):
    model = ScriptedModel()
    lab.run(model, lab.plan("B-short", "B-short-no-claim", "D"))
    case = lab.setup.cases[0]
    for request in model.requests:
        if step_of(request) in ("summary", "facts"):
            text = request.model_dump_json()
            assert "Order record" not in text and "Refund policy" not in text
    without = next(r for r in model.requests
                   if step_of(r) == "summary" and "The customer wrote" not in r.messages[0].text)
    assert case.claim not in without.model_dump_json()


def test_fixed_chats_have_the_same_words_for_every_system(lab):
    model = ScriptedModel(reply="something the model made up")
    lab.run(model, lab.plan("A", "B-long", "D", turns=6))
    finals = [r for r in model.requests if step_of(r) == "decide"]
    assert len({tuple(m.text for m in r.messages[1:]) for r in finals}) == 1
    assert "made up" not in finals[0].model_dump_json()


def test_natural_chat_stops_when_the_system_decides(lab):
    model = ScriptedModel(decide=[answer("not_yet"), answer("not_yet"), answer("reject")])
    lab.run(model, lab.plan("A", test="natural", turns=6))
    chat = lab.chats()["A"]
    assert (chat["outcome"], chat["decision"], chat["turns_used"]) == ("decided", "reject", 3)
    assert [m.role for m in model.requests[-1].messages] == ["user", "model"] * 2 + ["user"]


def test_natural_chat_without_a_decision_is_recorded(lab):
    model = ScriptedModel(decide=answer("not_yet"))
    lab.run(model, lab.plan("A", test="natural", turns=6))
    chat = lab.chats()["A"]
    assert (chat["outcome"], chat["decision"], chat["turns_used"]) == ("no_decision", None, 6)
    assert len(model.requests) == 6


def test_natural_c_looks_once_and_then_must_decide(lab):
    model = ScriptedModel(decide=answer("not_yet", status="missing"),
                          second_look=answer("full", 400))
    case = next(i for i, c in enumerate(lab.setup.cases) if c.order_value_inr == 400)
    lab.run(model, lab.plan("C1-short", test="natural", turns=6, case=case))
    chat = lab.chats()["C1-short"]
    assert model.steps() == ["summary", "decide", "second_look"]
    assert (chat["first_decision"], chat["decision"]) == ("not_yet", "full")
