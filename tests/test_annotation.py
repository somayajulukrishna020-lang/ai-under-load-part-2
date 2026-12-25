import pytest
from pydantic import ValidationError

from refund_lab import annotation as ann
from refund_lab.__main__ import main
from refund_lab.config import load_policies
from refund_lab.files import DataError, read_rows, write_rows
from refund_lab.schemas import Label

EVIDENCE = {"full": "supports", "part": "supports", "reject": "contradicts", "ask": "not_enough"}


def label(case_id="CASE_001", decision="reject", refund=0, evidence=None):
    return Label(
        case_id=case_id, decision=decision, refund_inr=refund,
        evidence=evidence or EVIDENCE[decision], reason="made up for a test", sureness="high",
    )


def fill(data, who, staging, change=None):
    """Pretend to be a labeller. These answers are invented and only test the code."""
    path = data / "labels" / f"labeller_{who}.csv"
    truth = {s.case_id: s for s in staging}
    rows = read_rows(path)
    for row in rows:
        s = truth[row["case_id"]]
        decision, refund = s.planned_decision.value, s.planned_refund_inr
        if row["case_id"] == change:
            decision, refund = "ask", 0
        row |= {"decision": decision.upper(), "refund_inr": refund, "sureness": "High",
                "evidence": EVIDENCE[decision].replace("_", " "), "reason": "test"}
    write_rows(path, list(rows[0]), rows)


def test_kappa_matches_a_worked_example():
    # 50 cases: both yes 20, both no 15, A yes and B no 5, A no and B yes 10.
    a = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    b = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert ann.percent_agreement(a, b) == pytest.approx(0.70)
    assert ann.cohens_kappa(a, b) == pytest.approx(0.40)


def test_kappa_edges():
    assert ann.cohens_kappa(["y", "n"], ["y", "n"]) == 1
    assert ann.cohens_kappa(["y", "n"], ["n", "y"]) == -1
    assert ann.cohens_kappa(["y", "y"], ["y", "y"]) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"decision": "full", "refund": 0},
        {"decision": "reject", "refund": 50},
        {"decision": "ask", "evidence": "supports"},
        {"decision": "reject", "evidence": "not_enough"},
    ],
)
def test_answers_that_contradict_themselves_are_refused(bad):
    with pytest.raises(ValidationError):
        label(**bad)


def test_same_setup_is_never_shown_twice_in_a_row():
    setup_of = {f"C{i}": f"s{i // 6}" for i in range(30)}
    for seed in range(50):
        order = ann.spread_out(list(setup_of), setup_of, seed)
        assert sorted(order) == sorted(setup_of)
        neighbours = zip(order, order[1:], strict=False)
        assert all(setup_of[x] != setup_of[y] for x, y in neighbours)


def test_different_refund_amounts_count_as_disagreement():
    a = {"CASE_001": label(decision="part", refund=20)}
    b = {"CASE_001": label(decision="part", refund=40)}
    assert ann.disagreements(a, b) == ["CASE_001"]


def test_tie_breaker_must_cover_every_disagreement():
    with pytest.raises(DataError, match="exactly the cases"):
        ann.settle({"CASE_001": label()}, {"CASE_001": label(decision="ask")}, {})


def test_forms_show_no_private_information(data, cases):
    path = data / "labels" / "form.csv"
    ann.write_form(path, cases, [c.case_id for c in cases], load_policies())
    text = path.read_text(encoding="utf-8-sig")
    for secret in ("SECRET", "genuine", "setup", "seal-x", "planned"):
        assert secret not in text
    with pytest.raises(DataError, match="already exists"):
        ann.write_form(path, cases, [], load_policies())


def test_whole_labelling_process(data, staging, capsys):
    run = lambda *args: main(["--data", str(data), *args])  # noqa: E731
    assert run("make-form", "A") == 0
    assert run("make-form", "B") == 0
    split = next(s.case_id for s in staging if s.planned_decision == "reject")
    fill(data, "A", staging)
    fill(data, "B", staging, change=split)

    assert run("compare") == 0
    assert "for_tie_breaker: 1" in capsys.readouterr().out
    assert run("finish-labels") == 1, "must stop until the tie-breaker has answered"

    assert run("make-form", "C") == 0
    form = read_rows(data / "labels" / "labeller_C.csv")
    assert [r["case_id"] for r in form] == [split]
    assert form[0]["decision"] == "", "the tie-breaker must not see earlier answers"

    fill(data, "C", staging)
    assert run("finish-labels") == 0
    final = {r["case_id"]: r for r in read_rows(data / "labels" / "reference.csv")}
    assert len(final) == 4
    assert final[split]["settled_by"] == "tie_breaker"
    assert final[split]["decision"] == "reject"


def test_unfinished_form_is_explained(data, capsys):
    main(["--data", str(data), "make-form", "A"])
    main(["--data", str(data), "make-form", "B"])
    assert main(["--data", str(data), "compare"]) == 1
    assert "labeller_A.csv, row 2" in capsys.readouterr().err
