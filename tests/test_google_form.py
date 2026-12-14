"""Answers here are invented. They test the code and are not results."""

import csv
import io
import zipfile
from collections import Counter

import pytest

from refund_lab import google_form as gf
from refund_lab.__main__ import main
from refund_lab.config import load_policies
from refund_lab.dataset import build_plan, load_cases, save_plan
from refund_lab.files import DataError, read_rows

PLAN = """
split: pilot
setups:
  - setup_id: seal-x
    group: family
    policy_id: seal
    claim: The seal was torn.
    order_details: 1 meal
    order_value_inr: 400
    photos:
      - {shows: SECRET torn, genuine: true, decision: full, refund_inr: 400}
  - setup_id: item-x
    group: control
    policy_id: item
    claim: It was empty.
    order_details: 1 salad
    order_value_inr: 150
    photos:
      - {shows: SECRET full, genuine: false, decision: reject}
"""
FULL, REJECT, ASK = gf.DECISIONS


@pytest.fixture
def small(tmp_path):
    folder = tmp_path / "google"
    (folder / "private").mkdir(parents=True)
    plan = folder / "private" / "pilot_plan.yaml"
    plan.write_text(PLAN, encoding="utf-8")
    save_plan(*build_plan(plan, seed=7), folder)
    return folder


def download(folder, answers, zipped=True):
    """A file like the one Google Forms gives: ``answers`` is a list of (letter, decisions)."""
    ids = [c.case_id for c in load_cases(folder / "cases" / "cases.csv")]
    text = io.StringIO()
    out = csv.writer(text)
    out.writerow(["Timestamp", gf.LETTER_QUESTION] + [
        q for i in ids for q in (gf.decision_question(i), gf.sureness_question(i))])
    for letter, decisions in answers:
        out.writerow(["today", letter] + [x for d in decisions for x in (d, "High")])
    path = folder / ("answers.csv.zip" if zipped else "answers.csv")
    if zipped:
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("Photo refund study.csv", text.getvalue())
    else:
        path.write_text(text.getvalue(), encoding="utf-8")
    return path


def bring_in(folder, answers, **kw):
    return main(["--data", str(folder), "import-google-form", str(download(folder, answers, **kw))])


@pytest.mark.parametrize("zipped", [True, False])
def test_most_votes_wins_and_the_amount_follows(small, zipped, capsys):
    votes = [("A", [FULL, REJECT]), ("B", [FULL, REJECT]), ("C", [FULL, FULL]),
             ("D", [FULL, REJECT]), ("E", [FULL, ASK])]
    assert bring_in(small, votes, zipped=zipped) == 0
    cases = {c.case_id: c for c in load_cases(small / "cases" / "cases.csv")}
    first, second = read_rows(small / "labels" / "reference.csv")
    assert (first["decision"], first["settled_by"]) == ("full", "agreement")
    assert float(first["refund_inr"]) == cases[first["case_id"]].order_value_inr
    assert (second["decision"], second["settled_by"]) == ("reject", "majority")
    assert float(second["refund_inr"]) == 0
    assert "reject 3" in capsys.readouterr().out


def test_a_tie_stops_until_f_answers_and_f_counts_nowhere_else(small, capsys):
    tied = [("A", [FULL, REJECT]), ("B", [FULL, REJECT]), ("C", [FULL, FULL]),
            ("D", [REJECT, FULL]), ("E", [REJECT, ASK])]
    assert bring_in(small, tied) == 1
    assert "letter F" in capsys.readouterr().err
    assert not (small / "labels" / "reference.csv").exists()

    assert bring_in(small, [*tied, ("F", [REJECT, FULL])]) == 0
    first, second = read_rows(small / "labels" / "reference.csv")
    assert (first["decision"], first["settled_by"]) == ("full", "majority"), "F is ignored"
    assert (second["decision"], second["settled_by"]) == ("full", "tie_breaker")


@pytest.mark.parametrize(("answers", "message"), [
    ([("A", [FULL, ASK]), ("A", [FULL, ASK]), ("B", [FULL, ASK])], "answered twice"),
    ([("A", [FULL, ASK]), ("B", [FULL, ""]), ("C", [FULL, ASK])], "no usable answer"),
    ([("A", [FULL, ASK]), ("B", [FULL, ASK]), ("F", [FULL, ASK])], "At least 3"),
    ([("Z", [FULL, ASK])], "letter is missing or unknown"),
])
def test_bad_answers_are_explained(small, answers, message, capsys):
    assert bring_in(small, answers) == 1
    assert message in capsys.readouterr().err


def test_script_needs_clean_photos_and_holds_nothing_private(small, capsys):
    run = lambda: main(["--data", str(small), "make-google-form"])  # noqa: E731
    assert run() == 1
    assert "photos_ready" in capsys.readouterr().err
    (small / "photos_ready").mkdir()
    for case in load_cases(small / "cases" / "cases.csv"):
        (small / "photos_ready" / case.photo_file).write_bytes(b"x")
    assert run() == 0
    text = (small / "labels" / "google_form_script.txt").read_text(encoding="utf-8")
    assert "__STUDY__" not in text and "CASE_001.jpg" in text
    for secret in ("SECRET", "genuine", "seal-x", "item-x", "planned_"):
        assert secret not in text


def test_part_refunds_need_the_other_form(cases):
    with pytest.raises(DataError, match="part refund"):
        gf.build_script(cases, [c.case_id for c in cases], load_policies())


def test_fleiss_kappa_matches_the_published_example():
    # Fleiss (1971) style example: 10 items, 14 raters, 5 answers. Kappa is 0.210.
    table = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
             [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    seen, kappa = gf.agreement([Counter(dict(enumerate(row))) for row in table])
    assert seen == pytest.approx(0.378, abs=0.001)
    assert kappa == pytest.approx(0.210, abs=0.001)
    assert gf.agreement([Counter(full=5), Counter(full=5)]) == (1, None)
