import csv
from dataclasses import replace

import pytest
from helpers import ScriptedModel

from refund_lab import freeze, report, review, runner
from refund_lab.__main__ import main
from refund_lab.config import load_experiment, load_scoring
from refund_lab.files import DataError, read_rows, write_records, write_rows
from refund_lab.schemas import Reference
from refund_lab.scoring import Score, Truth, build_truth, judge, make_rates, mistake_cost, score_run

E, S = load_experiment(), load_scoring()


def made_up(system, decisions, first=None, reason="about_to_refuse", photos=2):
    """Chats with known answers. Every claim is genuine and owed ₹400. Each setup has 2 photos."""
    scores = []
    for n, decision in enumerate(decisions):
        t = Truth(f"CASE_{n:03d}", f"s{n // photos}", "family", "seal", 400, True, 400,
                  "full", 400)
        paid = 400 if decision == "full" else 0
        looked = first is not None and first[n] is not None
        chat = {"chat": f"{system}/{n}", "test": "fixed", "planned_turns": 6, "repeat": 1,
                "system": system, "case_id": t.case_id, "decision": decision, "refund_inr": paid,
                "model_cost": 2.0 if system == "A" else 1.0, "looked_again": looked,
                "look_reason": reason if looked else None, "look_cost": 0.5,
                "look_latency_ms": 100, "last_call": f"{system}{n:020d}"}
        scores.append(Score(
            t, chat, judge(t, decision, paid, 1),
            judge(t, first[n], 400 if first[n] == "full" else 0, 1) if looked else None,
            *mistake_cost(t, decision, paid, make_rates(E, S), 1)))
    return scores


def cells(section, system):
    return next(r for r in section.rows if r[0] == system)


def test_planted_mistakes_are_found_and_priced():
    good, bad = ["full"] * 40, ["reject"] * 4 + ["full"] * 36
    a = report.Analysis(made_up("A", good) + made_up("B-short", bad), E, S)
    result, r, _ = a.limit_check("B-short", "genuine_refused", 0.01)
    assert result == "Fail" and r.value == pytest.approx(0.10)
    assert a.ceiling_check("B-short")[0] == "Fail"
    row = cells(report.cost_change_section(a), "B-short")
    assert row[1] == "-₹1.00"
    assert row[2].startswith("+₹54.00")  # 10% x 550, minus the ₹1 saved
    assert row[5] == "₹10.00 per extra mistake"
    assert row[6] == "+0.2"  # 1 / 550
    assert cells(report.outcome_section(a), "B-short")[-1] == "Doesn't ship"


def test_a_perfect_pilot_is_still_inconclusive():
    perfect = made_up("A", ["full"] * 30) + made_up("B-short", ["full"] * 30)
    a = report.Analysis(perfect, E, S)
    result, r, exact = a.limit_check("B-short", "genuine_refused", 0.01)
    assert (result, r.upper) == ("Inconclusive", 0)  # the bootstrap alone would have said Pass
    assert exact > 0.18
    assert cells(report.outcome_section(a), "B-short")[-1] == "Inconclusive, test more"


def test_enough_perfect_setups_can_pass_the_refusal_limit():
    big = made_up("A", ["full"] * 300, photos=1) + made_up("B-short", ["full"] * 300, photos=1)
    a = report.Analysis(big, E, S)
    assert a.limit_check("B-short", "genuine_refused", 0.01)[0] == "Pass"
    assert a.ceiling_check("B-short")[0] == "Pass"


def test_second_looks_are_counted():
    final = ["full", "reject", "full", "reject", "full", "reject"]
    first = ["reject", "full", "full", "ask", None, None]
    a = report.Analysis(made_up("C2-short", final, first), E, S)
    row = cells(report.looks_section(a), "C2-short")
    assert row[1:7] == ["4/6, 66.7%", "1", "1", "1", "1", "1"]
    # One fixed and one spoiled: C2 stays unless it spoils more than it fixes.
    assert cells(report.c2_choice_section(a), "C2-short")[-1] == "C2"
    worse = report.Analysis(made_up("C2-short", ["reject", "full"], ["full", None]), E, S)
    assert cells(report.c2_choice_section(worse), "C2-short")[-1] == "C1"


def test_repeat_runs_never_count_as_extra_cases():
    scores = made_up("A", ["full"] * 4)
    again = made_up("A", ["reject"] * 4)
    for s in again:
        s.chat["repeat"] = 2
    a = report.Analysis(scores + again, E, S)
    assert sum(a.rate("A", "genuine_refused").values()) == 0
    assert report.stability_section(scores + again).rows == [["A", "fixed", "6", "0/4"]]


# ---- From a run to a report ----

@pytest.fixture
def practice(data, tmp_path):
    runs = tmp_path / "runs"
    args = ["--data", str(data)]
    assert main([*args, "mock-run", "--runs", str(runs)]) == 0
    return args, runs


def test_mock_report_is_marked_in_every_heading(practice):
    args, runs = practice
    assert main([*args, "report", "--runs", str(runs)]) == 0
    page = (runs / "reports" / "mock_practice_report.html").read_text(encoding="utf-8")
    assert page.count(report.MOCK_WARNING) == 2
    for level in ("h1", "h2", "h3"):
        headings = page.split(f"<{level}>")[1:]
        assert headings and all(h.startswith("MOCK") for h in headings)
    rows = read_rows(runs / "reports" / "mock_practice_scores.csv")
    assert {r["data_kind"] for r in rows} == {"mock"}


def test_live_report_refuses_stand_in_answers(lab, data, cases, tmp_path, capsys):
    from refund_lab.store import Store

    runs = tmp_path / "live"
    store = Store(runs / "live.db", "live")
    runner.run_all(lab.setup, lab.plan("A", "B-short", turns=6), ScriptedModel(), store, "r",
                   lab.prices, 1000)
    store.close()
    command = ["--data", str(data), "report", "--runs", str(runs), "--kind", "live", "--run", "r"]
    assert main(command) == 1
    assert "reference.csv" in capsys.readouterr().err
    write_records(data / "labels" / "reference.csv", Reference, [
        Reference(case_id=c.case_id, decision="reject", refund_inr=0,
                  settled_by="agreement") for c in cases])
    assert main(command) == 0
    page = (runs / "reports" / "live_r_report.html").read_text(encoding="utf-8")
    assert "MOCK" not in page and "ISN&#x27;T FINISHED" in page


def test_unusable_answers_and_their_cost_reach_the_scores(lab, cases, staging):
    lab.run(ScriptedModel(decide="nonsense"), lab.plan("A", turns=6))
    refs = [Reference(case_id=s.case_id, decision=s.planned_decision,
                      refund_inr=s.planned_refund_inr, settled_by="agreement") for s in staging]
    score, = score_run(lab.store, "r", build_truth(cases, staging, refs), make_rates(E, S), 1)
    assert score.label == "no_answer"
    assert score.chat["unusable_attempts"] == 2
    assert 0 < score.chat["unusable_cost"] < score.model_cost


# ---- The forms for people ----

def test_notes_form_shows_no_decision_and_no_system(practice):
    args, runs = practice
    assert main([*args, "make-review", "--runs", str(runs)]) == 0
    rows = read_rows(runs / "review" / "mock_practice_notes_form.csv")
    assert list(rows[0]) == ["notes_id", "photo_file", "claim", "policy", "notes",
                             "deciding_fact", "comment"]
    assert len(rows) == 4 * 3  # 4 photos, and 3 kinds of notes
    assert main([*args, "make-review", "--runs", str(runs)]) == 1  # never overwrites


def test_filled_forms_reach_the_report(practice, capsys):
    args, runs = practice
    main([*args, "make-review", "--runs", str(runs)])
    notes = runs / "review" / "mock_practice_notes_form.csv"
    decisions = runs / "review" / "mock_practice_decisions_form.csv"
    rows = read_rows(notes)
    write_rows(notes, list(rows[0]), [r | {"deciding_fact": "kept"} for r in rows[1:]] + rows[:1])
    assert main([*args, "report", "--runs", str(runs)]) == 1  # one row is still blank
    assert "1 rows aren't filled in" in capsys.readouterr().err
    write_rows(notes, list(rows[0]), [r | {"deciding_fact": "kept"} for r in rows])
    rows = read_rows(decisions)
    write_rows(decisions, list(rows[0]), [r | {
        "reason_ok": "no", "main_cause": "" if r["label"] == "right" else "evidence"}
        for r in rows])
    assert main([*args, "report", "--runs", str(runs)]) == 0
    page = (runs / "reports" / "mock_practice_report.html").read_text(encoding="utf-8")
    assert "The rule picks the short summary." in page
    assert "checked by a person yet" not in page


def test_summary_length_rule():
    def notes(short, long):
        def kept(n):
            return {str(i): review.Kept.KEPT if i < n else review.Kept.LEFT_OUT for i in range(50)}
        return {"short": kept(short), "long": kept(long)}

    assert review.choose_length(notes(40, 41)) == "short"
    assert review.choose_length(notes(39, 41)) == "long"


# ---- Freezing the rules ----

def test_changed_rules_are_reported(tmp_path):
    root = tmp_path / "copy"
    for name in freeze.RULES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text((freeze.ROOT / name).read_text(encoding="utf-8"),
                                 encoding="utf-8")
    log = tmp_path / "frozen.json"
    assert freeze.status("2030", log, root) == (
        False, "The scoring rules were not frozen before this run started.")
    freeze.freeze(log, root)
    assert freeze.status("2030", log, root)[0]
    assert not freeze.status("2020", log, root)[0]  # frozen only after the run

    settings = root / "configs" / "experiment.yaml"
    text = settings.read_text(encoding="utf-8")
    settings.write_text(text.replace("mock_limit_inr: 5000", "mock_limit_inr: 9"), "utf-8")
    assert freeze.status("2030", log, root)[0]  # the spending limit isn't a scoring rule
    settings.write_text(text.replace("genuine_refused_ceiling: 0.02",
                                     "genuine_refused_ceiling: 0.05"), "utf-8")
    ok, words = freeze.status("2030", log, root)
    assert not ok and "experiment.yaml" in words
    freeze.freeze(log, root)
    assert len(freeze.history(log)) == 2  # the first version stays on record


def test_truth_needs_both_records(cases, staging):
    with pytest.raises(DataError, match="No staged truth or human answer"):
        build_truth(cases, staging, [])


def test_scores_file_has_one_row_per_chat(practice):
    args, runs = practice
    main([*args, "report", "--runs", str(runs)])
    with (runs / "reports" / "mock_practice_scores.csv").open(encoding="utf-8-sig") as f:
        chats = len(list(csv.DictReader(f)))
    exported = read_rows(runs / "exports" / "mock_practice_chats.csv")
    assert chats == len(exported) > 0


def test_silent_chats_break_their_own_limit_and_cannot_hide_refusals():
    quiet = made_up("A", ["full"] * 30) + made_up("B-short", [None] * 3 + ["full"] * 27)
    a = report.Analysis(quiet, E, S)
    assert a.ceiling_check("B-short")[1].value == 0  # looks perfectly safe
    assert a.refused_or_silent("B-short") == pytest.approx(0.1)
    assert a.ceiling_check("B-short", "no_answer")[0] == "Fail"
    assert cells(report.outcome_section(a), "B-short")[-1] == "Doesn't ship"


def test_sensitivity_table_isolates_the_two_guesses():
    a = report.Analysis(made_up("A", ["full"] * 10) + made_up("B-short", [None] + ["full"] * 9),
                        E, S)
    row = cells(report.sensitivity_section(a), "B-short")
    # One silent chat in ten, minus the ₹1 model saving.
    assert row[1:4] == row[4:] == ["+₹2.00", "+₹4.00", "+₹9.00"]


def test_no_answers_are_also_counted_among_genuine_claims():
    """One silent chat in 100 is 1% of all chats, but 2% of the 50 genuine claims."""
    chats = made_up("A", [None] + ["full"] * 99)
    chats = chats[:50] + [replace(s, truth=replace(s.truth, genuine=False)) for s in chats[50:]]
    row = cells(report.no_answer_section(report.Analysis(chats, E, S)), "A")
    assert row[1] == "1.0%" and row[5].startswith("1/50, 2.0%") and row[6] == "2.0%"


def test_cost_at_company_scale_follows_the_share_of_false_claims():
    """B refuses one genuine claim in ten and gets every false claim right."""
    def half_false(system, decisions):
        scores = made_up(system, decisions + ["reject"] * 10)
        false = [replace(s, truth=replace(s.truth, genuine=False, owed=0, decision="reject",
                                          refund=0), label="right", calculated=0, assumed=0)
                 for s in scores[10:]]
        return scores[:10] + false

    a = report.Analysis(half_false("A", ["full"] * 10)
                        + half_false("B-short", ["reject"] + ["full"] * 9), E, S)
    # Genuine cases cost B 1 + 55, false ones cost it 1. A costs 2 everywhere.
    assert report.cost_at_share(a, "B-short", 0.10) == pytest.approx(0.9 * 56 + 0.1 * 1)
    row = cells(report.scale_section(a), "B-short")
    assert row[2] == "₹50.50" and row[5] == "+₹4,850,000.00"  # 48.5 x 100,000


def test_repeat_runs_stay_out_of_the_main_tables_and_forms():
    first, again = made_up("A", ["full"] * 4), made_up("A", ["reject"] * 4)
    for s in again:
        s.chat["repeat"] = 2
    assert report.pick(first + again, "fixed", 6) == first
