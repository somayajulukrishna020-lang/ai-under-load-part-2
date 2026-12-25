"""The commands you type. Run ``python -m refund_lab --help`` to list them."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from refund_lab import annotation as ann
from refund_lab import dataset as ds
from refund_lab import freeze, live, report, review, runner, scoring
from refund_lab import google_form as gf
from refund_lab.config import ROOT, load_experiment, load_policies, load_scoring
from refund_lab.costs import PriceBook
from refund_lab.files import DataError, parse, read_rows, write_records
from refund_lab.mock_model import MockModel
from refund_lab.model import load_photos, pretend_photos
from refund_lab.open_photos import build
from refund_lab.photos import prepare
from refund_lab.schemas import Reference
from refund_lab.stats import coverage, setups_needed
from refund_lab.store import Store

# Each labeller gets a different order.
SEED_OFFSET = {"A": 1, "B": 2, "C": 3}


def make_plan(data: Path) -> None:
    if (data / "cases" / "cases.csv").exists():
        raise DataError("cases.csv already exists. Making it again could change the case numbers.")
    cases, staging = ds.build_plan(
        data / "private" / "pilot_plan.yaml", load_experiment().random_seed
    )
    ds.require_clean(ds.check_dataset(cases, staging, load_policies()))
    ds.save_plan(cases, staging, data)
    print(f"Made {len(cases)} cases. Your photo list is data/private/shot_list.csv")


def make_open_data(data: Path, source: Path) -> None:
    done = build(source, data, load_experiment().random_seed)
    cases, staging = load_all(data)
    ds.require_clean(ds.check_dataset(cases, staging, load_policies(), data / "photos"))
    prepare(cases, data / "photos", data / "photos_ready")
    print(f"Made {done} cases from ExpDate, with photos, dates and answers.")


def load_all(data: Path):
    cases = ds.load_cases(data / "cases" / "cases.csv")
    staging = ds.load_staging(data / "private" / "staging.csv")
    return cases, staging


def check_data(data: Path, photos: bool) -> None:
    cases, staging = load_all(data)
    for name, value in ds.summarise(staging).items():
        print(f"{name}: {value}")
    ds.require_clean(
        ds.check_dataset(cases, staging, load_policies(), data / "photos" if photos else None)
    )
    print("No problems found.")


def form_path(data: Path, who: str) -> Path:
    return data / "labels" / f"labeller_{who}.csv"


def make_form(data: Path, who: str) -> None:
    cases, staging = load_all(data)
    wanted = [c.case_id for c in cases]
    if who == "C":
        wanted = ann.disagreements(*read_two(data, cases))
        if not wanted:
            print("A and B agree on every case. No tie-breaker is needed.")
            return
    setup_of = {s.case_id: s.setup_id for s in staging}
    seed = load_experiment().random_seed + SEED_OFFSET[who]
    try:
        order = ann.spread_out(wanted, setup_of, seed)
    except DataError:
        if who != "C":
            raise
        order = wanted  # A short tie-break list may hold photos from only one setup.
    ann.write_form(form_path(data, who), cases, order, load_policies())
    print(f"Wrote {form_path(data, who)} with {len(order)} cases")


def read_two(data: Path, cases):
    everyone = {c.case_id for c in cases}
    return tuple(ann.read_form(form_path(data, w), cases, everyone) for w in "AB")


def compare(data: Path) -> None:
    cases, _ = load_all(data)
    for name, value in ann.agreement_report(*read_two(data, cases)).items():
        if value is None:
            print(f"{name}: can't be calculated (only one kind of answer)")
        elif isinstance(value, float):
            print(f"{name}: {value:.2f}")
        else:
            print(f"{name}: {value}")


def require_no_published_answers(data: Path) -> None:
    path = data / "labels" / "reference.csv"
    if path.exists() and any(r.get("settled_by") == "published_date" for r in read_rows(path)):
        raise DataError("The right answers already come from the published dates. They can't be "
                        "replaced with votes.")


def finish_labels(data: Path) -> None:
    cases, _ = load_all(data)
    require_no_published_answers(data)
    a, b = read_two(data, cases)
    split = set(ann.disagreements(a, b))
    tie = ann.read_form(form_path(data, "C"), cases, split) if split else {}
    final = ann.settle(a, b, tie)
    write_records(data / "labels" / "reference.csv", Reference, final)
    print(f"Saved {len(final)} final answers. {len(split)} were settled by the tie-breaker.")


def make_google_form(data: Path) -> None:
    cases, staging = load_all(data)
    ready = data / "photos_ready"
    if missing := [c.photo_file for c in cases if not (ready / c.photo_file).exists()]:
        raise DataError(f"{len(missing)} photos aren't in data/photos_ready: {', '.join(missing)}. "
                        "Take them and run prepare-photos first.")
    order = ann.spread_out([c.case_id for c in cases], {s.case_id: s.setup_id for s in staging},
                           load_experiment().random_seed + SEED_OFFSET["A"])
    path = data / "labels" / "google_form_script.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gf.build_script(cases, order, load_policies()), encoding="utf-8")
    print(f"Saved {path}")
    print(f"1. In Google Drive, make a folder called {gf.FOLDER} and upload the photos from "
          "data/photos_ready.")
    print("2. Open https://script.new, paste the whole script, save it and press Run.")


def import_google_form(data: Path, download: Path) -> None:
    cases, _ = load_all(data)
    require_no_published_answers(data)
    copy = data / "labels" / "google_responses.csv"
    gf.save_download(download, copy)
    votes, sureness = gf.read_votes(copy, cases)
    counts = [gf.count_votes(votes, c.case_id) for c in cases]
    seen, kappa = gf.agreement(counts)
    print(f"Friends who voted: {counts[0].total()}")
    print(f"How often two friends agree: {seen:.0%}")
    print("Fleiss' kappa: " + ("can't be calculated" if kappa is None else f"{kappa:.2f}"))
    print("Sureness: " + ", ".join(f"{k} {n}" for k, n in sureness.most_common()))
    for case, votes_here in zip(cases, counts, strict=True):
        if len(votes_here) > 1:
            print(f"- {case.case_id} was split: "
                  + ", ".join(f"{d} {n}" for d, n in votes_here.most_common()))
    final = gf.settle(cases, votes)
    write_records(data / "labels" / "reference.csv", Reference, final)
    print(f"Saved {len(final)} final answers.")


def show(store: Store, run: str, planned: int) -> None:
    t = runner.totals(store, run)
    print("MOCK DATA. This tests the code. It is not a result.")
    print(f"Chats finished: {t['chats finished']} of {planned}")
    print(f"Calls the systems used: {t['calls the systems used']}")
    print(f"Different calls sent: {t['calls']} (the rest were shared)")
    print(f"Attempts saved: {t['attempts']} ({t['failed']} failed, {t['unusable']} unusable, "
          f"{t['cut off']} cut off)")
    print(f"Tokens: {t['input tokens']} input (of which {t['cached tokens']} cached and "
          f"{t['photo tokens']} photo), {t['output tokens']} output, "
          f"{t['thinking tokens']} thinking")
    print(f"Pretend charge: ₹{t['charged inr']:.2f}")
    print(f"Pretend cost if every system ran alone: ₹{t['standalone inr']:.2f}")
    print("Real money spent: ₹0")


def mock_run(data: Path, runs: Path, run: str, limit: float | None) -> int:
    """Only ``cases.csv`` is opened. The private answers are never read."""
    cases = ds.load_cases(data / "cases" / "cases.csv")
    setup = runner.Setup.load(cases, pretend_photos(cases))
    e = setup.experiment
    plan = runner.plan_chats(cases, e)
    store = Store(runs / "mock.db", "mock")
    try:
        outcome = runner.run_all(
            setup, plan, MockModel(e.model.photo_tokens, busy=0.02, timeout=0.01, garbled=0.02),
            store, run, PriceBook.load(e.model.fx_inr_per_usd),
            e.spending.mock_limit_inr if limit is None else limit, sleep=lambda _: None,
        )
        show(store, run, len(plan))
        print(f"Run '{run}': {outcome}")
        for path in runner.export(store, run, runs / "exports"):
            print(f"Saved {path}")
    finally:
        store.close()
    return 0 if outcome == "finished" else 2


def prepare_photos(data: Path) -> None:
    cases = ds.load_cases(data / "cases" / "cases.csv")
    done = prepare(cases, data / "photos", data / "photos_ready")
    print(f"Prepared {done} photos in data/photos_ready. Send this folder to the labellers.")


def live_check(data: Path) -> int:
    """Shows which locks are open. Never sends anything."""
    e, cases = load_experiment(), ds.load_cases(data / "cases" / "cases.csv")
    for command, trial in (("live-trial", True), ("live-run", False)):
        found = live.locks(e, cases, data / "photos_ready", trial=trial)
        print(f"{command}:")
        for lock in found:
            print(f"  [{'open' if lock.is_open else 'CLOSED'}] {lock.name}"
                  + ("" if lock.is_open else f". To open it, {lock.how_to_open}."))
        print("  It would still ask you to type the amount." if all(x.is_open for x in found)
              else "  Paid calls are blocked.")
    return 0


def live_run(data: Path, runs: Path, run: str) -> int:
    cases = ds.load_cases(data / "cases" / "cases.csv")
    e = load_experiment()
    live.require_open(live.locks(e, cases, data / "photos_ready"))
    setup = runner.Setup.load(cases, load_photos(cases, data / "photos_ready"))
    plan = runner.plan_chats(cases, e)
    live.require_yes(e, len(plan))
    store = Store(runs / "live.db", "live")
    try:
        outcome = runner.run_all(setup, plan, live.open_model(e), store, run,
                                 PriceBook.load(e.model.fx_inr_per_usd), e.spending.limit_inr)
        t = runner.totals(store, run)
        print(f"Run '{run}': {outcome}")
        print(f"Chats finished: {t['chats finished']}. Calls sent: {t['attempts']}.")
        print(f"Spent so far in all real runs, before tax: ₹{store.spent():.2f}")
        for path in runner.export(store, run, runs / "exports"):
            print(f"Saved {path}")
    finally:
        store.close()
    return 0 if outcome == "finished" else 2


def live_trial(data: Path, runs: Path, run: str, photos: int) -> int:
    """Measure tokens and cost on a few photos. Never shows a decision.

    The trial has its own limit and its own database. The report can't open that database, and the
    pilot never reuses its answers, so a trial can't become part of the results.
    """
    if photos < 1:
        raise DataError("--photos must be 1 or more")
    cases = ds.load_cases(data / "cases" / "cases.csv")
    e = load_experiment()
    live.require_open(live.locks(e, cases, data / "photos_ready", trial=True))
    setup = runner.Setup.load(cases, load_photos(cases, data / "photos_ready"))
    everything = runner.plan_chats(cases, e)
    chosen = list(dict.fromkeys(p.case_id for p in everything))[:photos]
    plan = [p for p in everything if p.case_id in chosen]
    live.require_yes(e, len(plan), trial=True)
    store = Store(runs / "trial.db", "trial")
    try:
        outcome = runner.run_all(setup, plan, live.open_model(e), store, run,
                                 PriceBook.load(e.model.fx_inr_per_usd),
                                 e.spending.trial_limit_inr)
        print(f"Trial '{run}': {outcome}")
        for r in runner.usage_by_step(store, run):
            print(f"- {r['step']}: {r['calls']} answered calls. On average {r['input']:.0f} input, "
                  f"{r['cached']:.0f} cached, {r['output']:.0f} output and {r['thinking']:.0f} "
                  f"thinking tokens, ₹{r['cost']:.3f}")
        t = runner.totals(store, run)
        print(f"Attempts: {t['attempts']} ({t['failed']} failed, {t['unusable']} unusable)")
        if t["chats finished"]:
            guess = t["charged inr"] / t["chats finished"] * len(everything)
            print(f"Rough cost of the whole pilot at this rate, before tax: ₹{guess:.0f}")
        print(f"Spent on all trials, before tax: ₹{store.spent():.2f}")
        print("Decisions are saved but not shown. They must not be used as results.")
    finally:
        store.close()
    return 0 if outcome == "finished" else 2


def sample_size(data: Path) -> None:
    """Counts setups, not photos, because photos of one setup aren't independent."""
    e = load_experiment()
    cases, staging = load_all(data)
    genuine = {s.setup_id for s in staging if s.claim_is_genuine}
    not_due = {s.setup_id for s in staging if s.planned_decision in ("reject", "ask")}
    clear = {s.setup_id for s in staging if s.planned_decision != "ask"}
    limits = e.shipping_limits.main
    table = [
        ("2% refusal ceiling", e.genuine_refused_ceiling, "a genuine claim", genuine),
        ("Extra genuine refusals", limits.genuine_refused, "a genuine claim", genuine),
        ("Extra payments against policy", limits.payments_against_policy, "no refund due", not_due),
        ("Extra evidence requests", limits.unneeded_evidence_requests, "a clear photo", clear),
        ("No-answer ceiling", e.no_answer_ceiling, "any case", {s.setup_id for s in staging}),
    ]
    print("Setups needed to pass, if this many setups show a problem:")
    for name, limit, what, have in table:
        need = [setups_needed(limit, k, e.confidence_one_sided) for k in range(3)]
        print(f"- {name} ({limit:.0%}), setups with {what}: none {need[0]}, one {need[1]}, "
              f"two {need[2]}. This dataset has {len(have)}.")


def check_ranges(data: Path) -> None:
    _, staging = load_all(data)
    counts: dict[str, int] = {}
    for s in staging:
        counts[s.setup_id] = counts.get(s.setup_id, 0) + 1
    print("Invented data. How often does a nominal 95% range hold the true value?")
    for name, sizes in ((f"This dataset, {len(counts)} setups", list(counts.values())),
                        ("150 setups with 2 photos each", [2] * 150)):
        print(f"- {name}: {coverage(sizes, 1000, load_experiment().random_seed):.1%}")


def load_references(data: Path, kind: str, staging) -> tuple[list[Reference], str]:
    """The human answers. Only a mock rehearsal may use the author's plan as a stand-in."""
    if kind == "mock":
        return [
            Reference(case_id=s.case_id, decision=s.planned_decision,
                      refund_inr=s.planned_refund_inr, settled_by="agreement")
            for s in staging
        ], "Stand-in answers copied from the author's plan. No person has labelled anything."
    path = data / "labels" / "reference.csv"
    answers = parse(Reference, read_rows(path), path.name)
    if all(a.settled_by == "published_date" for a in answers):
        return answers, "Right answers worked out from the dates published with the ExpDate photos."
    return answers, "Human answers from reference.csv."


def scored(data: Path, runs: Path, kind: str, run: str):
    """Private files are opened here, after every AI answer has been saved."""
    path = runs / f"{kind}.db"
    if not path.exists():
        raise DataError(f"There are no {kind} runs in {runs}")
    e, rules = load_experiment(), load_scoring()
    cases, staging = load_all(data)
    references, source = load_references(data, kind, staging)
    truths = scoring.build_truth(cases, staging, references)
    store = Store(path, kind)
    try:
        started = store.rows("SELECT started_at FROM runs WHERE run = ?", run)
        if not started:
            raise DataError(f"There is no run called '{run}'")
        scores = scoring.score_run(
            store, run, truths, scoring.make_rates(e, rules), rules.amount_tolerance_inr)
    except BaseException:
        store.close()
        raise
    return store, cases, scores, started[0]["started_at"], source


def make_report(data: Path, runs: Path, kind: str, run: str) -> None:
    store, cases, scores, started, source = scored(data, runs, kind, run)
    store.close()
    e, rules = load_experiment(), load_scoring()
    planned = {p.name for p in runner.plan_chats(cases, e)}
    done = {s.chat["chat"] for s in scores}
    facts = [f"Run '{run}', started {started}",
             f"{len({s.truth.case_id for s in scores})} photos from "
             f"{len({s.truth.setup_id for s in scores})} setups",
             f"{len(done & planned)} of {len(planned)} planned chats finished",
             source, freeze.status(started)[1]]
    if planned - done:
        facts.append("THIS RUN ISN'T FINISHED. The numbers will change.")
    parts = report.build(scores, e, rules, runs / "review", kind, run)
    folder = runs / "reports"
    page = folder / f"{kind}_{run}_report.html"
    folder.mkdir(parents=True, exist_ok=True)
    page.write_text(report.to_html(parts, facts, kind == "mock"), encoding="utf-8")
    report.save_scores(folder / f"{kind}_{run}_scores.csv", scores, kind)
    if kind == "mock":
        print(report.MOCK_WARNING)
    print(f"Saved {page}")


def make_review(data: Path, runs: Path, kind: str, run: str) -> None:
    store, cases, scores, _, _ = scored(data, runs, kind, run)
    e, rules = load_experiment(), load_scoring()
    try:
        primary = report.pick(scores, rules.primary_test, rules.primary_turns)
        notes = review.make_notes_form(
            store, run, cases, load_policies(), runs / "review", e.random_seed)
        decisions = review.make_decisions_form(primary, kind, run, runs / "review")
    finally:
        store.close()
    print(f"Fill in this one first, before looking at any decision: {notes}")
    print(f"Then this one: {decisions}")


def freeze_rules() -> None:
    entry = freeze.freeze()
    print(f"Scoring rules frozen at {entry['frozen_at']}. Commit configs/frozen_rules.json to Git.")


def use_utf8() -> None:
    """Windows uses an older alphabet when output goes to a file or a program. It has no ₹."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    use_utf8()
    parser = argparse.ArgumentParser(prog="refund_lab", description="Pilot for AI Under Load 2")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="data folder")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("make-plan", help="number the planned photos and write the photo list")
    opened = sub.add_parser("make-open-data", help="build the test from the open ExpDate photos")
    opened.add_argument("--source", type=Path, required=True, help="Products-Real/evaluation")
    check = sub.add_parser("check-data", help="look for mistakes in the dataset")
    check.add_argument("--photos", action="store_true", help="also check the photo files")
    form = sub.add_parser("make-form", help="write a blank form for labeller A, B or C")
    form.add_argument("who", choices=["A", "B", "C"])
    sub.add_parser("compare", help="show how often A and B agree")
    sub.add_parser("finish-labels", help="save the final human answers")
    sub.add_parser("make-google-form", help="write the script that makes the Google Form")
    answers = sub.add_parser("import-google-form", help="turn the friends' answers into labels")
    answers.add_argument("file", type=Path, help="the file downloaded from Google Forms")
    mock = sub.add_parser("mock-run", help="run all the systems offline with the pretend model")
    mock.add_argument("--run", default="practice", help="run name. Use the same one to resume")
    mock.add_argument("--limit", type=float, help="pretend spending limit in rupees")
    mock.add_argument("--runs", type=Path, default=ROOT / "runs", help="where runs are saved")
    sub.add_parser("prepare-photos", help="turn, shrink and clean the photos for everyone")
    sub.add_parser("sample-size", help="show how many separate setups each limit needs")
    sub.add_parser("check-ranges", help="test the 95%% ranges on invented data")
    sub.add_parser("live-check", help="show which locks on paid calls are closed. Sends nothing")
    real = sub.add_parser("live-run", help="PAID. Blocked until every lock is open")
    real.add_argument("--run", required=True)
    real.add_argument("--runs", type=Path, default=ROOT / "runs")
    trial = sub.add_parser("live-trial", help="PAID. Measures tokens and cost on a few photos")
    trial.add_argument("--run", default="trial1")
    trial.add_argument("--photos", type=int, default=1, help="how many photos to use")
    trial.add_argument("--runs", type=Path, default=ROOT / "runs")
    sub.add_parser("freeze-rules", help="lock the scoring rules with today's date")
    for name, words in (("report", "score a run and write the report"),
                        ("make-review", "write the two forms for checking notes and causes")):
        p = sub.add_parser(name, help=words)
        p.add_argument("--run", default="practice")
        p.add_argument("--kind", choices=["mock", "live"], default="mock")
        p.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    try:
        match args.command:
            case "make-plan":
                make_plan(args.data)
            case "make-open-data":
                make_open_data(args.data, args.source)
            case "check-data":
                check_data(args.data, args.photos)
            case "make-form":
                make_form(args.data, args.who)
            case "compare":
                compare(args.data)
            case "finish-labels":
                finish_labels(args.data)
            case "make-google-form":
                make_google_form(args.data)
            case "import-google-form":
                import_google_form(args.data, args.file)
            case "mock-run":
                return mock_run(args.data, args.runs, args.run, args.limit)
            case "prepare-photos":
                prepare_photos(args.data)
            case "sample-size":
                sample_size(args.data)
            case "check-ranges":
                check_ranges(args.data)
            case "live-check":
                return live_check(args.data)
            case "live-run":
                return live_run(args.data, args.runs, args.run)
            case "live-trial":
                return live_trial(args.data, args.runs, args.run, args.photos)
            case "freeze-rules":
                freeze_rules()
            case "report":
                make_report(args.data, args.runs, args.kind, args.run)
            case "make-review":
                make_review(args.data, args.runs, args.kind, args.run)
    except DataError as exc:
        print(f"Please fix this first:\n{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
