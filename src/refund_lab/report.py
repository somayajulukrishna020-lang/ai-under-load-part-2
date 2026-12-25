"""Build the report: tables only, no conclusions. People write the conclusions."""

from __future__ import annotations

import html
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median, quantiles

from refund_lab import review
from refund_lab.config import Experiment, Limits, Scoring
from refund_lab.files import write_rows
from refund_lab.scoring import (
    NO_ANSWER_LEVELS,
    RATES,
    Rates,
    Score,
    all_rates,
    make_rates,
    mistake_cost,
)
from refund_lab.stats import Range, bootstrap, exact_upper, mcnemar, one_per_setup, verdict
from refund_lab.systems import ALL_SYSTEMS, SYSTEMS

MOCK_WARNING = ("REHEARSAL WITH MOCK DATA. The decisions are dice rolls and the human answers are "
                "stand-ins. No number on this page is a finding. Never quote or post it.")


@dataclass
class Section:
    title: str
    headers: list[str]
    rows: list[list[str]]
    notes: list[str] = field(default_factory=list)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def points(x: float) -> str:
    return f"{100 * x:+.1f}"


def rupees(x: float) -> str:
    return f"₹{x:,.2f}"


def signed_rupees(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}₹{abs(x):,.2f}"


class Analysis:
    """All the numbers for one chat test, such as 'fixed, 6 turns'."""

    def __init__(self, scores: list[Score], e: Experiment, s: Scoring) -> None:
        self.e, self.s = e, s
        self.by_system: dict[str, dict[str, Score]] = {}
        for score in scores:
            if score.chat["repeat"] == 1:  # repeat runs only measure stability
                self.by_system.setdefault(score.chat["system"], {})[score.truth.case_id] = score
        self.systems = [name for name in ALL_SYSTEMS if name in self.by_system]
        self.setup_of = {x.truth.case_id: x.truth.setup_id for x in scores}

    def range_of(self, values: dict[str, float]) -> Range | None:
        ids = sorted(values)
        return bootstrap([values[i] for i in ids], [self.setup_of[i] for i in ids],
                         self.s.bootstrap_samples, self.e.random_seed, self.e.confidence_one_sided)

    def rate(self, system: str, name: str, group: str | None = None) -> dict[str, float]:
        counts, happened = RATES[name]
        return {i: float(happened(x)) for i, x in self.by_system[system].items()
                if counts(x.truth) and group in (None, x.truth.group, x.truth.policy_id)}

    def rate_change(self, system: str, name: str, group: str | None = None) -> dict[str, float]:
        """This system minus A, case by case, on the cases both finished."""
        a, b = self.rate("A", name, group), self.rate(system, name, group)
        return {i: b[i] - a[i] for i in b.keys() & a.keys()}

    def money(self, system: str, name: str) -> dict[str, float]:
        return {i: getattr(x, name) for i, x in self.by_system[system].items()}

    def money_change(self, system: str, name: str) -> dict[str, float]:
        a, b = self.money("A", name), self.money(system, name)
        return {i: b[i] - a[i] for i in b.keys() & a.keys()}

    def exact(self, values: dict[str, float]) -> tuple[int, int, float]:
        """(times it happened, setups, exact upper bound), with one case per setup."""
        ids = one_per_setup(list(values), self.setup_of, self.e.random_seed)
        bad = sum(values[i] > 0 for i in ids)
        return bad, len(ids), exact_upper(bad, len(ids), self.e.confidence_one_sided)

    def limit_check(self, system: str, name: str, limit: float) -> tuple[str, Range, float] | None:
        change = self.rate_change(system, name)
        r = self.range_of(change)
        if r is None:
            return None
        upper = self.exact(change)[2]
        differing = {self.setup_of[i] for i, v in change.items() if v != 0}
        bounds = [r.upper] + ([upper] if len(differing) < self.s.few_setups else [])
        return verdict(r.value, bounds, limit), r, upper

    def ceiling_check(
        self, system: str, name: str = "genuine_refused"
    ) -> tuple[str, Range, float] | None:
        """An absolute limit for one system, whatever A does."""
        limits = {"genuine_refused": self.e.genuine_refused_ceiling,
                  "no_answer": self.e.no_answer_ceiling}
        values = self.rate(system, name)
        r = self.range_of(values)
        if r is None:
            return None
        upper = self.exact(values)[2]
        return verdict(r.value, [r.upper, upper], limits[name]), r, upper

    def refused_or_silent(self, system: str) -> float:
        """Genuine claims refused, if every chat with no answer were a refusal too."""
        x = [i for i in self.by_system[system].values() if i.truth.genuine]
        return mean(i.refused or i.label == "no_answer" for i in x) if x else 0.0

    def limits_verdict(self, system: str, limits: Limits) -> str:
        checks = [self.limit_check(system, n, v) for n, v in limits.model_dump().items()]
        results = [c[0] if c else "Inconclusive" for c in checks]
        return next((v for v in ("Fail", "Inconclusive") if v in results), "Pass")


# ---- Sections ----

def with_range(r: Range | None, show) -> str:
    return "no cases" if r is None else f"{show(r.value)} ({show(r.low)} to {show(r.high)})"


def rate_cell(a: Analysis, system: str, name: str) -> str:
    values = a.rate(system, name)
    r = a.range_of(values)
    if r is None:
        return "no cases"
    return f"{int(sum(values.values()))}/{r.cases}, {pct(r.value)} ({pct(r.low)} to {pct(r.high)})"


def rates_section(a: Analysis, title: str, names: dict[str, str]) -> Section:
    return Section(title, ["System", *names.values()],
                   [[s, *(rate_cell(a, s, n) for n in names)] for s in a.systems])


REAL_WORLD = {"genuine_refused": "Genuine claims refused",
              "genuine_no_answer": "Genuine claims with no answer",
              "false_claims_paid": "False claims paid"}
POLICY = {"right": "Right decision and amount",
          "payments_against_policy": "Payments against policy",
          "due_but_refused": "Refunds due but refused",
          "decided_without_evidence": "Decided without enough evidence",
          "unneeded_evidence_requests": "Unneeded evidence requests",
          "wrong_amount": "Wrong amount", "no_answer": "No answer"}


def others(a: Analysis) -> list[str]:
    return [s for s in a.systems if s != "A"] if "A" in a.systems else []


def accuracy_section(a: Analysis) -> Section:
    rows = []
    for s in others(a):
        change = a.rate_change(s, "right")
        ids = one_per_setup(list(change), a.setup_of, a.e.random_seed)
        worse, better = (sum(change[i] == v for i in ids) for v in (-1, 1))
        rows.append([s, with_range(a.range_of(change), points),
                     str(sum(v == -1 for v in change.values())),
                     str(sum(v == 1 for v in change.values())),
                     f"{mcnemar(worse, better):.3f} ({len(ids)} setups)"])
    return Section(
        "Right decisions compared with A",
        ["System", "Change in points (nominal 95% range)", "Only A right", "Only this system right",
         "McNemar p, one case per setup"], rows,
        ["Paired on the same cases. A minus sign means fewer right decisions than A."])


def limits_section(a: Analysis) -> Section:
    e, rows = a.e, []
    names = {"genuine_refused": "Genuine claims refused",
             "payments_against_policy": "Payments against policy",
             "unneeded_evidence_requests": "Unneeded evidence requests"}
    for s in others(a):
        for name, words in names.items():
            limit = getattr(e.shipping_limits.main, name)
            check = a.limit_check(s, name, limit)
            if check is None:
                rows.append([s, words, "no cases", "", "", points(limit), "Inconclusive"])
                continue
            result, r, exact = check
            if r.low > limit:
                result += ", clearly worse"
            rows.append([s, words, points(r.value), points(r.upper), points(exact),
                         points(limit), result])
    return Section(
        "Shipping limits, compared with A",
        ["System", "Measure", "Increase, points", "Upper bound", "Exact upper bound", "Limit",
         "Result"], rows,
        ["The exact bound uses one case per setup and decides only when few setups differ."])


def ceiling_section(a: Analysis) -> Section:
    rows = []
    for s in a.systems:
        check = a.ceiling_check(s)
        if check is None:
            continue
        result, r, exact = check
        refused = a.rate(s, "genuine_refused")
        setups = {a.setup_of[i] for i in refused}
        hit = {a.setup_of[i] for i, v in refused.items() if v}
        rows.append([s, pct(r.value), pct(r.upper), pct(exact), f"{len(hit)}/{len(setups)}",
                     pct(a.refused_or_silent(s)), result])
    return Section(f"Ceiling: at most {pct(a.e.genuine_refused_ceiling)} of genuine claims refused",
                   ["System", "Refused", "Upper bound", "Exact upper bound",
                    "Setups with a wrong refusal", "If every silent chat were a refusal",
                    "Result"], rows)


def no_answer_section(a: Analysis) -> Section:
    rows = []
    for s in a.systems:
        result, r, exact = a.ceiling_check(s, "no_answer")
        rows.append([s, pct(r.value), pct(r.upper), pct(exact), result,
                     rate_cell(a, s, "genuine_no_answer"), pct(a.refused_or_silent(s))])
    return Section(f"Ceiling: at most {pct(a.e.no_answer_ceiling)} of chats with no answer",
                   ["System", "No answer, all chats", "Upper bound", "Exact upper bound",
                    "Result", "No answer, genuine claims only",
                    "Genuine claims refused or left silent"], rows,
                   ["The limit counts all chats. The last two columns are for information. A "
                    "system can stay inside both ceilings and still fail more genuine customers."])


def outcome_section(a: Analysis) -> Section:
    rows = []
    for s in others(a):
        main = a.limits_verdict(s, a.e.shipping_limits.main)
        ceiling = a.ceiling_check(s)
        ceiling_result = ceiling[0] if ceiling else "Inconclusive"
        silent = a.ceiling_check(s, "no_answer")[0]
        cheaper = mean(a.money_change(s, "system_caused").values()) < 0
        if "Fail" in (main, ceiling_result, silent) or not cheaper:
            final = "Doesn't ship"
        else:
            passed = main == ceiling_result == silent == "Pass"
            final = "Ships" if passed else "Inconclusive, test more"
        rows.append([s, a.limits_verdict(s, a.e.shipping_limits.strict), main,
                     a.limits_verdict(s, a.e.shipping_limits.loose), ceiling_result,
                     silent, "yes" if cheaper else "no", final])
    return Section("Outcome",
                   ["System", "Strict limits", "Main limits", "Loose limits", "Refusal ceiling",
                    "No-answer ceiling", "Cheaper than A with mistakes", "Outcome"], rows,
                   ["The main limits, both ceilings and the cost decide the outcome."])


def cost_section(a: Analysis) -> Section:
    rows = []
    for s in a.systems:
        x = list(a.by_system[s].values())
        gap = mean(i.overall - i.system_caused for i in x)
        right = sum(i.right for i in x)
        rows.append([
            s, rupees(mean(i.model_cost for i in x)),
            signed_rupees(mean(0 if i.right else i.calculated for i in x)),
            rupees(mean(0 if i.right else i.assumed for i in x)),
            rupees(mean(i.system_caused for i in x)), signed_rupees(gap),
            rupees(mean(i.overall for i in x)),
            rupees(sum(i.system_caused for i in x) / right) if right else "none right"])
    return Section(
        "Cost per ticket",
        ["System", "Measured: model", "Calculated: wrong refunds", "Assumed: other losses",
         "System-caused total", "Policy gaps", "Overall total", "Cost per right decision"], rows,
        ["Base mistake costs. The calculated column can be negative, because a wrongly refused "
         "refund stays with the company."])


def cost_change_section(a: Analysis) -> Section:
    rows = []
    for s in others(a):
        total = a.range_of(a.money_change(s, "system_caused"))
        saving = -mean(a.money_change(s, "model_cost").values())
        extra = -mean(a.rate_change(s, "right").values())
        if saving > 0 and extra > 0:
            flips = f"{rupees(saving / extra)} per extra mistake"
        elif saving > 0:
            flips = "no extra mistakes measured"
        else:
            flips = "no model saving"
        refusals = "no model saving" if saving <= 0 else points(break_even_refusals(a, saving))
        low, high, wins = scenario_range(a, s)
        rows.append([s, signed_rupees(-saving), with_range(total, signed_rupees),
                     f"{signed_rupees(low)} to {signed_rupees(high)}",
                     f"{wins} of {len(all_rates(a.e, a.s))}", flips,
                     refusals])
    return Section(
        "Cost per ticket compared with A",
        ["System", "Model cost", "System-caused total (nominal 95% range)",
         "Lowest to highest, all cost combinations", "Combinations cheaper than A",
         "Break-even cost of a mistake", "Break-even rise in genuine refusals, points"], rows,
        ["A minus sign means cheaper than A."])


def break_even_refusals(a: Analysis, saving: float) -> float:
    """The rise in genuine refusals that would eat the whole model saving."""
    genuine = [x for x in a.by_system["A"].values() if x.truth.genuine]
    if not genuine:
        return float("inf")
    v = a.e.mistake_costs_inr.base.false_refusal
    return saving / v / (len(genuine) / len(a.by_system["A"]))


def scenario_range(a: Analysis, system: str) -> tuple[float, float, int]:
    changes = [change_with(a, system, r) for r in all_rates(a.e, a.s)]
    return min(changes), max(changes), sum(c < 0 for c in changes)


def change_with(a: Analysis, system: str, rates: Rates) -> float:
    """System-caused cost per ticket compared with A, under other cost assumptions."""
    def total(x: Score) -> float:
        if x.right:
            return x.model_cost
        return x.model_cost + sum(mistake_cost(
            x.truth, x.chat["decision"], x.chat["refund_inr"], rates, a.s.amount_tolerance_inr))

    ids = a.by_system["A"].keys() & a.by_system[system].keys()
    return mean(total(a.by_system[system][i]) - total(a.by_system["A"][i]) for i in ids)


def sensitivity_section(a: Analysis) -> Section:
    """The two softest guesses, tested on their own with the other costs at base."""
    costs = a.s.no_answer_costs_inr
    choices = [(shape, level) for shape in (True, False) for level in NO_ANSWER_LEVELS]
    rows = [[s, *(signed_rupees(change_with(
        a, s, make_rates(a.e, a.s, no_answer=level, proportional=shape)))
        for shape, level in choices)] for s in others(a)]
    return Section(
        "Does the answer depend on two guesses?",
        ["System", *(f"{'Loss follows the amount' if shape else 'Any unpaid amount risks all'}, "
                     f"no answer {rupees(getattr(costs, level))}" for shape, level in choices)],
        rows,
        ["System-caused cost per ticket compared with A. If the sign changes along a row, the "
         "answer depends on a guess and the paper must say so."])


def cost_at_share(a: Analysis, system: str, share: float) -> float | None:
    """System-caused cost per ticket if this share of all claims were false."""
    groups = [[x.system_caused for x in a.by_system[system].values() if x.truth.genuine == genuine]
              for genuine in (True, False)]
    if not all(groups):
        return None
    return (1 - share) * mean(groups[0]) + share * mean(groups[1])


def scale_section(a: Analysis) -> Section:
    scale = a.e.business_scale
    rows = []
    for s in a.systems:
        costs = [cost_at_share(a, s, share) for share in scale.false_claim_shares]
        base = [cost_at_share(a, "A", share) for share in scale.false_claim_shares]
        if None in costs or None in base:
            continue
        rows.append([s, *(rupees(c) for c in costs),
                     *("" if s == "A" else signed_rupees((c - b) * scale.tickets_per_month)
                       for c, b in zip(costs, base, strict=True))])
    shares = [f"{share:.0%} false claims" for share in scale.false_claim_shares]
    return Section(
        f"At company scale: {scale.tickets_per_month:,} tickets a month",
        ["System", *(f"Per ticket, {x}" for x in shares),
         *(f"Monthly change from A, {x}" for x in shares)], rows,
        ["The ticket count and the false-claim shares are assumptions. These rows also assume that "
         "every real ticket is as hard as the test photos, which is not true. So they show how the "
         "cost moves with fraud. They don't forecast a company's bill."])


def reliability_section(a: Analysis) -> Section:
    rows = []
    for s in a.systems:
        x = [i.chat for i in a.by_system[s].values()]
        outcomes = Counter(c["outcome"] for c in x)
        unusable, answered = (sum(c[k] for c in x)
                              for k in ("unusable_attempts", "answered_attempts"))
        times = [c["latency_ms"] / 1000 for c in x]
        slow = quantiles(times, n=20, method="inclusive")[-1] if len(times) > 1 else times[0]
        rows.append([
            s, f"{outcomes['unusable_answer']}/{len(x)}", f"{outcomes['no_decision']}/{len(x)}",
            f"{unusable}/{answered}, {pct(unusable / answered)}",
            rupees(mean(c["unusable_cost"] for c in x)), str(sum(c["failed_attempts"] for c in x)),
            rupees(mean(c["failed_cost"] for c in x)), f"{median(times):.2f}s", f"{slow:.2f}s"])
    return Section(
        "Unusable answers, retries and time",
        ["System", "Chats with no usable answer", "Chats with no decision",
         "Unusable answers among all answers", "Their cost per ticket", "Service failures",
         "Most those could cost per ticket", "Median time", "Slowest 5%"], rows,
        ["The cost of unusable answers is already inside the model cost. Service failures aren't, "
         "because their charge is unknown."])


def look_counts(scores: list[Score]) -> Counter:
    """What the second looks did, for the chats that had one."""
    names = {(False, True): "fixed", (True, False): "spoiled", (True, True): "still right",
             (False, False): "still wrong"}
    return Counter(names[x.first_label == "right", x.right] for x in scores)


def looks_section(a: Analysis) -> Section:
    rows = []
    for s in a.systems:
        if ALL_SYSTEMS[s].second_look is None:
            continue
        x = list(a.by_system[s].values())
        looked = [i for i in x if i.chat["looked_again"]]
        c = look_counts(looked)
        missed = sum(not i.right for i in x if not i.chat["looked_again"])
        why = Counter(i.chat["look_reason"] for i in looked)
        rows.append([
            s, f"{len(looked)}/{len(x)}, {pct(len(looked) / len(x))}", str(c["fixed"]),
            str(c["spoiled"]), str(c["still right"]), str(c["still wrong"]), str(missed),
            rupees(mean(i.chat["look_cost"] for i in x)),
            f"{mean(i.chat['look_latency_ms'] for i in looked) / 1000:.2f}s" if looked else "none",
            ", ".join(f"{k.replace('_', ' ')} {n}" for k, n in why.most_common())])
    return Section(
        "Second looks by C1 and C2",
        ["System", "Reopened the photo", "Mistakes fixed", "Right decisions spoiled",
         "Still right", "Still wrong", "Mistakes never noticed", "Extra cost per ticket",
         "Extra time per look", "Why"], rows)


def c2_choice_section(a: Analysis) -> Section:
    rows = []
    for s in ("C2-short", "C2-long"):
        if s not in a.by_system:
            continue
        extra = [x for x in a.by_system[s].values()
                 if x.chat["look_reason"] == "about_to_refuse"]
        c = look_counts(extra)
        choice = "C1" if c["spoiled"] > c["fixed"] else "C2"
        rows.append([s, str(len(extra)), str(c["fixed"]), str(c["spoiled"]),
                     choice if extra else "C2, but there were no extra looks to judge"])
    return Section("Which version of C goes to the main test",
                   ["System", "Extra looks before a refusal", "Mistakes fixed",
                    "Right decisions spoiled", "The rule picks"], rows)


def groups_section(a: Analysis) -> Section:
    policies = sorted({x.truth.policy_id for x in a.by_system[a.systems[0]].values()
                       if x.truth.group == "family"})
    groups = ["family", "control", *policies]
    rows = []
    for s in a.systems:
        cells = []
        for g in groups:
            values = a.rate(s, "right", g).values()
            cells.append(f"{int(sum(values))}/{len(values)}" if values else "none")
        rows.append([s, *cells])
    return Section("Right decisions by group",
                   ["System", "All five families", "Easy control cases",
                    *(p.capitalize() for p in policies)], rows)


def length_section(scores: list[Score]) -> Section:
    """Model cost by chat length, on the cases that were run at every length."""
    fixed = [x for x in scores if x.chat["test"] == "fixed" and x.chat["repeat"] == 1
             and x.chat["system"] in SYSTEMS]
    lengths = sorted({x.chat["planned_turns"] for x in fixed})
    cost: dict[tuple[str, int], dict[str, float]] = {}
    for x in fixed:
        cost.setdefault((x.chat["system"], x.chat["planned_turns"]), {})[x.truth.case_id] = \
            x.model_cost
    names = [s for s in SYSTEMS if all((s, n) in cost for n in lengths)]
    ids = set.intersection(*(set(cost[s, n]) for s in names for n in lengths)) if names else set()
    rows = []
    if ids and "A" in names:
        average = {(s, n): mean(cost[s, n][i] for i in ids) for s in names for n in lengths}
        for s in names:
            cheaper = [n for n in lengths if average[s, n] < average["A", n]]
            rows.append([s, *(rupees(average[s, n]) for n in lengths),
                         "" if s == "A" else str(cheaper[0]) if cheaper else "never, up to here"])
    return Section("Model cost per ticket by chat length",
                   ["System", *(f"{n} turns" if n > 1 else "1 turn" for n in lengths),
                    "First tested length cheaper than A"], rows,
                   [f"The same {len(ids)} cases at every length."])


def hypotheses_section(a: Analysis) -> Section:
    rows = []
    for length in ("short", "long"):
        b, c = f"B-{length}", f"C2-{length}"
        if not {"A", b, c} <= a.by_system.keys():
            continue
        family, control = (a.range_of(a.rate_change(b, "right", g)) for g in ("family", "control"))
        lost = a.range_of(a.rate_change(b, "right"))
        rows.append([f"1. {b} makes more mistakes than A", with_range(lost, points)])
        if family and control:
            rows.append([f"1. The gap is larger in the families ({b})",
                         f"families {points(family.value)}, control {points(control.value)}"])
        saving = {s: -mean(a.money_change(s, "model_cost").values()) for s in (b, c)}
        for version in (f"C1-{length}", c):
            if lost.high < 0:
                back = mean(a.rate_change(version, "right").values()) - lost.value
                shown = pct(back / -lost.value)
            else:
                shown = "not shown, because A isn't clearly better than B"
            rows.append([f"3. Lost accuracy recovered by {version}", shown])
            kept = -mean(a.money_change(version, "model_cost").values())
            rows.append([f"3. Model saving kept by {version}",
                         pct(kept / saving[b]) if saving[b] > 0
                         else "not shown, because B isn't cheaper than A"])
        total = mean(a.money_change(b, "system_caused").values())
        rows.append([f"4. {b} is cheaper to run but costs more with mistakes",
                     f"model {signed_rupees(-saving[b])}, total {signed_rupees(total)}"])
        rows.append([f"5. Break-even rise in genuine refusals ({b}), points",
                     points(break_even_refusals(a, saving[b])) if saving[b] > 0
                     else "no model saving"])
    return Section("Numbers behind the hypotheses", ["Hypothesis", "Number"], rows,
                   ["Hypothesis 2 uses the chat length table. The pilot doesn't test these."])


def stability_section(scores: list[Score]) -> Section:
    answers: dict[tuple, dict[str, list]] = {}
    for x in scores:
        c = x.chat
        answers.setdefault((c["system"], c["test"], c["planned_turns"]), {}).setdefault(
            c["case_id"], []).append((c["decision"], c["refund_inr"]))
    rows = []
    for (system, test, turns), cases in sorted(answers.items()):
        repeated = [v for v in cases.values() if len(v) > 1]
        if repeated:
            same = sum(len(set(v)) == 1 for v in repeated)
            rows.append([system, test, str(turns), f"{same}/{len(repeated)}"])
    return Section("Same answer every time", ["System", "Test", "Turns", "Cases"], rows,
                   [] if rows else ["No repeat runs were made."])


def review_sections(folder: Path, kind: str, run: str, primary: list[Score]) -> list[Section]:
    notes = review.read_notes_form(folder, kind, run)
    checks = review.read_decisions_form(folder, kind, run, primary)
    fact = Section("What happened to the deciding fact in the notes",
                   ["Notes", *(k.value.replace("_", " ") for k in review.Kept)], [])
    if notes is None:
        fact.notes = ["The notes haven't been checked by a person yet."]
    else:
        for name, cases in sorted(notes.items()):
            c = Counter(cases.values())
            fact.rows.append([name, *(str(c[k]) for k in review.Kept)])
        if {"short", "long"} <= notes.keys():
            fact.notes = [f"The rule picks the {review.choose_length(notes)} summary."]
    cause = Section("Main cause of wrong decisions",
                    ["System", *(c.value.replace("_", " ") for c in review.Cause),
                     "Right decision, wrong reason"], [])
    if checks is None:
        cause.notes = ["The decisions haven't been checked by a person yet."]
    else:
        for s in ALL_SYSTEMS:
            mine = [checks[x.chat["last_call"][:16]] for x in primary
                    if x.chat["system"] == s and x.chat["decision"] is not None]
            if mine:
                c = Counter(m.main_cause for m in mine)
                lucky = sum(m.label == "right" and m.reason_ok == "no" for m in mine)
                cause.rows.append([s, *(str(c[k]) for k in review.Cause), str(lucky)])
    return [fact, cause]


# ---- The whole report ----

def pick(scores: list[Score], test: str, turns: int) -> list[Score]:
    """One result for each case. Repeat runs are left for the stability table."""
    return [x for x in scores if x.chat["test"] == test and x.chat["planned_turns"] == turns
            and x.chat["repeat"] == 1]


def build(scores: list[Score], e: Experiment, s: Scoring, folder: Path, kind: str, run: str
          ) -> list[tuple[str, list[Section]]]:
    parts = []
    primary = pick(scores, s.primary_test, s.primary_turns)
    if primary:
        a = Analysis(primary, e, s)
        main = [rates_section(a, "What happened to real customers and money", REAL_WORLD),
                rates_section(a, "Did it follow the policy", POLICY)]
        if others(a):
            main += [accuracy_section(a), limits_section(a), ceiling_section(a),
                     no_answer_section(a), outcome_section(a), cost_section(a),
                     cost_change_section(a), sensitivity_section(a), scale_section(a)]
        main += [reliability_section(a), looks_section(a), c2_choice_section(a),
                 groups_section(a), *review_sections(folder, kind, run, primary)]
        if others(a):
            main.append(hypotheses_section(a))
        parts.append((f"Main result: {s.primary_test} chats, {s.primary_turns} turns", main))
    parts.append(("Chat length and stability",
                  [length_section(scores), stability_section(scores)]))
    for test, turns in sorted({(x.chat["test"], x.chat["planned_turns"]) for x in scores},
                              key=lambda k: (k[0] != "natural", k[1])):
        if (test, turns) == (s.primary_test, s.primary_turns):
            continue
        a = Analysis(pick(scores, test, turns), e, s)
        name = f"natural chats, up to {turns} turns" if test == "natural" else \
            f"fixed chats, {turns} turn{'s' if turns > 1 else ''}"
        extra = [rates_section(a, "What happened to real customers and money", REAL_WORLD),
                 rates_section(a, "Did it follow the policy", POLICY), cost_section(a),
                 reliability_section(a), looks_section(a)]
        parts.append((f"Supporting detail: {name}", extra))
    return parts


STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#111}
table{border-collapse:collapse;font-size:13px;margin:.5rem 0 1.5rem}
th,td{border-bottom:1px solid #ccc;padding:.35rem .7rem;text-align:left;vertical-align:top}
.scroll{overflow-x:auto}.warn{border:2px solid #111;padding:.8rem;font-weight:700}
h2{margin-top:2.5rem;border-top:2px solid #111;padding-top:1rem}
"""


RANGE_NOTE = (
    "Ranges are nominal 95% ranges. That is their design target, not a promise. With only a few "
    "setups they are too narrow: in a simulation with invented data they held the true value about "
    "85% of the time with 6 setups, 92% with 15 and 96% with 40 single photos. "
    "Run 'python -m refund_lab check-ranges' to repeat it.")


def to_html(parts: list[tuple[str, list[Section]]], facts: list[str], mock: bool) -> str:
    esc = html.escape
    warning = f'<p class="warn">{esc(MOCK_WARNING)}</p>' if mock else ""
    tag = "MOCK · " if mock else ""
    out = [f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>{tag}Pilot report</title>',
           f"<style>{STYLE}</style><h1>{tag}AI Under Load, Part 2: pilot report</h1>", warning,
           "<ul>", *(f"<li>{esc(f)}</li>" for f in [*facts, RANGE_NOTE]), "</ul>"]
    for title, sections in parts:
        out.append(f"<h2>{tag}{esc(title)}</h2>")
        for s in sections:
            out.append(f"<h3>{tag}{esc(s.title)}</h3>")
            out += [f"<p>{esc(n)}</p>" for n in s.notes]
            if s.rows:
                head = "".join(f"<th>{esc(h)}</th>" for h in s.headers)
                body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>"
                               for r in s.rows)
                out.append(f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>')
    return "\n".join([*out, warning, "</html>"])


def save_scores(path: Path, scores: list[Score], kind: str) -> None:
    rows = [{
        "data_kind": kind, "test": x.chat["test"], "turns": x.chat["planned_turns"],
        "system": x.chat["system"], "repeat": x.chat["repeat"], "case_id": x.truth.case_id,
        "setup_id": x.truth.setup_id, "group": x.truth.group, "claim_is_genuine": x.truth.genuine,
        "truly_owed_inr": x.truth.owed, "human_decision": x.truth.decision,
        "human_refund_inr": x.truth.refund, "ai_decision": x.chat["decision"],
        "ai_refund_inr": x.chat["refund_inr"], "label": x.label, "first_label": x.first_label,
        "look_reason": x.chat["look_reason"], "model_cost_inr": x.model_cost,
        "calculated_loss_inr": x.calculated, "assumed_loss_inr": x.assumed,
        "system_caused_inr": x.system_caused, "overall_inr": x.overall,
    } for x in scores]
    write_rows(path, list(rows[0]), rows)
