"""Human labelling: blind forms, comparison, tie-breaking and the final reference answers."""

from __future__ import annotations

import random
from pathlib import Path

from refund_lab.files import DataError, parse, read_rows, write_rows
from refund_lab.schemas import Case, Label, Reference

SHOWN = ["case_id", "photo_file", "claim", "order_details", "order_value_inr", "policy"]
ANSWERS = ["evidence", "decision", "refund_inr", "reason", "sureness"]


def spread_out(case_ids: list[str], setup_of: dict[str, str], seed: int) -> list[str]:
    """Shuffle, but never show two photos of the same setup one after the other."""
    rng = random.Random(seed)
    for _ in range(1000):
        left, order = case_ids.copy(), []
        while left:
            last = setup_of[order[-1]] if order else None
            choices = [c for c in left if setup_of[c] != last]
            if not choices:
                break
            # Setups with many photos left are more likely to be picked, so none pile up at the end.
            weights = [sum(setup_of[x] == setup_of[c] for x in left) for c in choices]
            pick = rng.choices(choices, weights)[0]
            left.remove(pick)
            order.append(pick)
        if not left:
            return order
    raise DataError("Can't keep photos of the same setup apart. Too many come from one setup.")


def write_form(path: Path, cases: list[Case], order: list[str], policies: dict[str, str]) -> None:
    """Write a form with the public information and empty answer columns. Nothing else."""
    if path.exists():
        raise DataError(f"{path} already exists. Move it first, so no answers are lost.")
    by_id = {c.case_id: c for c in cases}
    rows = []
    for case_id in order:
        case = by_id[case_id]
        rows.append({
            **{k: getattr(case, k) for k in SHOWN if k != "policy"},
            "policy": policies[case.policy_id],
            **dict.fromkeys(ANSWERS, ""),
        })
    write_rows(path, SHOWN + ANSWERS, rows)


def read_form(path: Path, cases: list[Case], expected: set[str]) -> dict[str, Label]:
    """Check a returned form and list every mistake in plain words."""
    rows = read_rows(path)
    answers = []
    for row in rows:
        answer = {k: (row.get(k) or "").strip() for k in ["case_id", *ANSWERS]}
        for k in ("evidence", "decision", "sureness"):
            answer[k] = answer[k].lower().replace(" ", "_")
        answers.append(answer)
    labels = parse(Label, answers, path.name)

    ids = [label.case_id for label in labels]
    value = {c.case_id: c.order_value_inr for c in cases}
    problems = [f"{path.name}: {i} is missing" for i in sorted(expected - set(ids))]
    problems += [f"{path.name}: {i} shouldn't be here" for i in sorted(set(ids) - expected)]
    problems += [f"{path.name}: {i} appears twice" for i in sorted({i for i in ids
                                                                   if ids.count(i) > 1})]
    for label in labels:
        limit = value.get(label.case_id)
        if limit is None:
            continue
        if label.refund_inr > limit:
            problems.append(f"{path.name}: {label.case_id} refunds more than the order value")
        if label.decision == "full" and label.refund_inr != limit:
            problems.append(f"{path.name}: {label.case_id} says 'full', "
                            f"so the refund must be {limit:g}")
        if label.decision == "part" and label.refund_inr == limit:
            problems.append(f"{path.name}: {label.case_id} refunds everything, so use 'full'")
    if problems:
        raise DataError("\n".join(problems))
    return {label.case_id: label for label in labels}


def same_answer(a: Label, b: Label) -> bool:
    return (a.evidence, a.decision, a.refund_inr) == (b.evidence, b.decision, b.refund_inr)


def disagreements(a: dict[str, Label], b: dict[str, Label]) -> list[str]:
    return sorted(i for i in a if not same_answer(a[i], b[i]))


def percent_agreement(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal, non-empty lists")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohens_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement after removing what two people would reach by chance.

    1 is perfect, 0 is no better than chance. If both people gave one single answer for every
    case, chance agreement is already 100% and kappa can't be calculated, so this returns None.
    """
    seen = percent_agreement(a, b)
    n = len(a)
    chance = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return None if chance == 1 else (seen - chance) / (1 - chance)


def agreement_report(a: dict[str, Label], b: dict[str, Label]) -> dict[str, float | int | None]:
    ids = sorted(a)
    report: dict[str, float | int | None] = {"cases": len(ids)}
    for field in ("evidence", "decision"):
        left = [str(getattr(a[i], field)) for i in ids]
        right = [str(getattr(b[i], field)) for i in ids]
        report[f"{field}_agreement"] = percent_agreement(left, right)
        report[f"{field}_kappa"] = cohens_kappa(left, right)
    report["for_tie_breaker"] = len(disagreements(a, b))
    return report


def settle(
    a: dict[str, Label], b: dict[str, Label], tie_breaker: dict[str, Label]
) -> list[Reference]:
    """Use the shared answer. Where A and B differ, use the tie-breaker's answer."""
    split = disagreements(a, b)
    if set(split) != set(tie_breaker):
        raise DataError("The tie-breaker must answer exactly the cases where A and B disagree.")
    final = []
    for case_id in sorted(a):
        settled = case_id in tie_breaker
        label = tie_breaker[case_id] if settled else a[case_id]
        final.append(Reference(
            case_id=case_id,
            decision=label.decision,
            refund_inr=label.refund_inr,
            settled_by="tie_breaker" if settled else "agreement",
        ))
    return final
