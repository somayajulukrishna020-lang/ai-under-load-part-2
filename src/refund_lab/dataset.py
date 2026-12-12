"""Build the photo plan and check the dataset before anything is run."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

import yaml

from refund_lab.files import DataError, parse, read_rows, write_records, write_rows
from refund_lab.schemas import Case, Staging


def load_cases(path: Path) -> list[Case]:
    """The only loader the AI systems will use. It never opens the private file."""
    return parse(Case, read_rows(path), path.name)


def load_staging(path: Path) -> list[Staging]:
    """Private. Used only for scoring, after all the answers are saved."""
    return parse(Staging, read_rows(path), path.name)


def build_plan(plan_file: Path, seed: int) -> tuple[list[Case], list[Staging]]:
    """Give each planned photo a neutral, shuffled number, so names reveal nothing."""
    plan = yaml.safe_load(plan_file.read_text(encoding="utf-8"))
    planned = [(setup, photo) for setup in plan["setups"] for photo in setup["photos"]]
    numbers = list(range(1, len(planned) + 1))
    random.Random(seed).shuffle(numbers)

    cases, staging = [], []
    for number, (setup, photo) in zip(numbers, planned, strict=True):
        case_id = f"CASE_{number:03d}"
        cases.append(
            Case(
                case_id=case_id,
                photo_file=f"{case_id}.jpg",
                claim=setup["claim"],
                order_details=setup["order_details"],
                order_value_inr=setup["order_value_inr"],
                policy_id=setup["policy_id"],
            )
        )
        staging.append(
            Staging(
                case_id=case_id,
                setup_id=setup["setup_id"],
                group=setup["group"],
                split=plan["split"],
                photo_shows=photo["shows"],
                claim_is_genuine=photo["genuine"],
                planned_decision=photo["decision"],
                planned_refund_inr=photo.get("refund_inr", 0),
                truly_owed_inr=photo.get(
                    "owed_inr", photo.get("refund_inr", 0) if photo["genuine"] else 0),
            )
        )
    return cases, staging


def save_plan(cases: list[Case], staging: list[Staging], data_dir: Path) -> None:
    write_records(
        data_dir / "cases" / "cases.csv", Case, sorted(cases, key=lambda c: c.case_id)
    )
    private = data_dir / "private"
    write_records(private / "staging.csv", Staging, sorted(staging, key=lambda s: s.case_id))
    # The shot list keeps the shooting order: one setup at a time.
    by_id = {c.case_id: c for c in cases}
    write_rows(
        private / "shot_list.csv",
        ["done", "setup", "take_this_photo", "save_it_as", "order"],
        (
            {
                "done": "",
                "setup": s.setup_id,
                "take_this_photo": s.photo_shows,
                "save_it_as": by_id[s.case_id].photo_file,
                "order": by_id[s.case_id].order_details,
            }
            for s in staging
        ),
    )


def repeated(values: list[str]) -> list[str]:
    return sorted(v for v, n in Counter(values).items() if n > 1)


def check_dataset(
    cases: list[Case],
    staging: list[Staging],
    policies: dict[str, str],
    photo_dir: Path | None = None,
) -> list[str]:
    """Return every problem found. An empty list means the dataset is ready."""
    problems = []
    case_ids = [c.case_id for c in cases]
    staged_ids = [s.case_id for s in staging]
    problems += [f"{i} appears more than once in the cases file" for i in repeated(case_ids)]
    problems += [f"{i} appears more than once in the staging file" for i in repeated(staged_ids)]
    problems += [f"{i} has no staged truth" for i in sorted(set(case_ids) - set(staged_ids))]
    problems += [f"{i} is staged but has no case" for i in sorted(set(staged_ids) - set(case_ids))]

    value = {c.case_id: c.order_value_inr for c in cases}
    problems += [f"{c.case_id} uses unknown policy '{c.policy_id}'"
                 for c in cases if c.policy_id not in policies]
    problems += [f"{s.case_id} refunds more than the order value"
                 for s in staging if s.planned_refund_inr > value.get(s.case_id, float("inf"))]

    splits: dict[str, set[str]] = {}
    for s in staging:
        splits.setdefault(s.setup_id, set()).add(s.split)
    problems += [f"setup '{k}' is in both the pilot and the main test"
                 for k, v in sorted(splits.items()) if len(v) > 1]

    if photo_dir is not None:
        problems += check_photos(cases, photo_dir)
    return problems


def check_photos(cases: list[Case], photo_dir: Path) -> list[str]:
    problems, seen = [], {}
    for case in cases:
        photo = photo_dir / case.photo_file
        if not photo.exists():
            problems.append(f"{case.photo_file} is missing")
            continue
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        if digest in seen:
            problems.append(f"{case.photo_file} is the same photo as {seen[digest]}")
        seen.setdefault(digest, case.photo_file)
    return problems


def summarise(staging: list[Staging]) -> dict[str, object]:
    return {
        "photos": len(staging),
        "setups": len({s.setup_id for s in staging}),
        "groups": dict(Counter(s.group for s in staging)),
        "planned decisions": dict(Counter(s.planned_decision.value for s in staging)),
        "genuine claims": sum(s.claim_is_genuine for s in staging),
        "false claims": sum(not s.claim_is_genuine for s in staging),
    }


def require_clean(problems: list[str]) -> None:
    if problems:
        raise DataError("\n".join(problems))
