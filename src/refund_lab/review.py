"""Two forms for people: checking the written notes, and finding the cause of wrong decisions."""

from __future__ import annotations

import json
import random
from enum import StrEnum
from pathlib import Path

from pydantic import Field, model_validator

from refund_lab.files import DataError, parse, read_rows, write_rows
from refund_lab.schemas import Case, Record
from refund_lab.scoring import Score
from refund_lab.store import Store


class Kept(StrEnum):
    """What happened to the deciding fact between the photo and the notes."""

    KEPT = "kept"
    LEFT_OUT = "left_out"
    WRONG = "wrong"
    INVENTED = "invented"
    TOO_CONFIDENT = "too_confident"
    IMPOSSIBLE = "impossible"  # the photo itself doesn't show it


class Cause(StrEnum):
    EVIDENCE = "evidence"
    REASONING = "reasoning_or_policy"
    UNSTABLE = "unstable"
    MIXED = "mixed_or_uncertain"


class NotesCheck(Record):
    notes_id: str
    deciding_fact: Kept
    comment: str = ""


class DecisionCheck(Record):
    decision_id: str
    label: str
    reason_ok: str = Field(pattern=r"^(yes|no)$")
    main_cause: Cause | None = None
    other_causes: str = ""

    @model_validator(mode="after")
    def _cause_only_for_mistakes(self) -> DecisionCheck:
        if (self.label == "right") != (self.main_cause is None):
            raise ValueError("give a main_cause for every wrong decision, and only for those")
        return self


def written_notes(store: Store, run: str) -> list[dict[str, str]]:
    """Every different summary or fact record, and the systems that used it."""
    rows = store.rows(
        "SELECT a.call_key, a.response, c.case_id, GROUP_CONCAT(DISTINCT c.system) AS systems"
        " FROM attempts a JOIN chat_calls cc ON cc.run = a.run AND cc.call_key = a.call_key"
        " JOIN chats c ON c.run = cc.run AND c.chat = cc.chat"
        " WHERE a.run = ? AND a.status = 'ok' AND a.step LIKE 'write_%' AND c.repeat = 1"
        " GROUP BY a.call_key ORDER BY a.call_key", run)
    kinds = ("B-short-no-claim", "B-long-no-claim", "D", "short", "long")
    return [{"call_key": r["call_key"], "case_id": r["case_id"], "notes": r["response"],
             "kind": next(k for k in kinds if k in r["systems"])} for r in rows]


def make_notes_form(store: Store, run: str, cases: list[Case], policies: dict[str, str],
                    folder: Path, seed: int) -> Path:
    """The checker sees the photo, the claim, the policy and the notes. No decision is shown."""
    notes = written_notes(store, run)
    random.Random(seed).shuffle(notes)
    by_id = {c.case_id: c for c in cases}
    form, key = [], {}
    for n, item in enumerate(notes, 1):
        case = by_id[item["case_id"]]
        notes_id = f"N{n:03d}"
        key[notes_id] = {"kind": item["kind"], "case_id": item["case_id"]}
        form.append({"notes_id": notes_id, "photo_file": case.photo_file, "claim": case.claim,
                     "policy": policies[case.policy_id], "notes": item["notes"],
                     "deciding_fact": "", "comment": ""})
    path = folder / f"{store.kind}_{run}_notes_form.csv"
    _refuse_overwrite(path)
    write_rows(path, list(form[0]) if form else ["notes_id"], form)
    path.with_name(f"{store.kind}_{run}_notes_key.json").write_text(
        json.dumps(key, indent=1), encoding="utf-8")
    return path


def primary_decisions(scores: list[Score]) -> list[Score]:
    """One row for each different final decision. Shared decisions are checked once."""
    seen: dict[str, Score] = {}
    for s in sorted(scores, key=lambda s: s.chat["chat"]):
        if s.chat["decision"] is not None:
            seen.setdefault(s.chat["last_call"], s)
    return list(seen.values())


def make_decisions_form(scores: list[Score], kind: str, run: str, folder: Path) -> Path:
    path = folder / f"{kind}_{run}_decisions_form.csv"
    _refuse_overwrite(path)
    rows = [{
        "decision_id": s.chat["last_call"][:16], "case_id": s.truth.case_id,
        "system": s.chat["system"], "human_decision": s.truth.decision,
        "human_refund": s.truth.refund, "ai_decision": s.chat["decision"],
        "ai_refund": s.chat["refund_inr"], "ai_reason": s.chat["reason"], "label": s.label,
        "reason_ok": "", "main_cause": "", "other_causes": "",
    } for s in primary_decisions(scores)]
    write_rows(path, list(rows[0]) if rows else ["decision_id"], rows)
    return path


def _refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise DataError(f"{path} already exists. Move it first, so no answers are lost.")


def _read(path: Path, model: type[Record], id_name: str, expected: set[str]) -> list | None:
    """None if the form was never made or is still blank. Stops if it is only half filled."""
    if not path.exists():
        return None
    answer = "deciding_fact" if model is NotesCheck else "reason_ok"
    rows = read_rows(path)
    filled = [r for r in rows if (r.get(answer) or "").strip()]
    if not filled:
        return None
    ids = [r[id_name] for r in filled]
    if set(ids) != expected or len(ids) != len(expected):
        raise DataError(f"{path.name}: {len(expected - set(ids))} rows aren't filled in, "
                        "or some rows are repeated or don't belong")
    answers = [{k: r[k] for k in model.model_fields if (r.get(k) or "").strip()} for r in filled]
    return parse(model, answers, path.name)


def read_notes_form(folder: Path, kind: str, run: str) -> dict[str, dict[str, Kept]] | None:
    """For each kind of notes, what happened to the deciding fact in each case."""
    key_file = folder / f"{kind}_{run}_notes_key.json"
    if not key_file.exists():
        return None
    key = json.loads(key_file.read_text(encoding="utf-8"))
    checks = _read(folder / f"{kind}_{run}_notes_form.csv", NotesCheck, "notes_id", set(key))
    if checks is None:
        return None
    result: dict[str, dict[str, Kept]] = {}
    for check in checks:
        info = key[check.notes_id]
        result.setdefault(info["kind"], {})[info["case_id"]] = check.deciding_fact
    return result


def read_decisions_form(
    folder: Path, kind: str, run: str, scores: list[Score]
) -> dict[str, DecisionCheck] | None:
    labels = {s.chat["last_call"][:16]: s.label for s in primary_decisions(scores)}
    checks = _read(folder / f"{kind}_{run}_decisions_form.csv", DecisionCheck, "decision_id",
                   set(labels))
    if checks is None:
        return None
    if any(labels[c.decision_id] != c.label for c in checks):
        raise DataError("The labels in the decisions form no longer match the scores. "
                        "Make a new form.")
    return {c.decision_id: c for c in checks}


def choose_length(notes: dict[str, dict[str, Kept]]) -> str:
    """Short only if it keeps the deciding fact in at most one case fewer than long."""
    kept = {k: sum(v is Kept.KEPT for v in notes.get(k, {}).values()) for k in ("short", "long")}
    return "short" if kept["short"] >= kept["long"] - 1 else "long"
