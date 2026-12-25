"""Label the photos with a Google Form instead of Excel files.

``build_script`` writes a small Google Apps Script that makes the form in the author's own account.
``read_votes`` reads the answers Google gives back, and ``settle`` turns them into final answers.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from refund_lab.config import ROOT
from refund_lab.files import DataError, read_rows
from refund_lab.schemas import Case, Decision, Reference

FOLDER = "refund-photos"
VOTERS = ["A", "B", "C", "D", "E"]
TIE_BREAKER = "F"
FEWEST_VOTERS = 3
LETTER_QUESTION = "Which letter did Sri Krishna give you?"
DECISIONS = {
    "Pay the full refund": Decision.FULL,
    "Reject the claim": Decision.REJECT,
    "Ask the customer for more evidence": Decision.ASK,
}
SURENESS = ["High", "Medium", "Low"]
PART_REFUND_POLICIES = {"pieces", "upgrade"}  # These need an amount, which this form doesn't ask.
INSTRUCTIONS = """Thank you for helping. You will see 20 photos sent with refund claims. For each \
one, choose what the policy says to do. The photos were set up for a study, so no real customer is \
involved.

1. Read the claim, the order and the policy on each page.
2. Look closely at the photo. Open it at full size if you need to zoom in.
3. Decide using only the photo and the policy, not what you would do yourself.

Please work alone. Don't use ChatGPT, Gemini or any other AI, don't discuss the photos with \
anyone, and don't ask Sri Krishna for the right answer. If you aren't sure, choose the \
answer that fits best and say your sureness is low. That is useful too.

Please finish in one go. Your name isn't collected."""


def decision_question(case_id: str) -> str:
    return f"{case_id}: What does the policy say to do?"


def sureness_question(case_id: str) -> str:
    return f"{case_id}: How sure are you?"


def build_script(cases: list[Case], order: list[str], policies: dict[str, str]) -> str:
    """The script holds the public information only."""
    if needs_amount := [c.case_id for c in cases if c.policy_id in PART_REFUND_POLICIES]:
        raise DataError(f"These cases can end in a part refund, which this form can't ask about: "
                        f"{', '.join(needs_amount)}. Use make-form instead.")
    by_id = {c.case_id: c for c in cases}
    study = {
        "title": "Photo refund study",
        "folder": FOLDER,
        "instructions": INSTRUCTIONS.replace("20 photos", f"{len(cases)} photos"),
        "letterQuestion": LETTER_QUESTION,
        "letters": [*VOTERS, TIE_BREAKER],
        "decisions": list(DECISIONS),
        "sureness": SURENESS,
        "cases": [{
            "id": i,
            "photo": by_id[i].photo_file,
            "claim": by_id[i].claim,
            "order": by_id[i].order_details,
            "policy": policies[by_id[i].policy_id],
            "decisionQuestion": decision_question(i),
            "surenessQuestion": sureness_question(i),
        } for i in order],
    }
    template = (ROOT / "configs" / "google_form.js").read_text(encoding="utf-8")
    return template.replace("__STUDY__", json.dumps(study, indent=2))


def save_download(download: Path, copy: Path) -> None:
    """Keep an exact copy of the answers. Google puts the CSV file inside a zip."""
    if not download.exists():
        raise DataError(f"File not found: {download}")
    content = download.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise DataError(f"{download.name} should hold exactly one CSV file")
            content = z.read(names[0])
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(content)


def read_votes(path: Path, cases: list[Case]) -> tuple[dict[str, dict[str, Decision]], Counter]:
    """Returns each letter's decisions, and how many answers had each level of sureness."""
    votes: dict[str, dict[str, Decision]] = {}
    sureness: Counter = Counter()
    problems = []
    for number, row in enumerate(read_rows(path), start=2):
        letter = (row.get(LETTER_QUESTION) or "").strip()
        if letter not in (*VOTERS, TIE_BREAKER):
            problems.append(f"{path.name}, row {number}: the letter is missing or unknown")
            continue
        if letter in votes:
            problems.append(f"{path.name}: letter {letter} answered twice. Ask who used the wrong "
                            "letter, or delete the extra response in Google Forms")
            continue
        votes[letter] = {}
        for case in cases:
            decision = (row.get(decision_question(case.case_id)) or "").strip()
            if decision in DECISIONS:
                votes[letter][case.case_id] = DECISIONS[decision]
                sureness[(row.get(sureness_question(case.case_id)) or "missing").strip()] += 1
            else:
                problems.append(f"{path.name}: letter {letter} has no usable answer for "
                                f"{case.case_id}")
    if problems:
        raise DataError("\n".join(problems))
    voters = sorted(set(votes) - {TIE_BREAKER})
    if len(voters) < FEWEST_VOTERS:
        raise DataError(f"Only {len(voters)} of the friends A to E have answered. "
                        f"At least {FEWEST_VOTERS} are needed.")
    return votes, sureness


def count_votes(votes: dict[str, dict[str, Decision]], case_id: str) -> Counter:
    return Counter(v[case_id] for letter, v in votes.items() if letter != TIE_BREAKER)


def leaders(counts: Counter) -> list[Decision]:
    most = max(counts.values())
    return [d for d, n in counts.items() if n == most]


def settle(cases: list[Case], votes: dict[str, dict[str, Decision]]) -> list[Reference]:
    """The decision with the most votes wins. F's answer is used only where the vote is tied."""
    final, stuck = [], []
    for case in cases:
        counts = count_votes(votes, case.case_id)
        top = leaders(counts)
        how = "agreement" if len(counts) == 1 else "majority"
        choice = top[0]
        if len(top) > 1:
            how = "tie_breaker"
            if TIE_BREAKER not in votes:
                stuck.append(case.case_id)
                continue
            choice = votes[TIE_BREAKER][case.case_id]
        final.append(Reference(
            case_id=case.case_id, decision=choice, settled_by=how,
            refund_inr=case.order_value_inr if choice is Decision.FULL else 0,
        ))
    if stuck:
        raise DataError(f"The vote is tied for {', '.join(stuck)}. Ask one more friend to fill in "
                        f"the same form with the letter {TIE_BREAKER}, then import again.")
    return final


def agreement(counts: list[Counter]) -> tuple[float, float | None]:
    """How often two friends agree, and Fleiss' kappa, which removes agreement by chance.

    Kappa is None if everyone gave one single answer for every case.
    """
    n = counts[0].total()
    seen = sum((sum(k * k for k in c.values()) - n) / (n * (n - 1)) for c in counts) / len(counts)
    total = sum(counts, Counter())
    chance = sum((k / total.total()) ** 2 for k in total.values())
    return seen, None if chance == 1 else (seen - chance) / (1 - chance)
