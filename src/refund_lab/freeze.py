"""Lock the scoring rules with a date, so nobody can quietly change them after seeing results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from refund_lab.config import ROOT
from refund_lab.store import now

RULES = [
    "docs/SCORING-RULES.md", "configs/scoring.yaml", "configs/experiment.yaml",
    "src/refund_lab/scoring.py", "src/refund_lab/stats.py", "src/refund_lab/report.py",
    "src/refund_lab/review.py",
]
FROZEN = ROOT / "configs" / "frozen_rules.json"


def fingerprints(root: Path = ROOT) -> dict[str, str]:
    # read_text turns Windows line endings into plain ones, so Git can't change the fingerprint.
    result = {}
    for name in RULES:
        text = (root / name).read_text(encoding="utf-8")
        if name == "configs/experiment.yaml":
            # Raising the spending limit is allowed. It doesn't change how anything is scored.
            settings = yaml.safe_load(text)
            settings.pop("spending")
            text = json.dumps(settings, sort_keys=True)
        result[name] = hashlib.sha256(text.encode()).hexdigest()
    return result


def history(path: Path = FROZEN) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def freeze(path: Path = FROZEN, root: Path = ROOT) -> dict:
    """Add a new entry. Old ones stay, so every change remains visible."""
    entry = {"frozen_at": now(), "files": fingerprints(root)}
    path.write_text(json.dumps([*history(path), entry], indent=1), encoding="utf-8")
    return entry


def status(run_started: str, path: Path = FROZEN, root: Path = ROOT) -> tuple[bool, str]:
    """(is everything in order, one sentence for the report)"""
    entries = history(path)
    before = [e for e in entries if e["frozen_at"] < run_started]
    if not before:
        return False, "The scoring rules were not frozen before this run started."
    current = fingerprints(root)
    changed = [n for n, h in before[-1]["files"].items() if current.get(n) != h]
    if changed:
        return False, "Changed after the run started: " + ", ".join(changed) + "."
    return True, f"Rules frozen {before[-1]['frozen_at']}, before the run, and unchanged since."
