"""The locks on paid calls. Every one must be open, and all of them start closed."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from refund_lab import freeze
from refund_lab.config import ROOT, Experiment
from refund_lab.files import DataError
from refund_lab.model import Model
from refund_lab.schemas import Case
from refund_lab.store import now

KEY_NAME = "REFUND_LAB_GEMINI_KEY"


@dataclass(frozen=True)
class Lock:
    name: str
    is_open: bool
    how_to_open: str


def find_key(root: Path = ROOT) -> str | None:
    """From the computer's settings, or from the .env file that Git ignores."""
    if os.environ.get(KEY_NAME):
        return os.environ[KEY_NAME]
    env = root / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == KEY_NAME and value.strip():
                return value.strip().strip("\"'")
    return None


def locks(
    e: Experiment, cases: list[Case], photos: Path, root: Path = ROOT, trial: bool = False
) -> list[Lock]:
    name = "trial_limit_inr" if trial else "limit_inr"
    missing = sum(not (photos / c.photo_file).exists() for c in cases)
    return [
        Lock("Paid calls are allowed", e.spending.paid_calls_allowed,
             "set spending.paid_calls_allowed to true in configs/experiment.yaml"),
        Lock("There is a spending limit", getattr(e.spending, name) > 0,
             f"set spending.{name} in configs/experiment.yaml"),
        Lock("The scoring rules are frozen and unchanged",
             freeze.status(now(), root / "configs" / "frozen_rules.json", root)[0],
             "run freeze-rules"),
        Lock("All photos are prepared", missing == 0,
             f"{missing} are missing from data/photos_ready. Run prepare-photos"),
        Lock("There is an API key", find_key(root) is not None,
             f"write {KEY_NAME}=your-key in a file called .env. Never share or commit it"),
    ]


def require_open(found: list[Lock]) -> None:
    closed = [lock for lock in found if not lock.is_open]
    if closed:
        raise DataError("Paid calls are blocked:\n" + "\n".join(
            f"- {lock.name}: no. To change it, {lock.how_to_open}." for lock in closed))


def require_yes(e: Experiment, chats: int, trial: bool = False, ask=input) -> None:
    """The last lock. A person must type the amount, for every run."""
    limit = e.spending.trial_limit_inr if trial else e.spending.limit_inr
    phrase = f"{'TRIAL' if trial else 'SPEND'} {limit:g}"
    print(f"This sends real calls to {e.model.name} for up to {chats} chats.")
    print(f"It stops before the total passes ₹{limit:g}, taxes not included.")
    if ask(f"Type {phrase} to start: ").strip() != phrase:
        raise DataError("Not started. Nothing was sent.")


def open_model(e: Experiment) -> Model:
    try:
        from refund_lab.gemini import GeminiModel  # loaded only for a real run
    except ImportError as exc:
        raise DataError("Install Google's library first: pip install -e \".[live]\"") from exc
    return GeminiModel(find_key(), e.model.timeout_seconds)
