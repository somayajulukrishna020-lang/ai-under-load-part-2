"""Plan the chats, run them in a shuffled order, and pick up where an earlier run stopped."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from refund_lab import __version__
from refund_lab.caller import Caller, ServiceDown
from refund_lab.config import (
    ChatScript,
    Experiment,
    load_chat_script,
    load_experiment,
    load_policies,
    load_prompts,
)
from refund_lab.costs import PriceBook
from refund_lab.files import DataError, write_rows
from refund_lab.model import Model, Photo, ServiceRefused
from refund_lab.schemas import Case
from refund_lab.store import SpendingLimitReached, Store
from refund_lab.systems import ALL_SYSTEMS, NO_CLAIM_SYSTEMS, SYSTEMS, Chat

GIVE_UP_AFTER = 3  # chats in a row that failed because the service was down


@dataclass(frozen=True)
class PlannedChat:
    test: str  # "fixed" or "natural". Their results are never mixed.
    case_id: str
    system: str
    turns: int
    repeat: int = 1

    @property
    def name(self) -> str:
        return f"{self.test}/{self.case_id}/{self.system}/{self.turns}/{self.repeat}"


@dataclass(frozen=True)
class Setup:
    """Everything that can change an answer."""

    experiment: Experiment
    prompts: dict[str, str]
    policies: dict[str, str]
    script: ChatScript
    cases: list[Case]
    photos: dict[str, Photo]

    @classmethod
    def load(cls, cases: list[Case], photos: dict[str, Photo]) -> Setup:
        setup = cls(load_experiment(), load_prompts(), load_policies(), load_chat_script(),
                    cases, photos)
        setup.check()
        return setup

    def check(self) -> None:
        c = self.experiment.conversation
        longest = max([*c.main_turns, *c.extra_turns])
        s = self.script
        if min(len(s.agent_lines), len(s.customer_lines)) < longest - 1:
            raise DataError(f"chat_script.yaml needs {longest - 1} lines for each side")
        if len(s.natural_customer_lines) < c.natural_stop_max_turns - 1:
            raise DataError("chat_script.yaml needs more natural_customer_lines")

    def as_json(self) -> str:
        """The frozen settings. Spending is left out, so the limit can be raised mid-run."""
        return json.dumps({
            "code_version": __version__,
            "experiment": self.experiment.model_dump(mode="json", exclude={"spending"}),
            "prompts": self.prompts,
            "policies": self.policies,
            "script": self.script.model_dump(),
            "cases": [c.model_dump(mode="json") for c in self.cases],
            "photos": {k: p.sha256 for k, p in sorted(self.photos.items())},
        }, sort_keys=True, ensure_ascii=False)


def spread_cases(cases: list[Case], how_many: int, rng: random.Random) -> set[str]:
    """Pick cases for the extra chat lengths, taking turns between the policies."""
    piles: dict[str, list[str]] = {}
    for case in sorted(cases, key=lambda c: c.case_id):
        piles.setdefault(case.policy_id, []).append(case.case_id)
    for pile in piles.values():
        rng.shuffle(pile)
    picked: list[str] = []
    while len(picked) < min(how_many, len(cases)):
        for pile in piles.values():
            if pile and len(picked) < how_many:
                picked.append(pile.pop())
    return set(picked)


def plan_chats(cases: list[Case], experiment: Experiment) -> list[PlannedChat]:
    """The same seed always gives the same plan, so a restart continues the same list."""
    rng = random.Random(experiment.random_seed)
    c = experiment.conversation
    extra = spread_cases(cases, c.extra_turns_case_count, rng)
    again = spread_cases(cases, c.repeat_case_count, rng)
    order = sorted(cases, key=lambda x: x.case_id)
    rng.shuffle(order)
    plan = []
    for case in order:
        turns = c.main_turns + (c.extra_turns if case.case_id in extra else [])
        chats = [PlannedChat("fixed", case.case_id, s, t) for s in SYSTEMS for t in turns]
        if c.no_claim_chats:
            chats += [PlannedChat("fixed", case.case_id, s, 1) for s in NO_CLAIM_SYSTEMS]
        if c.natural_chats:
            chats += [PlannedChat("natural", case.case_id, s, c.natural_stop_max_turns)
                      for s in SYSTEMS]
        if case.case_id in again:
            chats += [PlannedChat("fixed", case.case_id, s, max(c.main_turns), n)
                      for s in SYSTEMS for n in range(2, c.repeat_times + 1)]
        rng.shuffle(chats)
        plan += chats
    return plan


def run_all(
    setup: Setup, plan: list[PlannedChat], model: Model, store: Store, run: str,
    prices: PriceBook, limit_inr: float, sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Run every unfinished chat. Returns 'finished', or why it stopped."""
    settings = setup.as_json()
    store.open_run(run, hashlib.sha256(settings.encode()).hexdigest(), settings)
    done = store.finished_chats(run)
    caller = Caller(model, store, run, setup.experiment, prices, limit_inr, sleep)
    cases = {c.case_id: c for c in setup.cases}
    left_over = down_in_a_row = 0
    for item in plan:
        if item.name in done:
            continue
        chat = Chat(caller, setup.experiment, setup.prompts, setup.policies, setup.script,
                    cases[item.case_id], setup.photos[item.case_id],
                    ALL_SYSTEMS[item.system], item.repeat)
        try:
            result = (chat.run_fixed(item.turns) if item.test == "fixed"
                      else chat.run_natural(item.turns))
        except SpendingLimitReached as exc:
            return f"stopped by the spending limit: {exc}"
        except ServiceRefused as exc:
            return f"stopped because the service refused the call: {exc}"
        except ServiceDown as exc:
            left_over += 1
            down_in_a_row += 1
            if down_in_a_row == GIVE_UP_AFTER:
                return f"stopped because the service keeps failing: {exc}"
            continue
        down_in_a_row = 0
        store.save_chat(run, item.name, {
            "test": item.test, "case_id": item.case_id, "system": item.system,
            "planned_turns": item.turns, "repeat": item.repeat, **result,
        }, chat.calls)
    return f"{left_over} chats left because the service failed" if left_over else "finished"


# What each system would have cost on its own. A shared call counts in full for every chat that
# used it, and so does an unusable answer that was charged. Calls with no answer are left out here
# because their charge is unknown. They still count against the spending limit.
CHAT_COSTS = """
SELECT c.test, c.system, c.planned_turns, c.chat, c.case_id, c.repeat, c.outcome, c.decision,
       c.refund_inr, c.reason, c.turns_used, c.looked_again, c.look_reason, c.first_decision,
       c.first_refund_inr, COUNT(DISTINCT cc.position) AS calls,
       SUM(a.input_tokens) AS input_tokens, SUM(a.cached_tokens) AS cached_tokens,
       SUM(a.photo_tokens) AS photo_tokens, SUM(a.output_tokens) AS output_tokens,
       SUM(a.thinking_tokens) AS thinking_tokens, SUM(a.cost_inr) AS standalone_cost_inr,
       SUM(a.latency_ms) AS latency_ms
FROM chats c
JOIN chat_calls cc ON cc.run = c.run AND cc.chat = c.chat
JOIN attempts a ON a.run = cc.run AND a.call_key = cc.call_key
     AND a.status IN ('ok', 'unusable')
WHERE c.run = ?
GROUP BY c.chat ORDER BY c.test, c.system, c.planned_turns, c.case_id
"""


def totals(store: Store, run: str) -> dict[str, object]:
    a = store.rows(
        "SELECT COUNT(*) AS attempts, COUNT(DISTINCT call_key) AS calls,"
        " SUM(status = 'failed') AS failed, SUM(status = 'unusable') AS unusable,"
        " SUM(status = 'started') AS cut_off, SUM(input_tokens) AS input_tokens,"
        " SUM(cached_tokens) AS cached_tokens, SUM(photo_tokens) AS photo_tokens,"
        " SUM(output_tokens) AS output_tokens, SUM(thinking_tokens) AS thinking_tokens,"
        " SUM(COALESCE(cost_inr, reserved_inr)) AS charged_inr FROM attempts WHERE run = ?", run)[0]
    chats = store.rows(CHAT_COSTS, run)
    return {
        "chats finished": len(chats),
        "calls the systems used": sum(c["calls"] for c in chats),
        **{k.replace("_", " "): a[k] or 0 for k in a.keys()},  # noqa: SIM118 (a Row, not a dict)
        "standalone inr": sum(c["standalone_cost_inr"] for c in chats),
    }


def usage_by_step(store: Store, run: str) -> list:
    """Average tokens and cost of the answered calls, for each kind of call."""
    return store.rows(
        "SELECT step, COUNT(*) AS calls, AVG(input_tokens) AS input, AVG(cached_tokens) AS cached,"
        " AVG(output_tokens) AS output, AVG(thinking_tokens) AS thinking, AVG(cost_inr) AS cost"
        " FROM attempts WHERE run = ? AND status IN ('ok', 'unusable')"
        " GROUP BY step ORDER BY step", run)


def export(store: Store, run: str, folder: Path) -> list[Path]:
    """Write everything to CSV. Every file and row says whether it is mock or live."""
    tables = {
        "chats": store.rows(CHAT_COSTS, run),
        "attempts": store.rows("SELECT * FROM attempts WHERE run = ? ORDER BY id", run),
    }
    paths = []
    for name, rows in tables.items():
        path = folder / f"{store.kind}_{run}_{name}.csv"
        columns = ["data_kind", *(rows[0].keys() if rows else [])]
        write_rows(path, columns, ({"data_kind": store.kind, **dict(r)} for r in rows))
        paths.append(path)
    return paths
