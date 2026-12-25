"""Uncertainty. Photos from one setup are related, so whole setups are resampled together."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Range:
    """A measured value, its 95% range, and a one-sided upper bound for the limits."""

    value: float
    low: float
    high: float
    upper: float
    cases: int
    setups: int


def bootstrap(
    values: Sequence[float], setups: Sequence[str], samples: int, seed: int,
    one_sided: float = 0.95,
) -> Range | None:
    """Average of ``values`` with a range from resampling whole setups.

    For two systems, pass the difference on each case. That keeps the comparison paired.
    """
    if not values:
        return None
    names = sorted(set(setups))
    where = {name: i for i, name in enumerate(names)}
    group = [where[s] for s in setups]
    total = np.bincount(group, weights=values, minlength=len(names))
    count = np.bincount(group, minlength=len(names))
    # How many times each setup is drawn in each resample.
    draws = np.random.default_rng(seed).multinomial(
        len(names), [1 / len(names)] * len(names), size=samples)
    means = (draws @ total) / (draws @ count)
    low, high, upper = np.quantile(means, [0.025, 0.975, one_sided])
    return Range(float(np.mean(values)), float(low), float(high), float(upper),
                 len(values), len(names))


def exact_upper(events: int, n: int, one_sided: float = 0.95) -> float:
    """Clopper-Pearson upper bound: the highest true rate that could still give so few events.

    With 0 events in 150 this is 1.98%. A bootstrap would wrongly say 0%.
    """
    if n == 0 or events >= n:
        return 1.0
    low, high = events / n, 1.0
    for _ in range(60):
        p = (low + high) / 2
        chance = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(events + 1))
        low, high = (p, high) if chance > 1 - one_sided else (low, p)
    return high


def mcnemar(only_first_right: int, only_second_right: int) -> float:
    """Exact McNemar p-value. It looks only at cases where exactly one system was right."""
    n = only_first_right + only_second_right
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_first_right, only_second_right) + 1))
    return min(1.0, 2 * tail / 2**n)


def one_per_setup(case_ids: Sequence[str], setup_of: dict[str, str], seed: int) -> list[str]:
    """One case from each setup, picked by a code that knows nothing about the results."""
    def code(case_id: str) -> str:
        return hashlib.sha256(f"{seed} {case_id}".encode()).hexdigest()

    picked: dict[str, str] = {}
    for case_id in sorted(case_ids, key=code):
        picked.setdefault(setup_of[case_id], case_id)
    return sorted(picked.values())


def verdict(measured: float, upper_bounds: Sequence[float], limit: float) -> str:
    """Fail, Pass or Inconclusive, as the design defines them."""
    if measured > limit + 1e-12:
        return "Fail"
    return "Pass" if max(upper_bounds) <= limit + 1e-12 else "Inconclusive"


def setups_needed(limit: float, events: int = 0, one_sided: float = 0.95) -> int:
    """How many independent setups before this many events can still pass the exact check."""
    n = events + 1
    while exact_upper(events, n, one_sided) > limit:
        n += 1
    return n


def coverage(sizes: Sequence[int], runs: int, seed: int, true_rate: float = 0.7,
             likeness: float = 0.3) -> float:
    """How often the nominal 95% range holds the true value, on invented data.

    ``sizes`` is the number of photos in each setup, and ``likeness`` is how strongly photos of one
    setup succeed or fail together (their correlation).
    """
    rng = np.random.default_rng(seed)
    spread = 1 / likeness - 1
    setups = [str(i) for i, size in enumerate(sizes) for _ in range(size)]
    held = 0
    for run in range(runs):
        chance = rng.beta(true_rate * spread, (1 - true_rate) * spread, size=len(sizes))
        values = (rng.random(len(setups)) < np.repeat(chance, sizes)).astype(float)
        r = bootstrap(values.tolist(), setups, 1000, seed=run)
        held += r.low <= true_rate <= r.high
    return held / runs
