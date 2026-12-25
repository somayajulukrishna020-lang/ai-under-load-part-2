"""Send one call safely: reuse, spending stop, retries, and a record of every attempt."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypeVar

from refund_lab.answers import UnusableAnswer
from refund_lab.config import Experiment
from refund_lab.costs import PriceBook
from refund_lab.model import Model, Request, ServiceError
from refund_lab.store import Store

T = TypeVar("T")


class ServiceDown(Exception):
    """The service failed on every try. The chat stays unfinished and is tried again next time."""


class Caller:
    def __init__(
        self, model: Model, store: Store, run: str, experiment: Experiment, prices: PriceBook,
        limit_inr: float, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model, self._store, self._run = model, store, run
        self._experiment, self._prices = experiment, prices
        self._limit, self._sleep = limit_inr, sleep

    def ask(
        self, request: Request, step: str, scope: str, read: Callable[[str], T]
    ) -> tuple[str, T]:
        """Return the call's key and its checked answer.

        If this exact call was already answered in this run, the saved answer is used and nothing
        is sent. That gives us checkpoints, and it makes B, C1 and C2 share one summary and one
        first decision.
        """
        key = request.key(scope)
        saved = self._store.good_response(self._run, key)
        if saved is not None:
            return key, read(saved)

        retries = self._experiment.retries
        service_failures = 0
        while self._store.unusable_count(self._run, key) < retries.answer_attempts:
            try:
                return key, self._send_once(request, step, key, read)
            except UnusableAnswer:
                continue
            except ServiceError as exc:
                service_failures += 1
                if service_failures >= retries.service_attempts:
                    raise ServiceDown(str(exc)) from exc
                self._sleep(retries.first_wait_seconds * 2 ** (service_failures - 1))
        raise UnusableAnswer(key)

    def _send_once(
        self, request: Request, step: str, key: str, read: Callable[[str], T]
    ) -> T:
        day = datetime.now(UTC).date()
        reserve = self._prices.most_it_can_cost(
            request, self._experiment.model.photo_tokens, day)
        row, attempt = self._store.start_attempt(
            self._run, key, step, request, reserve, self._limit)
        clock = time.perf_counter()

        def taken() -> float:
            return (time.perf_counter() - clock) * 1000

        try:
            response = self._model.send(request, attempt)
        except Exception as exc:
            charged = getattr(exc, "may_be_charged", True)  # an unknown error may cost money
            self._store.finish_attempt(
                row, "failed", taken(), cost=reserve if charged else 0,
                problem=f"{type(exc).__name__}: {exc}", guess=charged)
            raise

        latency = taken()
        cost = self._prices.cost_inr(response.usage, request.model, day)
        try:
            if response.finished != "stop":
                raise UnusableAnswer(f"the answer ended early: {response.finished}")
            answer = read(response.text)
        except UnusableAnswer as exc:
            self._store.finish_attempt(row, "unusable", latency, cost, response, str(exc))
            raise
        self._store.finish_attempt(row, "ok", latency, cost, response)
        return answer
