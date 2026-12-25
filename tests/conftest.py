"""A tiny made-up dataset. The labels here are invented for testing and are not results."""

import socket

import pytest

from refund_lab.dataset import build_plan, save_plan

PLAN = """
split: pilot
setups:
  - setup_id: seal-x
    group: family
    policy_id: seal
    claim: The seal was torn.
    order_details: 1 meal
    order_value_inr: 400
    photos:
      - {shows: SECRET torn, genuine: true, decision: full, refund_inr: 400}
      - {shows: SECRET intact, genuine: false, decision: reject}
  - setup_id: pieces-x
    group: family
    policy_id: pieces
    claim: One is missing.
    order_details: 6 pieces
    order_value_inr: 120
    photos:
      - {shows: SECRET five, genuine: true, decision: part, refund_inr: 20}
      - {shows: SECRET blurred, genuine: true, decision: ask, owed_inr: 20}
"""


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test can reach the internet, whatever it calls."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    (folder / "private").mkdir(parents=True)
    plan = folder / "private" / "pilot_plan.yaml"
    plan.write_text(PLAN, encoding="utf-8")
    save_plan(*build_plan(plan, seed=7), folder)
    return folder


@pytest.fixture
def cases(data):
    from refund_lab.dataset import load_cases

    return load_cases(data / "cases" / "cases.csv")


@pytest.fixture
def staging(data):
    from refund_lab.dataset import load_staging

    return load_staging(data / "private" / "staging.csv")


@pytest.fixture
def lab(cases, tmp_path):
    """Everything needed to run chats offline against a scripted model."""
    from refund_lab.costs import PriceBook
    from refund_lab.model import pretend_photos
    from refund_lab.runner import PlannedChat, Setup, run_all
    from refund_lab.store import Store

    class Lab:
        def __init__(self):
            self.setup = Setup.load(cases, pretend_photos(cases))
            self.prices = PriceBook.load(85)
            self.path = tmp_path / "mock.db"
            self.store = Store(self.path, "mock")
            self.waits = []

        def plan(self, *systems, test="fixed", turns=1, case=0):
            return [PlannedChat(test, cases[case].case_id, s, turns) for s in systems]

        def run(self, model, plan, limit=1_000, run="r"):
            return run_all(self.setup, plan, model, self.store, run, self.prices, limit,
                           self.waits.append)

        def chats(self):
            return {r["system"]: r for r in self.store.rows("SELECT * FROM chats")}

        def restart(self):
            self.store.close()
            self.store = Store(self.path, "mock")

    made = Lab()
    yield made
    made.store.close()
