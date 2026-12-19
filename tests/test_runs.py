import csv
import socket

import pytest
from helpers import USAGE, ScriptedModel, answer, busy, timeout

from refund_lab import runner
from refund_lab.__main__ import main
from refund_lab.config import load_experiment
from refund_lab.dataset import load_cases
from refund_lab.files import DataError
from refund_lab.mock_model import MockModel
from refund_lab.model import Response, load_photos
from refund_lab.store import Store
from refund_lab.systems import NO_CLAIM_SYSTEMS

EVERYTHING = "SELECT * FROM attempts ORDER BY id"


def results(store):
    return {r["chat"]: (r["outcome"], r["decision"], r["refund_inr"], r["look_reason"])
            for r in store.rows("SELECT * FROM chats")}


# ---- Failures and retries ----

def test_failures_are_saved_and_retried_with_longer_waits(lab):
    model = ScriptedModel(decide=[busy(), timeout(), answer()])
    assert lab.run(model, lab.plan("A")) == "finished"
    rows = lab.store.rows(EVERYTHING)
    assert [r["status"] for r in rows] == ["failed", "failed", "ok"]
    assert [r["attempt"] for r in rows] == [1, 2, 3]
    assert lab.waits == [4, 8]
    assert rows[0]["cost_inr"] == 0  # refused before any work, so not charged
    assert rows[1]["cost_inr"] == rows[1]["reserved_inr"] > 0  # might be charged
    assert rows[1]["cost_is_a_guess"] == 1


def test_unusable_answers_are_saved_charged_and_limited(lab):
    model = ScriptedModel(decide="not json")
    lab.run(model, lab.plan("A"))
    rows = lab.store.rows(EVERYTHING)
    assert [(r["status"], r["response"]) for r in rows] == [("unusable", "not json")] * 2
    assert all(r["cost_inr"] > 0 and r["problem"] for r in rows)
    assert lab.chats()["A"]["outcome"] == "unusable_answer"


def test_cut_off_answer_is_not_used(lab):
    short = Response(text="half a summ", usage=USAGE, model_version="x", finished="max_tokens")
    model = ScriptedModel(summary=[short, "a full summary"])
    lab.run(model, lab.plan("B-long"))
    assert lab.store.rows(EVERYTHING)[0]["status"] == "unusable"
    assert "a full summary" in model.requests[-1].messages[0].text


def test_unexpected_crash_is_saved_before_it_stops_the_run(lab):
    with pytest.raises(RuntimeError):
        lab.run(ScriptedModel(decide=RuntimeError("strange")), lab.plan("A"))
    row = lab.store.rows(EVERYTHING)[0]
    assert row["status"] == "failed" and "strange" in row["problem"]


def test_service_down_leaves_the_chat_for_next_time(lab):
    assert "1 chats left" in lab.run(ScriptedModel(decide=busy()), lab.plan("A"))
    assert lab.chats() == {}
    assert lab.run(ScriptedModel(), lab.plan("A")) == "finished"


def test_run_stops_if_the_service_keeps_failing(lab):
    plan = lab.plan("A") + lab.plan("A", case=1) + lab.plan("A", case=2) + lab.plan("A", case=3)
    assert "keeps failing" in lab.run(ScriptedModel(decide=busy()), plan)
    assert len(lab.store.rows(EVERYTHING)) == 3 * load_experiment().retries.service_attempts


# ---- Spending ----

def test_the_stop_comes_before_the_call_and_survives_a_restart(lab):
    plan = lab.plan("A", turns=6)
    model = ScriptedModel()
    assert "spending limit" in lab.run(model, plan, limit=0)
    assert model.requests == []

    lab.run(model, lab.plan("A"))
    spent = lab.store.spent()
    lab.restart()
    assert lab.store.spent() == spent > 0
    # A new run name does not reset the limit.
    assert "spending limit" in lab.run(ScriptedModel(), plan, limit=spent + 0.01, run="another")
    assert lab.store.spent() == spent


def test_spending_never_passes_the_limit(lab):
    plan = runner.plan_chats(lab.setup.cases, lab.setup.experiment)
    model = MockModel(1120, busy=0.1, timeout=0.1, garbled=0.1)
    assert "spending limit" in lab.run(model, plan, limit=8)
    assert 5 < lab.store.spent() <= 8


def test_limit_can_be_raised_to_continue(lab):
    plan = lab.plan("A", "B-short", "D", turns=6)
    assert "spending limit" in lab.run(ScriptedModel(), plan, limit=2)
    done = len(lab.store.rows(EVERYTHING))
    second = ScriptedModel()
    assert lab.run(second, plan, limit=1_000) == "finished"
    assert len(second.requests) == len(lab.store.rows(EVERYTHING)) - done


def test_shared_calls_are_paid_once_but_counted_for_each_system(lab):
    lab.run(ScriptedModel(), lab.plan("B-short", "C1-short"))
    t = runner.totals(lab.store, "r")
    assert (t["calls"], t["calls the systems used"]) == (2, 4)
    assert t["standalone inr"] == pytest.approx(2 * t["charged inr"])


# ---- Resuming ----

def test_power_cut_then_resume_gives_the_same_results(lab, tmp_path):
    plan = runner.plan_chats(lab.setup.cases, lab.setup.experiment)
    whole = Store(tmp_path / "whole.db", "mock")
    runner.run_all(lab.setup, plan, MockModel(1120), whole, "r", lab.prices, 1_000)

    class PowerCut(MockModel):
        sent = 0

        def send(self, request, attempt):
            self.sent += 1
            if self.sent == 40:
                raise KeyboardInterrupt
            return super().send(request, attempt)

    with pytest.raises(KeyboardInterrupt):
        lab.run(PowerCut(1120), plan)
    cut = [r for r in lab.store.rows(EVERYTHING) if r["status"] == "started"]
    assert len(cut) == 1
    lab.restart()
    assert lab.store.spent() >= cut[0]["reserved_inr"]
    assert lab.run(MockModel(1120), plan) == "finished"
    assert results(lab.store) == results(whole)
    ok = "SELECT COUNT(*), COUNT(DISTINCT call_key) FROM attempts WHERE status = 'ok'"
    assert len(set(lab.store.rows(ok)[0])) == 1  # no answered call was ever sent twice
    whole.close()


def test_finished_run_sends_nothing(lab):
    plan = lab.plan("A", "C2-long", "D")
    lab.run(ScriptedModel(), plan)
    again = ScriptedModel()
    assert lab.run(again, plan) == "finished"
    assert again.requests == []


def test_changed_settings_need_a_new_run_name(lab):
    lab.run(ScriptedModel(), lab.plan("A"))
    lab.setup.prompts["decide_now"] += " Be kind."
    with pytest.raises(DataError, match="new run name"):
        lab.run(ScriptedModel(), lab.plan("A"))


# ---- Keeping things apart ----

def test_mock_and_live_files_cannot_be_mixed(lab):
    with pytest.raises(DataError, match="holds mock runs"):
        Store(lab.path, "live")


def test_mock_run_needs_no_network_and_no_private_folder(data, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("tried to use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    for file in (data / "private").iterdir():
        file.unlink()
    runs = tmp_path / "runs"
    assert main(["--data", str(data), "mock-run", "--runs", str(runs)]) == 0
    for file in (runs / "exports").iterdir():
        text = file.read_text(encoding="utf-8-sig")
        assert "SECRET" not in text and "seal-x" not in text
        assert {r["data_kind"] for r in csv.DictReader(text.splitlines())} == {"mock"}


def test_photos_reach_the_request_by_content_not_by_name(cases, tmp_path):
    with pytest.raises(DataError, match="photos are missing"):
        load_photos(cases, tmp_path)
    for case in cases:
        (tmp_path / case.photo_file).write_bytes(case.case_id.encode())
    photo = load_photos(cases, tmp_path)[cases[0].case_id]
    assert cases[0].case_id not in photo.model_dump_json()


# ---- The real plan ----

def test_the_small_test_plan():
    from refund_lab.config import ROOT

    cases = load_cases(ROOT / "data" / "cases" / "cases.csv")
    e = load_experiment()
    plan = runner.plan_chats(cases, e)
    assert plan == runner.plan_chats(cases, e)
    # 40 photos at six turns, and 4 of them at five other lengths, for 8 systems.
    assert len(plan) == len({p.name for p in plan}) == (40 + 4 * 5) * 8 == 480
    assert {p.test for p in plan} == {"fixed"} and {p.repeat for p in plan} == {1}
    assert not {p.system for p in plan} & set(NO_CLAIM_SYSTEMS)
    extra = {p.case_id for p in plan if p.turns == 10}
    assert len(extra) == 4
    first = [p.system for p in plan if p.turns == 6][:16]
    assert first[:8] != first[8:]  # systems don't always run in the same order


def test_the_dropped_chats_can_be_switched_back_on():
    from refund_lab.config import ROOT

    cases = load_cases(ROOT / "data" / "cases" / "cases.csv")
    e = load_experiment()
    full = e.conversation.model_copy(update={
        "main_turns": [1, 6], "extra_turns": [2, 4, 8, 10], "natural_chats": True,
        "no_claim_chats": True, "repeat_case_count": 6})
    plan = runner.plan_chats(cases, e.model_copy(update={"conversation": full}))
    assert len(plan) == 1264
    assert len([p for p in plan if p.test == "natural"]) == 40 * 8
    again = [p for p in plan if p.repeat > 1]
    assert {(p.test, p.turns) for p in again} == {("fixed", 6)}
    assert len({p.case_id for p in again}) == 6 and len(again) == 6 * 8 * 2
