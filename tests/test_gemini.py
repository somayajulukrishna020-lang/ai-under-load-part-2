"""Google's real library, talking to a pretend network. Nothing leaves the computer."""

import base64
import json

import httpx2 as httpx
import pytest
from helpers import answer

from refund_lab import __main__ as commands
from refund_lab import live, runner
from refund_lab.config import load_experiment
from refund_lab.files import DataError
from refund_lab.gemini import GeminiModel
from refund_lab.model import ServiceError, ServiceRefused, load_photos
from refund_lab.store import Store

KEY = "test-key-123"


def google_reply(text, finish="STOP", **counts):
    usage = {"promptTokenCount": 1500, "candidatesTokenCount": 80, "thoughtsTokenCount": 300,
             "cachedContentTokenCount": 200, "totalTokenCount": 1880,
             "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 380},
                                     {"modality": "IMAGE", "tokenCount": 1120}]} | counts
    return {"candidates": [{"content": {"role": "model", "parts": [
                {"text": "private thinking", "thought": True}, {"text": text}]},
                "finishReason": finish}],
            "usageMetadata": usage, "modelVersion": "gemini-3.6-flash-001", "responseId": "abc"}


class PretendGoogle:
    """Records each call and answers from a list. The last answer repeats."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, http_request):
        self.calls.append(http_request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(http_request)
        if isinstance(reply, Exception):
            raise reply
        code, body = reply if isinstance(reply, tuple) else (200, reply)
        return httpx.Response(code, json=body)

    def model(self):
        return GeminiModel(KEY, 5, client_args={"transport": httpx.MockTransport(self)})


def error(code, status="X"):
    return code, {"error": {"code": code, "status": status, "message": f"problem with {KEY}"}}


def right_shape(http_request):
    """Answers each step in the shape it asked for."""
    body = json.loads(http_request.content)
    wants_json = body["generationConfig"]["responseMimeType"] == "application/json"
    return google_reply(answer("ask") if wants_json else "some words")


@pytest.fixture
def photos(cases, tmp_path):
    folder = tmp_path / "photos_ready"
    folder.mkdir()
    for case in cases:
        (folder / case.photo_file).write_bytes(b"picture of " + case.case_id.encode())
    return folder


@pytest.fixture
def real_lab(lab, cases, photos):
    lab.setup.photos.update(load_photos(cases, photos))
    return lab


def saved(lab):
    return [dict(r) for r in lab.store.rows("SELECT * FROM attempts ORDER BY id")]


def test_what_is_sent_to_google(real_lab, cases):
    google = PretendGoogle(right_shape)
    assert real_lab.run(google.model(), real_lab.plan("A", turns=2)) == "finished"
    first, last = google.calls
    assert first.url.host == "generativelanguage.googleapis.com"
    assert first.url.path == "/v1beta/models/gemini-3.6-flash:generateContent"
    assert KEY not in str(first.url)
    body = json.loads(last.content)
    config = body["generationConfig"]
    assert config["maxOutputTokens"] == 8000
    # Google's library writes this one name with an underscore. Their servers accept both forms.
    assert config["thinkingConfig"] == {"thinking_level": "MEDIUM"}
    assert config["mediaResolution"] == "MEDIA_RESOLUTION_HIGH"
    assert "temperature" not in config and "topP" not in config
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    photo, words = body["contents"][0]["parts"]
    assert base64.urlsafe_b64decode(photo["inlineData"]["data"]) == \
        b"picture of " + cases[0].case_id.encode()
    assert cases[0].claim in words["text"]
    assert cases[0].case_id not in words["text"]


def test_every_kind_of_token_is_saved_and_priced(real_lab):
    real_lab.run(PretendGoogle(right_shape).model(), real_lab.plan("A"))
    row, = saved(real_lab)
    assert [row[k] for k in ("input_tokens", "cached_tokens", "photo_tokens", "output_tokens",
                             "thinking_tokens")] == [1500, 200, 1120, 80, 300]
    price = real_lab.prices.on("gemini-3.6-flash", commands_day())
    usd = (1300 * price.input + 200 * price.cached_input + 380 * price.output) / 1e6
    assert row["cost_inr"] == pytest.approx(usd * 85)
    assert row["model_version"] == "gemini-3.6-flash-001"
    assert "private thinking" not in row["response"]
    assert json.loads(row["raw"])["response_id"] == "abc"


def commands_day():
    from datetime import UTC, datetime

    return datetime.now(UTC).date()


@pytest.mark.parametrize(("problem", "charged"), [
    (error(429), False), (error(503), False), (error(500), False), (error(408), True),
    (httpx.ReadTimeout("slow"), True), (httpx.ConnectError("offline"), False),
])
def test_temporary_problems_are_retried_by_us_and_never_in_secret(real_lab, problem, charged):
    google = PretendGoogle(problem, right_shape)
    assert real_lab.run(google.model(), real_lab.plan("A")) == "finished"
    failed, ok = saved(real_lab)
    assert len(google.calls) == 2  # the library didn't add hidden retries
    assert (failed["status"], ok["status"]) == ("failed", "ok")
    assert (failed["cost_inr"] > 0) is charged
    assert KEY not in failed["problem"]


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404])
def test_a_refused_call_stops_the_run_at_once(real_lab, code):
    google = PretendGoogle(error(code))
    outcome = real_lab.run(google.model(), real_lab.plan("A", "B-short", "D"))
    assert "refused the call" in outcome and KEY not in outcome
    assert len(google.calls) == 1
    row, = saved(real_lab)
    assert (row["status"], row["cost_inr"]) == ("failed", 0)


def test_cut_off_and_blocked_answers_are_saved_as_unusable(real_lab):
    blocked = {"promptFeedback": {"blockReason": "SAFETY"},
               "usageMetadata": {"promptTokenCount": 1500, "totalTokenCount": 1500}}
    google = PretendGoogle(google_reply("{", finish="MAX_TOKENS"), blocked)
    real_lab.run(google.model(), real_lab.plan("A"))
    rows = saved(real_lab)
    assert [r["finished"] for r in rows] == ["max_tokens", "blocked: safety"]
    assert all(r["status"] == "unusable" and r["cost_inr"] > 0 for r in rows)
    assert real_lab.chats()["A"]["outcome"] == "unusable_answer"


def test_a_reply_without_token_counts_is_charged_at_the_maximum(real_lab):
    reply = google_reply(answer("ask"))
    del reply["usageMetadata"]
    real_lab.run(PretendGoogle(reply, right_shape).model(), real_lab.plan("A"))
    first = saved(real_lab)[0]
    assert first["cost_inr"] == first["reserved_inr"] and "no token count" in first["problem"]


def test_a_changed_photo_stops_the_run(real_lab, cases, photos):
    (photos / cases[0].photo_file).write_bytes(b"another picture")
    google = PretendGoogle(right_shape)
    with pytest.raises(DataError, match="changed after the run started"):
        real_lab.run(google.model(), real_lab.plan("A"))
    assert google.calls == []


def test_error_types_are_separate():
    assert not issubclass(ServiceRefused, ServiceError)


# ---- The locks ----

def test_paid_calls_are_blocked_as_delivered(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(live.KEY_NAME, KEY)
    monkeypatch.setattr(live, "open_model", lambda e: pytest.fail("a real model was opened"))
    args = ["--data", str(data), "live-run", "--run", "x", "--runs", str(tmp_path / "runs")]
    assert commands.main(args) == 1
    words = capsys.readouterr().err
    assert "Paid calls are blocked" in words and "spending limit" in words
    assert not (tmp_path / "runs").exists()
    assert commands.main(["--data", str(data), "live-check"]) == 0
    assert KEY not in capsys.readouterr().out


@pytest.fixture
def unlocked(data, cases, photos, tmp_path, monkeypatch):
    """Every lock open except the typed amount. The network is still a pretend one."""
    photos.rename(data / "photos_ready")
    e = load_experiment()
    allowed = e.model_copy(update={"spending": e.spending.model_copy(
        update={"paid_calls_allowed": True, "limit_inr": 100.0, "trial_limit_inr": 50.0})})
    monkeypatch.setattr(commands, "load_experiment", lambda: allowed)
    monkeypatch.setattr(runner, "load_experiment", lambda: allowed)
    monkeypatch.setattr(live.freeze, "status", lambda *a: (True, ""))
    monkeypatch.setenv(live.KEY_NAME, KEY)
    google = PretendGoogle(right_shape)
    monkeypatch.setattr(live, "open_model", lambda e: google.model())
    runs = tmp_path / "runs"
    return google, runs, ["--data", str(data), "live-run", "--run", "x", "--runs", str(runs)]


@pytest.mark.parametrize("typed", ["", "yes", "SPEND 1000", "spend 100"])
def test_nothing_is_sent_without_the_exact_amount(unlocked, monkeypatch, typed):
    google, _, args = unlocked
    monkeypatch.setattr(live.require_yes, "__defaults__", (False, lambda _: typed))
    assert commands.main(args) == 1
    assert google.calls == []


def test_the_real_run_with_every_lock_open(unlocked, monkeypatch):
    _, runs, args = unlocked
    monkeypatch.setattr(live.require_yes, "__defaults__", (False, lambda _: "SPEND 100"))
    commands.main(args)
    store = Store(runs / "live.db", "live")
    assert store.finished_chats("x")
    assert 0 < store.spent() <= 100
    store.close()
    assert (runs / "exports" / "live_x_attempts.csv").exists()


def trial_args(args):
    return [a.replace("live-run", "live-trial") for a in args]


def test_a_trial_shows_costs_only_and_stays_out_of_the_results(unlocked, monkeypatch, capsys):
    _, runs, args = unlocked
    monkeypatch.setattr(live.require_yes, "__defaults__", (False, lambda _: "TRIAL 50"))
    commands.main(trial_args(args))
    words = capsys.readouterr().out
    assert "300 thinking tokens" in words and "Rough cost of the whole pilot" in words
    assert not any(w in words for w in ("reject", "full", "part ", "refund"))
    assert [p.name for p in runs.iterdir()] == ["trial.db"]  # no exports and no live.db
    store = Store(runs / "trial.db", "trial")
    assert 0 < store.spent() <= 50
    assert len({r["case_id"] for r in store.rows("SELECT case_id FROM chats")}) == 1
    store.close()
    data = args[:2]
    assert commands.main([*data, "report", "--kind", "live", "--run", "x",
                          "--runs", str(runs)]) == 1
    with pytest.raises(SystemExit):
        commands.main([*data, "report", "--kind", "trial", "--run", "x", "--runs", str(runs)])
    (runs / "trial.db").rename(runs / "live.db")  # renaming the file doesn't help
    with pytest.raises(DataError, match="holds trial runs"):
        Store(runs / "live.db", "live")


@pytest.mark.parametrize(("opened", "blocked"), [
    ("trial_limit_inr", "live-run"), ("limit_inr", "live-trial")])
def test_approving_one_limit_never_opens_the_other(unlocked, monkeypatch, capsys, opened, blocked):
    google, runs, args = unlocked
    e = load_experiment()
    only = e.model_copy(update={"spending": e.spending.model_copy(
        update={"paid_calls_allowed": True, "limit_inr": 0, "trial_limit_inr": 0, opened: 50.0})})
    monkeypatch.setattr(commands, "load_experiment", lambda: only)
    assert commands.main([a.replace("live-run", blocked) for a in args]) == 1
    assert "There is a spending limit" in capsys.readouterr().err
    assert google.calls == [] and not runs.exists()


@pytest.mark.parametrize("name", [
    "Paid calls are allowed", "There is a spending limit",
    "The scoring rules are frozen and unchanged", "All photos are prepared",
    "There is an API key"])
def test_one_closed_lock_is_enough(name):
    found = [live.Lock(n, n != name, "do something") for n in (name, "another")]
    with pytest.raises(DataError, match=name):
        live.require_open(found)


def test_key_can_come_from_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv(live.KEY_NAME, raising=False)
    assert live.find_key(tmp_path) is None
    (tmp_path / ".env").write_text(f'OTHER=1\n{live.KEY_NAME} = "{KEY}"\n', encoding="utf-8")
    assert live.find_key(tmp_path) == KEY


@pytest.mark.parametrize("alphabet", ["utf-8", "cp1252"])  # cp1252 is a common Windows default
def test_mock_runs_never_load_googles_library(data, tmp_path, alphabet):
    import os
    import subprocess
    import sys

    code = ("import sys; from refund_lab.__main__ import main; "
            f"main(['--data', {str(data)!r}, 'mock-run', '--runs', {str(tmp_path / 'r')!r}]); "
            "assert not any(m.startswith('google') for m in sys.modules)")
    from refund_lab.config import ROOT

    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True,
                          text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": alphabet})
    assert done.returncode == 0, done.stderr
    assert "₹" in done.stdout
