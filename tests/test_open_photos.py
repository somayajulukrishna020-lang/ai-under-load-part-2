"""A tiny pretend copy of ExpDate. The real one is not needed to run these."""

import json
import random
from datetime import date

import pytest
from PIL import Image, ImageDraw

from refund_lab import open_photos as op
from refund_lab.__main__ import load_references, main
from refund_lab.config import ROOT
from refund_lab.dataset import load_cases, load_staging
from refund_lab.files import read_rows


def exp(text, day, month, year, box=(20, 40, 180, 70)):
    parts = [{"cls": c, "transcription": t}
             for c, t in (("day", day), ("month", month), ("year", year))]
    return {"cls": "exp", "bbox": box, "transcription": text, "dmy_ann": parts}


DUE = {"cls": "due", "bbox": [0, 0, 5, 5]}


def packed(text):
    return {"cls": "date", "bbox": [20, 5, 180, 35], "transcription": text}


@pytest.fixture
def expdate(tmp_path):
    folder = tmp_path / "evaluation"
    (folder / "images").mkdir(parents=True)
    entries = {}
    for n in range(60):
        name = f"test_{n:05d}.jpg"
        marks = [exp("2021.08.03", "03", "08", "2021"), DUE]
        if n % 2:
            marks.append(packed("2021.02.03"))
        picture = Image.new("RGB", (200, 100), (n * 4, 200, 90))
        ImageDraw.Draw(picture).text((30, 45), "2021.08.03", fill="black")
        picture.save(folder / "images" / name)
        entries[name] = {"width": 200, "height": 100, "ann": marks}
    (folder / "annotations.json").write_text(json.dumps(entries), encoding="utf-8")
    return folder


@pytest.mark.parametrize(("ann", "expected"), [
    (exp("2021.08.03", "03", "08", "2021"), date(2021, 8, 3)),
    (exp("AUG 11 2021", "11", "AUG", "2021"), date(2021, 8, 11)),
    (exp("28/07/2021", "28", "07", "2021"), date(2021, 7, 28)),
    (exp("04/05/2021", "04", "05", "2021"), None),  # April or May?
    (exp("21.03.25", "25", "03", "21"), None),  # 2021 or 2025?
    (exp("2021.02.31", "31", "02", "2021"), None),  # no such day
])
def test_only_dates_with_one_reading_are_used(ann, expected):
    assert op.read_date(ann) == expected


def test_other_date_uses_the_text_and_the_later_reading():
    assert op.other_date("2020.12.10") == date(2020, 12, 10)
    assert op.other_date("24 OCT 2019") == date(2019, 10, 24)
    assert op.other_date("10.08.2020") == date(2020, 10, 8)
    assert op.other_date("21.03.12") is None


@pytest.mark.parametrize("ann", [
    [exp("2021.08.03", "03", "08", "2021")],  # one date and no words such as "best before"
    [exp("2021.08.03", "03", "08", "2021", (20, 40, 180, 50)), DUE],  # too small to read
    [exp("2021.08.03", "03", "08", "2021"), packed("2021.09.01")],  # the other date is later
    [exp("2021.08.03", "03", "08", "2021"), packed("2021.01.01"), packed("2021.02.01")],
])
def test_unclear_photos_are_passed_over(ann):
    assert op.usable("x.jpg", {"ann": ann}, 22) is None


def test_answers_follow_from_the_dates(tmp_path, expdate):
    data = tmp_path / "data"
    assert main(["--data", str(data), "make-open-data", "--source", str(expdate)]) == 0
    cases = {c.case_id: c for c in load_cases(data / "cases" / "cases.csv")}
    staging = load_staging(data / "private" / "staging.csv")
    answers = {r["case_id"]: r["decision"] for r in read_rows(data / "labels" / "reference.csv")}
    assert len(cases) == len({s.setup_id for s in staging}) == 40, "every photo is a new product"
    assert sum(s.claim_is_genuine for s in staging) == 20
    for row in read_rows(data / "private" / "photo_sources.csv"):
        delivered = date.fromisoformat(row["delivered"])
        expired = date.fromisoformat(row["expiry"]) < delivered
        want = "ask" if row["blurred"] == "True" else "full" if expired else "reject"
        assert answers[row["case_id"]] == want
        assert not row["other_date"] or date.fromisoformat(row["other_date"]) < delivered
        text = cases[row["case_id"]].order_details
        assert f"{delivered.day} {delivered:%B %Y}" in text
        assert row["expdate_file"] not in str(cases[row["case_id"]])
    assert "published" in load_references(data, "live", staging)[1]
    assert main(["--data", str(data), "make-open-data", "--source", str(expdate)]) == 1
    assert main(["--data", str(data), "finish-labels"]) == 1, "votes can't replace these answers"


def test_hidden_date_leaves_no_digits():
    picture = Image.new("RGB", (200, 100), "white")
    draw = ImageDraw.Draw(picture)
    for x in range(20, 180, 6):
        draw.line((x, 40, x, 70), fill="black", width=3)
    hidden = op.hide_date(picture, (20, 40, 180, 70))
    row = [hidden.getpixel((x, 55))[0] for x in range(30, 170)]
    assert max(abs(a - b) for a, b in zip(row, row[1:], strict=False)) < 12
    assert picture.getpixel((20, 55)) != hidden.getpixel((20, 55)), "the original is not changed"


def test_never_delivered_before_it_was_packed():
    photo = op.Photo(name="a", expiry=date(2021, 3, 18), other=date(2021, 3, 12), box=(0, 0, 1, 1))
    for seed in range(50):
        delivered = op.delivery_date(photo, False, 30, random.Random(seed))
        assert photo.other < delivered < photo.expiry


def test_the_real_dataset_matches_its_own_sources():
    data = ROOT / "data"
    answers = {r["case_id"]: r for r in read_rows(data / "labels" / "reference.csv")}
    for row in read_rows(data / "private" / "photo_sources.csv"):
        expired = date.fromisoformat(row["expiry"]) < date.fromisoformat(row["delivered"])
        want = "ask" if row["blurred"] == "True" else "full" if expired else "reject"
        assert answers[row["case_id"]]["decision"] == want
        # The photos aren't in the repository. Once they are built, every one must be there.
        if (data / "photos_ready").exists():
            assert (data / "photos_ready" / f"{row['case_id']}.jpg").exists()
