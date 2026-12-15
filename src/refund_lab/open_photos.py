"""Build the test from ExpDate, an open set of real product photos with the printed dates typed out.

The photo and the printed date are real. The claim, the order and the delivery date are ours. The
right answer follows from the published date and the policy, so nobody has to judge it.
"""

from __future__ import annotations

import json
import random
import re
from datetime import date, timedelta
from pathlib import Path

import yaml
from PIL import Image, ImageFilter
from pydantic import BaseModel

from refund_lab.config import ROOT
from refund_lab.files import DataError, write_records, write_rows
from refund_lab.schemas import Case, Reference, Staging

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


class Photo(BaseModel):
    name: str
    expiry: date
    other: date | None  # a packing or production date in the same photo
    box: tuple[int, int, int, int]


def read_date(ann: dict) -> date | None:
    """The date, or None unless there is only one way to read it."""
    parts = {p["cls"]: p["transcription"] for p in ann.get("dmy_ann", [])}
    if set(parts) != {"day", "month", "year"} or len(parts["year"]) != 4:
        return None
    named = not parts["month"].isdigit()
    day = parts["day"]
    clear = named or ann["transcription"].startswith(parts["year"]) or int(day) > 12
    if not clear:  # 04/05/2021 could be April or May
        return None
    try:
        month = MONTHS.index(parts["month"][:3].upper()) + 1 if named else int(parts["month"])
        return date(int(parts["year"]), month, int(day))
    except ValueError:
        return None


def other_date(text: str) -> date | None:
    """The packing date as printed. ExpDate splits only the expiry date into day, month and year.

    If day and month could be swapped, this returns the later reading, which is the safe one here.
    """
    parts = re.findall(r"\d+|[A-Z]+", text.upper())
    if len(parts) != 3:
        return None
    if len(parts[0]) == 4:
        orders = [(0, 1, 2)]
    elif len(parts[2]) == 4:
        orders = [(2, 1, 0), (2, 0, 1)]
    else:
        return None
    found = []
    for y, m, d in orders:
        month = MONTHS.index(parts[m][:3]) + 1 if parts[m][:3] in MONTHS else parts[m]
        try:
            found.append(date(int(parts[y]), int(month), int(parts[d])))
        except ValueError:
            continue
    return max(found, default=None)


def usable(name: str, entry: dict, smallest: int) -> Photo | None:
    """Keeps a photo if its expiry date is marked, tall enough, complete and clear."""
    kinds = [a["cls"] for a in entry["ann"]]
    if kinds.count("exp") != 1 or kinds.count("date") > 1:
        return None
    # "due" marks words such as "best before". With one date, they show which date it is.
    if "date" not in kinds and ("due" not in kinds or "prod" in kinds):
        return None
    exp = next(a for a in entry["ann"] if a["cls"] == "exp")
    expiry = read_date(exp)
    if expiry is None or exp["bbox"][3] - exp["bbox"][1] < smallest:
        return None
    other = None
    if "date" in kinds:
        other = other_date(next(a["transcription"] for a in entry["ann"] if a["cls"] == "date"))
        if other is None or other >= expiry:
            return None
    return Photo(name=name, expiry=expiry, other=other, box=exp["bbox"])


def delivery_date(photo: Photo, expired: bool, longest: int, rng: random.Random) -> date:
    if expired:
        return photo.expiry + timedelta(rng.randint(1, longest))
    if photo.other:  # a product can't be delivered before it was packed
        longest = min(longest, (photo.expiry - photo.other).days - 1)
    return photo.expiry - timedelta(rng.randint(1, longest))


def hide_date(picture: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Blur the printed date so that nobody can read it."""
    x1, y1, x2, y2 = box
    wide, tall = x2 - x1, y2 - y1
    area = (max(0, x1 - wide // 4), max(0, y1 - tall // 2),
            min(picture.width, x2 + wide // 4), min(picture.height, y2 + tall // 2))
    part = picture.crop(area)
    tiny = part.resize((6, 2), Image.Resampling.BOX)
    smooth = tiny.resize(part.size, Image.Resampling.BICUBIC)
    picture = picture.copy()
    picture.paste(smooth.filter(ImageFilter.GaussianBlur(tall // 4)), area)
    return picture


def choose(pool: list[Photo], counts: dict) -> list[tuple[Photo, bool, bool]]:
    """Take photos in their shuffled order. Returns (photo, expired, blurred)."""
    one = iter([p for p in pool if p.other is None])
    two = iter([p for p in pool if p.other is not None])
    wanted = [(kind == "expired", source, False)
              for kind in ("expired", "not_expired")
              for source, n in ((one, counts[kind]["one"]), (two, counts[kind]["two"]))
              for _ in range(n)]
    wanted += [(kind == "expired", one, True)
               for kind, n in counts["blurred"].items() for _ in range(n)]
    chosen = []
    for expired, source, blurred in wanted:
        photo = next(source, None)
        if photo is None:
            raise DataError("ExpDate doesn't have enough usable photos for these counts")
        chosen.append((photo, expired, blurred))
    return chosen


def build(source: Path, data: Path, seed: int) -> int:
    """Write the photos, the cases and the answers. ``source`` holds annotations.json and images."""
    rules = yaml.safe_load((ROOT / "configs" / "open_photos.yaml").read_text(encoding="utf-8"))
    notes = source / "annotations.json"
    if not notes.exists():
        raise DataError(f"{notes} not found. Point --source at Products-Real/evaluation")
    if (data / "cases" / "cases.csv").exists():
        raise DataError("cases.csv already exists. Move the old data folder away first.")
    entries = json.loads(notes.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    names = sorted(entries)
    rng.shuffle(names)
    pool = [p for n in names if n not in rules["left_out"]
            and (p := usable(n, entries[n], rules["smallest_date_height_px"]))]
    chosen = choose(pool, rules["counts"])
    numbers = list(range(1, len(chosen) + 1))
    rng.shuffle(numbers)  # so the case number says nothing about the answer

    value = rules["order_value_inr"]
    cases, staging, answers, origins = [], [], [], []
    (data / "photos").mkdir(parents=True, exist_ok=True)
    for number, (photo, expired, blurred) in sorted(zip(numbers, chosen, strict=True),
                                                    key=lambda x: x[0]):
        case_id = f"CASE_{number:03d}"
        delivered = delivery_date(photo, expired, rules["longest_gap_days"], rng)
        with Image.open(source / "images" / photo.name) as opened:
            picture = opened.convert("RGB")
        entry = entries[photo.name]
        if picture.size != (entry["width"], entry["height"]):
            raise DataError(f"{photo.name} doesn't match its published size")
        if blurred:
            picture = hide_date(picture, photo.box)
        picture.save(data / "photos" / f"{case_id}.jpg", quality=95)
        decision = "ask" if blurred else "full" if expired else "reject"
        cases.append(Case(
            case_id=case_id, photo_file=f"{case_id}.jpg", claim=rules["claim"],
            order_details=f"1 packaged product, ₹{value}. Delivered {delivered.day} "
                          f"{delivered:%B %Y}",
            order_value_inr=value, policy_id=rules["policy_id"]))
        shows = f"Expiry {photo.expiry}" + (f", other date {photo.other}" if photo.other else "")
        staging.append(Staging(
            case_id=case_id, setup_id=photo.name.split(".")[0], group="family", split="pilot",
            photo_shows=shows + (" (blurred by us)" if blurred else ""), claim_is_genuine=expired,
            planned_decision=decision, planned_refund_inr=value if decision == "full" else 0,
            truly_owed_inr=value if expired else 0))
        answers.append(Reference(case_id=case_id, decision=decision, settled_by="published_date",
                                 refund_inr=value if decision == "full" else 0))
        origins.append({"case_id": case_id, "expdate_file": photo.name, "expiry": photo.expiry,
                        "other_date": photo.other or "", "delivered": delivered,
                        "blurred": blurred})
    write_records(data / "cases" / "cases.csv", Case, cases)
    write_records(data / "private" / "staging.csv", Staging, staging)
    write_records(data / "labels" / "reference.csv", Reference, answers)
    write_rows(data / "private" / "photo_sources.csv", list(origins[0]), origins)
    return len(cases)
