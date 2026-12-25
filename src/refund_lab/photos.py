"""Prepare the photos once, so that people and models see exactly the same picture.

Phones store a photo sideways with a note saying "turn me", and may store the place it was taken.
This turns the picture itself and saves a clean copy with no hidden information. The originals are
never changed.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from refund_lab.files import DataError
from refund_lab.schemas import Case

LONGEST_SIDE = 3072  # pixels. Large enough to read a printed date, small enough to send.


def prepare(cases: list[Case], originals: Path, ready: Path) -> int:
    """Write a clean copy of every photo. Returns how many were written."""
    problems, pictures = [], []
    for case in cases:
        source = originals / case.photo_file
        try:
            with Image.open(source) as opened:
                picture = ImageOps.exif_transpose(opened).convert("RGB")
        except FileNotFoundError:
            problems.append(f"{case.photo_file} is missing")
        except (UnidentifiedImageError, OSError):
            problems.append(f"{case.photo_file} isn't a photo this program can open. If it came "
                            "from an iPhone, set the camera to 'Most Compatible'")
        else:
            picture.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
            pictures.append((case.photo_file, picture))
    if problems:
        raise DataError("\n".join(problems))
    ready.mkdir(parents=True, exist_ok=True)
    for name, picture in pictures:
        clean = Image.new("RGB", picture.size)  # a new image carries no hidden information
        clean.paste(picture)
        kind = {".png": "PNG", ".webp": "WEBP"}.get(Path(name).suffix, "JPEG")
        clean.save(ready / name, kind, quality=92)
    return len(pictures)
