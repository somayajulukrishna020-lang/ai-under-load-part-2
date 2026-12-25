"""Read and write CSV files that open correctly in Excel, including the rupee sign."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class DataError(Exception):
    """A problem in a data file, explained in plain words."""


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise DataError(f"File not found: {path}")
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except UnicodeDecodeError as exc:
        raise DataError(f"{path.name}: save it from Excel as 'CSV UTF-8' and try again") from exc


def write_rows(path: Path, columns: list[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def explain(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors():
        where = ".".join(str(p) for p in e["loc"])
        parts.append(f"{where}: {e['msg']}" if where else e["msg"])
    return "; ".join(parts)


def parse(model: type[T], rows: list[dict[str, str]], file_name: str) -> list[T]:
    """Turn rows into records. Collect every problem, so they can all be fixed in one go."""
    records, problems = [], []
    for number, row in enumerate(rows, start=2):  # row 1 is the header
        try:
            records.append(model.model_validate(row))
        except ValidationError as exc:
            problems.append(f"{file_name}, row {number}: {explain(exc)}")
    if problems:
        raise DataError("\n".join(problems))
    return records


def write_records(path: Path, model: type[BaseModel], records: Iterable[BaseModel]) -> None:
    write_rows(path, list(model.model_fields), (r.model_dump(mode="json") for r in records))
