import pytest
from pydantic import ValidationError

from refund_lab.config import load_policies
from refund_lab.dataset import build_plan, check_dataset
from refund_lab.files import DataError, parse
from refund_lab.schemas import Case, Staging


def test_a_case_refuses_private_information(cases):
    row = cases[0].model_dump()
    for name in set(Staging.model_fields) - {"case_id"}:
        with pytest.raises(ValidationError):
            Case(**row, **{name: "x"})


def test_public_file_contains_no_answers(data):
    assert "SECRET" not in (data / "cases" / "cases.csv").read_text(encoding="utf-8-sig")


def test_photo_names_must_be_neutral(cases):
    row = cases[0].model_dump() | {"photo_file": "seal_slightly_torn.jpg"}
    with pytest.raises(ValidationError):
        Case(**row)


def test_same_seed_gives_same_numbers(data):
    plan = data / "private" / "pilot_plan.yaml"
    assert build_plan(plan, 7) == build_plan(plan, 7)
    assert build_plan(plan, 7) != build_plan(plan, 8)


def test_clean_dataset_has_no_problems(cases, staging):
    assert check_dataset(cases, staging, load_policies()) == []


def test_missing_truth_and_duplicates_are_found(cases, staging):
    problems = check_dataset(cases + [cases[0]], staging[1:], load_policies())
    assert any("more than once" in p for p in problems)
    assert any("no staged truth" in p for p in problems)


def test_one_setup_cannot_be_in_both_tests(cases, staging):
    first = staging[0]
    twin = next(s for s in staging[1:] if s.setup_id == first.setup_id)
    moved = [s.model_copy(update={"split": "main"}) if s is twin else s for s in staging]
    assert any("both the pilot" in p for p in check_dataset(cases, moved, load_policies()))


def test_missing_and_copied_photos_are_found(cases, staging, tmp_path):
    (tmp_path / cases[0].photo_file).write_bytes(b"same")
    (tmp_path / cases[1].photo_file).write_bytes(b"same")
    problems = check_dataset(cases, staging, load_policies(), tmp_path)
    assert sum("is missing" in p for p in problems) == 2
    assert sum("same photo" in p for p in problems) == 1


def test_errors_name_the_row(cases):
    row = {k: str(v) for k, v in cases[0].model_dump().items()} | {"order_value_inr": "-5"}
    with pytest.raises(DataError, match="cases.csv, row 2: order_value_inr"):
        parse(Case, [row], "cases.csv")
