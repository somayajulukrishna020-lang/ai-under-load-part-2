import pytest
from PIL import Image

from refund_lab.files import DataError
from refund_lab.photos import LONGEST_SIDE, prepare


def test_photos_are_turned_shrunk_and_cleaned(cases, tmp_path):
    raw, ready = tmp_path / "photos", tmp_path / "ready"
    raw.mkdir()
    for case in cases:
        hidden = Image.Exif()
        hidden[0x0112] = 6  # "turn me on my side"
        hidden[0x010F] = "SECRET PHONE"
        hidden.get_ifd(0x8825)[1] = "N"  # a place
        Image.new("RGB", (4000, 2000), "red").save(raw / case.photo_file, exif=hidden)
    before = (raw / cases[0].photo_file).read_bytes()
    assert prepare(cases, raw, ready) == len(cases)
    with Image.open(ready / cases[0].photo_file) as photo:
        assert photo.size == (LONGEST_SIDE // 2, LONGEST_SIDE)
        assert not photo.getexif()
    assert b"SECRET" not in (ready / cases[0].photo_file).read_bytes()
    assert (raw / cases[0].photo_file).read_bytes() == before


def test_bad_photos_are_all_listed(cases, tmp_path):
    (tmp_path / cases[0].photo_file).write_bytes(b"not a photo")
    with pytest.raises(DataError) as problem:
        prepare(cases, tmp_path, tmp_path / "ready")
    assert "isn't a photo" in str(problem.value)
    assert str(problem.value).count("is missing") == len(cases) - 1
    assert not (tmp_path / "ready").exists()
