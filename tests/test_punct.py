import importlib.util
from pathlib import Path

from lifemate.punct import apply_labels

spec = importlib.util.spec_from_file_location("make_punct_data", Path(__file__).parent.parent / "scripts/make_punct_data.py")
mpd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpd)


def test_apply_labels_case_and_marks():
    assert apply_labels(["mở", "vtv", "sáu", "nhé"], ["T", "U", "l", "l."]) == "Mở VTV sáu nhé."
    assert apply_labels(["minh", "ơi", "mấy", "giờ"], ["T", "l,", "l", "l?"]) == "Minh ơi, mấy giờ?"


def test_labelled_spells_numbers_and_keeps_marks():
    x = mpd.labelled("Nạp dùm em Linh 50 ngàn, nha.")
    assert x["words"] == ["nạp", "dùm", "em", "linh", "năm", "mươi", "ngàn", "nha"]
    assert x["labels"] == ["T", "l", "l", "T", "l", "l", "l,", "l."]


def test_labelled_upper_and_question():
    x = mpd.labelled("Bật kênh SCTV nhé?")
    assert x["labels"] == ["T", "l", "U", "l?"]


def test_labelled_roundtrip_without_numbers():
    text = "Thôi chết thật, mấy hôm anh đi công tác thì chị Hoa sang trông nhà hộ đấy."
    x = mpd.labelled(text)
    assert apply_labels(x["words"], x["labels"]) == text
