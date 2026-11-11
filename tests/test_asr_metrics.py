import unicodedata

import pytest

from lifemate.asr_metrics import asr_metrics, gold_keywords, keyword_recall, normalize_text
from lifemate.data import load_split


def test_normalize_nfd():
    assert normalize_text(unicodedata.normalize("NFD", "Hương, ơi!")) == "hương ơi"


def test_normalize_keeps_time():
    assert normalize_text("Lúc 6:30.") == "lúc 6:30"


def test_normalize_keeps_digit_separators():
    assert normalize_text("Chuyển 500.000 đồng, nhé") == "chuyển 500.000 đồng nhé"


def test_perfect():
    m = asr_metrics(["xin chào bạn"], ["Xin chào, bạn!"])
    assert m["wer"] == 0 and m["cer"] == 0
    assert m["chrf"] == pytest.approx(100) and m["bleu"] == pytest.approx(100)


def test_wer_one_sub():
    assert asr_metrics(["a b c d"], ["a b x d"])["wer"] == pytest.approx(0.25)


def test_keyword_recall():
    assert keyword_recall([["sếp dũng", "chạy bộ"]], ["nhắn sếp dũng giờ chạy"]) == 0.5


def test_metrics_include_keyword_recall():
    m = asr_metrics(["nhắn sếp dũng"], ["nhắn sếp dũng"], keywords=[["sếp dũng"]])
    assert m["keyword_recall"] == 1.0


def test_gold_keywords_train_0001():
    kw = gold_keywords(load_split("train")[0])
    assert "sếp dũng" in kw and "evt_01" not in kw


def test_identity_on_train():
    t = [r["audio_text"] for r in load_split("train")[:50]]
    assert asr_metrics(t, t)["wer"] == 0
