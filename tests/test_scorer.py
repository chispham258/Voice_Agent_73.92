import unicodedata

import pytest

from lifemate.scorer import calls_match, count_matches, sample_score, token_f1

FZ = {("sms.send", "content")}
C = {"name": "smart_home.light_set", "arguments": {"device_id": "l1", "power": "off"}}


def sms(content, cid="c_01"):
    return {"name": "sms.send", "arguments": {"contact_id": cid, "content": content}}


def test_token_f1_basic():
    assert token_f1("Gọi mẹ nhé", "gọi mẹ") == pytest.approx(0.8)


def test_token_f1_nfc():
    assert token_f1(unicodedata.normalize("NFD", "Hương"), "hương") == 1.0


def test_token_f1_empty():
    assert token_f1("", "") == 1.0 and token_f1("a", "") == 0.0


def test_fuzzy_threshold_strict():  # F1 exactly 0.6 must NOT match (> 0.6)
    assert not calls_match(sms("a b c x y"), sms("a b c d e"), FZ)


def test_fuzzy_above_threshold_matches():
    assert calls_match(sms("a b c d x"), sms("a b c d e"), FZ)


def test_nonfuzzy_must_be_identical():
    assert not calls_match(sms("hi", "c_02"), sms("hi"), FZ)


def test_name_must_match():
    assert not calls_match({"name": "sms.read_recent", "arguments": {}}, {"name": "sms.send", "arguments": {}}, FZ)


def test_extra_nonfuzzy_key_breaks_match():
    g = {"name": "alarm.create", "arguments": {"time": "2026-11-17T06:30:00+07:00"}}
    s = {"name": "alarm.create", "arguments": {"time": "2026-11-17T06:30:00+07:00", "repeat": "daily"}}
    assert not calls_match(s, g, set())


def test_bool_not_int():
    assert not calls_match({"name": "x.y", "arguments": {"v": True}}, {"name": "x.y", "arguments": {"v": 1}}, set())


def test_fuzzy_none_value():
    g = {"name": "sms.send", "arguments": {"contact_id": "c_01", "content": None}}
    assert calls_match({"name": "sms.send", "arguments": {"contact_id": "c_01"}}, g, FZ)


def test_duplicate_gold_calls_matched_once():
    assert count_matches([C], [C, C], set()) == 1 and count_matches([C, C, C], [C, C], set()) == 2


def test_optimal_matching_not_greedy():
    golds = [sms("a b c d e"), sms("a b c d f")]
    subs = [sms("a b c d e f"), sms("a b c e x")]  # sub0 fits both golds; sub1 fits only gold0
    assert count_matches(subs, golds, FZ) == 2


def test_empty_gold():
    assert sample_score([], [], True, set()) == 1.0
    assert sample_score([C], [], True, set()) == 0.0


def test_hash_wrong_zero():
    assert sample_score([C], [C], False, set()) == 0.0


def test_no_match_zero():
    assert sample_score([sms("x")], [C], True, FZ) == 0.0


def test_f1_formula():  # M=1, U=1, |G|=2 -> P=.5 R=.5 F1=.5
    assert sample_score([C, sms("x")], [C, sms("hello")], True, FZ) == pytest.approx(0.5)


def test_rejected_call_counts_as_unmatched():  # M=1, U=1, |G|=1 -> P=.5 R=1 F1=2/3
    assert sample_score([C, {"name": "nope.tool", "arguments": {}}], [C], True, set()) == pytest.approx(2 / 3)
