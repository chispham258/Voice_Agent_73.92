import pytest

from lifemate.data import load_split
from lifemate.scorer import replay_hash, score_submission

ROWS = load_split("train")


def gold_as_sub(rows):
    return [{"id": r["id"], "tool_calls": r["label"]["tool_calls"], "state_hash": ""} for r in rows]


def test_gold_scores_100():
    assert score_submission(gold_as_sub(ROWS), ROWS, "train")["score"] == pytest.approx(100.0)


def test_all_empty_scores_empty_rate():
    sub = [{"id": r["id"], "tool_calls": [], "state_hash": ""} for r in ROWS]
    assert score_submission(sub, ROWS, "train")["score"] == pytest.approx(100 * 111 / 1545)


def test_missing_sample_scores_zero():
    rows = ROWS[:5]
    res = score_submission(gold_as_sub(rows)[1:], rows, "train")
    assert res["n"] == 5 and res["score"] == pytest.approx(80.0)


def test_drop_read_call_still_hash_ok():  # train_0001: drop weather read -> M=4, U=0, G=5 -> F1 = 8/9
    r = ROWS[0]
    assert r["label"]["tool_calls"][0]["name"] == "weather.get_forecast"
    sub = [{"id": r["id"], "tool_calls": r["label"]["tool_calls"][1:], "state_hash": ""}]
    res = score_submission(sub, [r], "train")
    assert res["per_sample"][0]["hash_ok"] and res["score"] == pytest.approx(100 * 8 / 9)


def test_dropped_write_breaks_hash():
    r = ROWS[0]
    sub = [{"id": r["id"], "tool_calls": r["label"]["tool_calls"][:-1], "state_hash": ""}]
    assert score_submission(sub, [r], "train")["per_sample"][0]["hash_ok"] is False


def test_submitted_hash_mismatch_flagged():
    r = ROWS[0]
    good = replay_hash("train", r["id"], r["label"]["tool_calls"])
    ok = score_submission([{"id": r["id"], "tool_calls": r["label"]["tool_calls"], "state_hash": good}], [r], "train")
    bad = score_submission([{"id": r["id"], "tool_calls": r["label"]["tool_calls"], "state_hash": "deadbeef"}], [r], "train")
    assert ok["per_sample"][0]["hash_mismatch_vs_submitted"] is False
    assert bad["per_sample"][0]["hash_mismatch_vs_submitted"] is True
