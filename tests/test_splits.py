from collections import Counter

from lifemate.data import load_split
from lifemate.scorer import gold_kind
from lifemate.splits import load_ids, make_dev_split


def test_dev_split_size_and_strata():
    rows = load_split("train")
    dev = set(make_dev_split(rows))
    assert 300 <= len(dev) <= 320
    kinds = Counter(gold_kind(r["label"]["tool_calls"]) for r in rows if r["id"] in dev)
    assert kinds["empty"] in (22, 23) and kinds["ask"] in (43, 44)  # 20% of 111 / 217


def test_dev_split_deterministic():
    rows = load_split("train")
    assert make_dev_split(rows) == make_dev_split(rows)


def test_load_ids_roundtrip(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("a\nb\n\nc\n")
    assert load_ids(p) == ["a", "b", "c"]
