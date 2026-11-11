import json

from lifemate.data import load_split
from lifemate.submission import check_submission

IDS = [r["id"] for r in load_split("public_test")]


def write(tmp_path, lines):
    p = tmp_path / "submission.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return p


def line(i, calls=None):
    return {"id": i, "tool_calls": calls or [], "state_hash": "abc"}


def test_complete_file_ok(tmp_path):
    assert check_submission(write(tmp_path, [line(i) for i in IDS]), "public_test") == []


def test_missing_and_duplicate_ids(tmp_path):
    errs = check_submission(write(tmp_path, [line(i) for i in IDS[1:]] + [line(IDS[2])]), "public_test")
    assert any("missing" in e for e in errs) and any("duplicate" in e for e in errs)


def test_bad_line_shape(tmp_path):
    bad = [line(i) for i in IDS]
    bad[0] = {"id": IDS[0], "tool_calls": {}, "state_hash": ""}
    errs = check_submission(write(tmp_path, bad), "public_test")
    assert any(IDS[0] in e for e in errs)
