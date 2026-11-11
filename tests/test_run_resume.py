import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("run_oracle", Path(__file__).parent.parent / "scripts" / "run_oracle.py")
run_oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_oracle)


def test_load_done_skips_finished(tmp_path):
    line = {"sub": {"id": "a", "tool_calls": [], "state_hash": "h"}, "trace": {"id": "a", "finish_reason": "stop"}}
    (tmp_path / "parts.jsonl").write_text(json.dumps(line) + "\n" + '{"sub": {"id": "b"', encoding="utf-8")
    done = run_oracle.load_done(tmp_path)
    assert list(done) == ["a"] and done["a"]["sub"]["state_hash"] == "h"


def test_load_done_empty_dir(tmp_path):
    assert run_oracle.load_done(tmp_path) == {}


def _line(i, finish="stop"):
    return json.dumps({"sub": {"id": i, "tool_calls": [], "state_hash": "h"}, "trace": {"id": i, "finish_reason": finish}})


def test_load_done_retries_failed_samples(tmp_path):
    (tmp_path / "parts.jsonl").write_text(_line("a") + "\n" + _line("b", "error") + "\n", encoding="utf-8")
    assert list(run_oracle.load_done(tmp_path)) == ["a"]


def test_load_done_removes_torn_tail_so_the_next_append_survives(tmp_path):
    f = tmp_path / "parts.jsonl"
    f.write_text(_line("a") + "\n" + '{"sub": {"id": "b"', encoding="utf-8")
    run_oracle.load_done(tmp_path)
    with open(f, "a", encoding="utf-8") as fp:
        fp.write(_line("c") + "\n")
    assert list(run_oracle.load_done(tmp_path)) == ["a", "c"]
