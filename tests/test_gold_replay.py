import json

from lifemate.agent import run_agent
from lifemate.gold_replay import FINAL_ACT, FINAL_EMPTY, sample_wer, scripted_chat


class Env:
    def __init__(self):
        self.calls = []

    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        self.calls.append((name, args))
        return {"ok": True}


def replay(calls, **kw):
    env = Env()
    stats = run_agent(env, [{"role": "user", "content": "x"}], [], scripted_chat(calls), **kw)
    return env, stats, [m for m in stats["messages"] if m["role"] == "assistant"]


READ = {"name": "a.list", "arguments": {}}
WRITE = {"name": "a.set", "arguments": {"id": "1", "extra": "é"}}
ASK = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "a.set", "params": ["id"]}}


def test_one_call_per_step():
    env, stats, steps = replay([READ, WRITE])
    assert [len(m.get("tool_calls") or []) for m in steps] == [1, 1, 0]
    assert steps[-1]["content"] == FINAL_ACT and not steps[0]["reasoning"]
    assert env.calls == [("a.list", {}), ("a.set", WRITE["arguments"])]
    assert stats["finish_reason"] == "stop"


def test_empty_gold_is_text_only():
    env, _, steps = replay([])
    assert env.calls == [] and len(steps) == 1
    assert steps[0]["content"] == FINAL_EMPTY and not steps[0].get("tool_calls")


def test_ask_stops_at_ask_call():
    _, stats, steps = replay([READ, ASK])
    assert stats["finish_reason"] == "ask"
    assert steps[-1]["tool_calls"][0]["function"]["name"] == ASK["name"]


def test_rewrite_applies():
    drop = lambda name, args: {k: v for k, v in args.items() if k != "extra"}  # noqa: E731
    env, _, steps = replay([WRITE], rewrite=drop)
    assert "extra" not in json.loads(steps[0]["tool_calls"][0]["function"]["arguments"])
    assert env.calls == [("a.set", {"id": "1"})]


def test_repeated_read_is_rejected_by_score():
    env, _, _ = replay([READ, READ], is_read=lambda n: n == "a.list")
    assert env.calls == [("a.list", {})]  # missing from the submission, so score < 1 and the sample is rejected


def test_sample_wer():
    assert sample_wer("a b c d", "a b x d") == 0.25
    assert sample_wer("Xin chào, bạn!", "xin chào bạn") == 0


def test_sample_wer_handles_empty():
    assert sample_wer("", "a") == 1
