import json
import random

from lifemate.sft_data import called_apps, demo_text, gold_apps, pick_demos, render_example, target_messages, variants_for

MSGS = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "mai mưa không"},
    {"role": "assistant", "content": "", "reasoning": "r1", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "weather.get_forecast", "arguments": '{"date": "d"}'},
         "raw_arguments": '{"date": "d", "limit": 1}'},
        {"id": "b", "type": "function", "function": {"name": "nope.x", "arguments": "{}"}, "raw_arguments": "{}"}]},
    {"role": "tool", "tool_call_id": "a", "content": '{"ok": true}'},
    {"role": "tool", "tool_call_id": "b", "content": '{"ok": false}', "rejected": True},
    {"role": "assistant", "content": "", "reasoning": "r2", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "nope.y", "arguments": "{}"}, "raw_arguments": "{}"}]},
    {"role": "tool", "tool_call_id": "c", "content": '{"ok": false}', "rejected": True},
    {"role": "assistant", "content": "Mai không mưa.", "reasoning": "r3"},
]


def test_target_drops_rejected_calls():
    out = target_messages(MSGS, cot=True)
    calls = [c["function"]["name"] for m in out if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    assert calls == ["weather.get_forecast"]
    assert [m.get("tool_call_id") for m in out if m["role"] == "tool"] == ["a"]
    assert [m["reasoning"] for m in out if m["role"] == "assistant"] == ["r1", "r3"]  # all-rejected step gone
    assert all("raw_arguments" not in c and "rejected" not in m for m in out for c in m.get("tool_calls") or [])


def test_target_no_cot_blanks_reasoning():
    assert all(m["reasoning"] == "" for m in target_messages(MSGS, cot=False) if m["role"] == "assistant")


def test_gold_apps():
    row = {"label": {"tool_calls": [{"name": "weather.get_forecast"}, {"name": "sys.ask_missing_info"}]}}
    assert gold_apps(row) == {"weather"}


def test_demos_never_share_app():
    pool = [("i1", {"weather"}, "w"), ("i2", {"banking", "sms"}, "b"), ("i3", {"alarm"}, "a"), ("i4", {"sms"}, "s")]
    for seed in range(20):
        got = pick_demos("x", {"sms", "tv"}, pool, 2, random.Random(seed))
        assert len(got) == 2 and "b" not in got and "s" not in got


def test_demos_never_come_from_the_target_sample():
    pool = [("x", set(), "own trace"), ("y", set(), "other")]
    for seed in range(20):
        assert pick_demos("x", set(), pool, 2, random.Random(seed)) == ["other"]


def test_gold_apps_counts_the_app_an_ask_targets():
    row = {"label": {"tool_calls": [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["x"]}}]}}
    assert gold_apps(row) == {"sms"}


def test_called_apps_reads_the_trajectory_not_gold():
    msgs = [{"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "contacts.search", "arguments": "{}"}},
                {"id": "2", "function": {"name": "sys.ask_missing_info", "arguments": '{"tool_name": "sms.send", "params": []}'}}]}]
    assert called_apps(msgs) == {"contacts", "sms"}


def test_demo_text_cot_switch():
    with_cot, no_cot = demo_text(MSGS, cot=True), demo_text(MSGS, cot=False)
    assert "mai mưa không" in no_cot and "weather.get_forecast" in no_cot and "nope.x" not in no_cot
    assert "r1" in with_cot and "r1" not in no_cot


def test_example_under_token_budget():
    tools = [{"type": "function", "function": {"name": f"t{i}", "parameters": {}}} for i in range(5)]
    demos = ["x " * 3000, "y " * 3000, "z " * 3000]
    ex = render_example("id1", "fewshot_cot", MSGS, tools, demos, random.Random(0),
                        count=lambda s: len(s.split()), budget=7000)
    sys_text = ex["messages"][0]["content"]
    assert "x x" in sys_text and "y y" in sys_text and "z z" not in sys_text  # 3rd demo would exceed 7000
    assert ex["train_from"] == 2 and ex["messages"][1]["content"] == "mai mưa không"
    assert sorted(t["function"]["name"] for t in ex["tools"]) == [f"t{i}" for i in range(5)]
    assert json.dumps(ex, ensure_ascii=False)


def test_variants_for_out_only():
    assert variants_for(True, True) == ("zeroshot_out", "fewshot_out")


def test_variants_for_teacher():
    assert len(variants_for(True, False)) == 4 and len(variants_for(False, False)) == 2
