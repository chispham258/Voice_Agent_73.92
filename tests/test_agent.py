import json

from lifemate.agent import ContextOverflow, DeadlineExceeded, _for_server, run_agent
from lifemate.data import tool_env

FORECAST = {"name": "weather.get_forecast", "arguments": json.dumps({"date": "2026-11-29"})}
ASK = {"name": "sys.ask_missing_info", "arguments": json.dumps({"tool_name": "sms.send", "params": ["contact_id"]})}


class FakeChat:
    """Replays scripted replies; each reply is a list of calls (or a dict reply). Records the messages it saw."""

    def __init__(self, script, loop_last=False):
        self.script, self.loop_last, self.seen = list(script), loop_last, []

    def __call__(self, messages, tools, **kw):
        self.seen.append(json.loads(json.dumps(messages)))
        if not self.script:
            return {"content": "xong", "tool_calls": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}
        step = self.script[0] if self.loop_last and len(self.script) == 1 else self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, dict):
            return step
        calls = [{"id": f"c{i}", **c} for i, c in enumerate(step)]
        return {"content": "", "tool_calls": calls, "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def run(script, **kw):
    env = tool_env("train", "train_0001")
    chat = FakeChat(script, **kw)
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat)
    return env, res, chat


def test_runs_calls_and_stops():
    env, res, _ = run([[FORECAST]])
    assert [c["name"] for c in env.get_tool_calls()] == ["weather.get_forecast"]
    assert res["finish_reason"] == "stop" and res["llm_calls"] == 2


def test_bad_json_args_not_executed():
    env, _, chat = run([[{"name": "weather.get_forecast", "arguments": "{oops"}]])
    assert env.get_tool_calls() == []
    assert "JSON" in chat.seen[1][-1]["content"]


def test_invalid_call_not_in_submission():
    env, res, _ = run([[{"name": "nope.tool", "arguments": "{}"}]])
    assert env.get_tool_calls() == [] and res["rejected"] == 1


def test_ask_stops_loop():
    env, res, _ = run([[ASK], [FORECAST]])
    assert [c["name"] for c in env.get_tool_calls()] == ["sys.ask_missing_info"]
    assert res["finish_reason"] == "ask"


def test_max_steps_stops():
    env, res, _ = run([[FORECAST]], loop_last=True)
    assert res["llm_calls"] == 8 and res["finish_reason"] == "max_steps"
    assert len(env.get_tool_calls()) == 8


def test_context_overflow_keeps_calls():
    env, res, _ = run([[FORECAST], ContextOverflow("too long")])
    assert len(env.get_tool_calls()) == 1 and res["finish_reason"] == "context_overflow"


def test_think_stripped_from_history():
    reply = {"content": "<think>x</think>ok", "tool_calls": [{"id": "c0", **FORECAST}],
             "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    _, _, chat = run([reply])
    assistant = [m for m in chat.seen[1] if m["role"] == "assistant"][-1]
    assert assistant["content"] == "ok"


def test_usage_accumulated():
    _, res, _ = run([[FORECAST]])
    assert res["prompt_tokens_max"] == 100 and res["completion_tokens"] == 21


def _drop_date_on_forecast(name, args):
    return {k: v for k, v in args.items() if not (name == "weather.get_forecast" and k == "location")}


def _is_read(name):
    return name == "weather.get_forecast"


def test_read_rewrite_applied_and_shown_to_model():
    call = {"name": "weather.get_forecast", "arguments": json.dumps({"date": "2026-11-29", "location": "Đà Nẵng"})}
    env = tool_env("train", "train_0001")
    chat = FakeChat([[call]])
    run_agent(env, [{"role": "user", "content": "x"}], [], chat, rewrite=_drop_date_on_forecast, is_read=_is_read)
    assert env.get_tool_calls()[0]["arguments"] == {"date": "2026-11-29"}
    sent = [m for m in chat.seen[1] if m["role"] == "assistant"][-1]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(sent) == {"date": "2026-11-29"}


def test_duplicate_read_served_from_cache():
    env = tool_env("train", "train_0001")
    chat = FakeChat([[FORECAST], [FORECAST]])
    run_agent(env, [{"role": "user", "content": "x"}], [], chat, is_read=_is_read)
    assert len(env.get_tool_calls()) == 1
    tool_msgs = [m for m in chat.seen[2] if m["role"] == "tool"]
    assert tool_msgs[0]["content"] == tool_msgs[1]["content"]


def _reply(calls, reasoning, content=""):
    return {"content": content, "reasoning": reasoning, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "tool_calls": [{"id": f"c{i}", **c} for i, c in enumerate(calls)]}


def test_trace_keeps_reasoning_and_final_turn():
    _, res, chat = run([_reply([FORECAST], "r1"), _reply([], "r2", "xong")])
    msgs = res["messages"]
    assert msgs[-1] == {"role": "assistant", "content": "xong", "reasoning": "r2"}
    assert [m for m in msgs if m["role"] == "assistant"][0]["reasoning"] == "r1"
    assert all("reasoning" not in m for m in chat.seen[1])  # trace-only fields never reach the server


def test_trace_marks_rejected_and_raw_args():
    env = tool_env("train", "train_0001")
    raw = json.dumps({"date": "2026-11-29", "limit": 3})
    chat = FakeChat([_reply([{"name": "weather.get_forecast", "arguments": raw}, {"name": "nope.tool", "arguments": "{}"}], "r")])
    drop = lambda name, a: {k: v for k, v in a.items() if k != "limit"}  # noqa: E731
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, rewrite=drop)
    a = [m for m in res["messages"] if m["role"] == "assistant"][0]
    assert a["tool_calls"][0]["raw_arguments"] == raw
    assert json.loads(a["tool_calls"][0]["function"]["arguments"]) == {"date": "2026-11-29"}
    tools = [m for m in res["messages"] if m["role"] == "tool"]
    assert "rejected" not in tools[0] and tools[1]["rejected"] is True
    assert all("raw_arguments" not in c for m in chat.seen[-1] for c in m.get("tool_calls") or [])


class _Clock:
    """Advances `step` seconds on each read."""

    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


def _run_deadline(script, deadline, step=10.0):
    env = tool_env("train", "train_0001")
    chat = FakeChat(script)
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, deadline=deadline, clock=_Clock(step))
    return env, res, chat


def test_deadline_stops_before_next_llm_call_and_keeps_executed_calls():
    # clock reads: start=10, before step 1=20 (10s used), before step 2=30 (20s used >= 15)
    env, res, chat = _run_deadline([[FORECAST], [FORECAST]], deadline=15)
    assert res["finish_reason"] == "deadline"
    assert res["llm_calls"] == 1 and len(chat.seen) == 1
    assert [c["name"] for c in env.get_tool_calls()] == ["weather.get_forecast"]


def test_deadline_passes_remaining_time_to_chat():
    env = tool_env("train", "train_0001")
    seen = []

    def chat(messages, tools, timeout=None):
        seen.append(timeout)
        return {"content": "xong", "tool_calls": [], "usage": {}}

    run_agent(env, [{"role": "user", "content": "x"}], [], chat, deadline=25, clock=_Clock(10.0))
    assert seen == [15.0]  # 25 - 10 used


def test_chat_raising_deadline_exceeded_keeps_executed_calls():
    env, res, _ = _run_deadline([[FORECAST], DeadlineExceeded("late")], deadline=100, step=1.0)
    assert res["finish_reason"] == "deadline" and res["llm_calls"] == 1
    assert [c["name"] for c in env.get_tool_calls()] == ["weather.get_forecast"]


def test_no_deadline_calls_chat_without_timeout():
    env = tool_env("train", "train_0001")
    res = run_agent(env, [{"role": "user", "content": "x"}], [],
                    lambda m, t: {"content": "xong", "tool_calls": [], "usage": {}})  # no timeout parameter
    assert res["finish_reason"] == "stop"


def test_keep_reasoning_sends_earlier_steps_with_the_field_vllm_reads():
    msgs = [{"role": "assistant", "content": "", "reasoning": "r1", "tool_calls": [
        {"id": "1", "function": {"name": "a.b", "arguments": "{}"}, "raw_arguments": "{}"}]}]
    assert "reasoning" not in _for_server(msgs)[0]
    out = _for_server(msgs, keep_reasoning=True)[0]
    assert out["reasoning"] == "r1"
    assert "raw_arguments" not in out["tool_calls"][0]


class _Recorder(FakeChat):
    """FakeChat that records (timeout, think) per call."""

    def __init__(self, script):
        super().__init__(script)
        self.calls = []

    def __call__(self, messages, tools, timeout=None, think=True):
        self.calls.append((timeout, think))
        return super().__call__(messages, tools)


def _run_fast(script, deadline, reserve, step=10.0):
    env = tool_env("train", "train_0001")
    chat = _Recorder(script)
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, deadline=deadline, clock=_Clock(step),
                    fast_reserve=reserve)
    return env, res, chat


def test_fast_reserve_caps_thinking_step_timeout():
    _, _, chat = _run_fast([], deadline=25, reserve=5)
    assert chat.calls == [(10.0, True)]  # 25 - 10 used - 5 reserved


def test_fast_reserve_retries_timed_out_step_without_thinking():
    env, res, chat = _run_fast([[FORECAST], DeadlineExceeded("late"), [FORECAST]], deadline=100, reserve=20, step=1.0)
    assert [t for _, t in chat.calls] == [True, True, False, False]
    assert res["fast"] is True and res["llm_calls"] == 3
    assert [c["name"] for c in env.get_tool_calls()] == ["weather.get_forecast"] * 2


def test_fast_reserve_switches_when_time_left_is_below_reserve():
    # start=10; step 1 at 20 (left 15 > 10: think, timeout 5); step 2 at 30 (left 5 <= 10: no think, timeout 5)
    _, res, chat = _run_fast([[FORECAST]], deadline=25, reserve=10)
    assert chat.calls == [(5.0, True), (5.0, False)]
    assert res["finish_reason"] == "stop"


def test_no_fast_reserve_never_passes_think():
    env = tool_env("train", "train_0001")
    res = run_agent(env, [{"role": "user", "content": "x"}], [],
                    lambda m, t, timeout=None: {"content": "xong", "tool_calls": [], "usage": {}}, deadline=30)
    assert res["finish_reason"] == "stop" and "fast" not in res


def _step600():
    return {"content": "", "tool_calls": [{"id": "c0", **FORECAST}], "usage": {"prompt_tokens": 100, "completion_tokens": 600}}


def test_token_budget_switches_to_no_think_after_total():
    env = tool_env("train", "train_0001")
    chat = _Recorder([_step600(), _step600()])
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, think_token_total=1000)
    assert [t for _, t in chat.calls] == [True, True, False]  # 0, 600 < 1000 think; 1200 >= 1000 no think
    assert res["fast"] is True and res["finish_reason"] == "stop"


def test_token_budget_without_deadline_passes_no_timeout():
    env = tool_env("train", "train_0001")
    chat = _Recorder([_step600(), _step600()])
    run_agent(env, [{"role": "user", "content": "x"}], [], chat, think_token_total=1000)
    assert [to for to, _ in chat.calls] == [None, None, None]


def test_token_budget_never_reached_keeps_thinking():
    env = tool_env("train", "train_0001")
    chat = _Recorder([_step600()])
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, think_token_total=5000)
    assert [t for _, t in chat.calls] == [True, True] and "fast" not in res


def test_token_budget_with_fast_reserve_keeps_time_switch():
    # budget never reached; time-based switch still applies (same timeline as the reserve test above)
    env = tool_env("train", "train_0001")
    chat = _Recorder([[FORECAST]])
    res = run_agent(env, [{"role": "user", "content": "x"}], [], chat, deadline=25, clock=_Clock(10.0),
                    fast_reserve=10, think_token_total=5000)
    assert chat.calls == [(5.0, True), (5.0, False)] and res["fast"] is True
