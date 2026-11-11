"""Tool-calling loop: LLM proposes calls, schema-invalid ones are bounced back without touching the env.

Only calls that pass env.validate() reach env.call(), so the submission (env.get_tool_calls()) never holds a
rejected call. sys.ask_missing_info ends the turn (gold always puts it last).
Optional hooks: `rewrite(name, args) -> args` edits parsed arguments before validation (the model sees the edited
call in its history); with `is_read(name)`, a read identical to an earlier one is answered from cache and never
reaches the env (a repeated read is an unmatched call).
With `deadline` (seconds), no new LLM step starts once it is spent and each step gets the time left as its timeout;
calls already executed stay in the env, so a late sample keeps a valid partial submission instead of scoring 0 by timeout.
With `fast_reserve` (seconds, needs `deadline`), thinking steps get the time left minus the reserve; once a thinking
step times out, or less than the reserve is left, the remaining steps run without thinking (chat(..., think=False)),
the timed-out step is retried that way, and stats["fast"] is set.
With `think_token_total` (tokens), once the sample's completion tokens reach it, the remaining steps run without thinking
too: the same switch as fast_reserve, but by tokens, so it does not depend on GPU speed (A30 vs A100) or load.
"""
import json
import re
import time
from typing import Callable

ChatFn = Callable[[list[dict], list[dict]], dict]
_THINK = re.compile(r"<think>.*?</think>", re.S)
_TRACE_ONLY = ("reasoning", "raw_arguments", "rejected")  # kept in stats["messages"] for SFT, never sent to the server


def _for_server(messages: list[dict], keep_reasoning: bool = False) -> list[dict]:
    """keep_reasoning: earlier steps keep their reasoning (vLLM reads the field `reasoning`; the chat template renders
    it within the current turn), which is the context SFT examples are trained on; otherwise they show an empty think."""
    out = []
    for m in messages:
        reasoning = m.get("reasoning")
        m = {k: v for k, v in m.items() if k not in _TRACE_ONLY}
        if keep_reasoning and reasoning:
            m["reasoning"] = reasoning
        if m.get("tool_calls"):
            m["tool_calls"] = [{k: v for k, v in c.items() if k not in _TRACE_ONLY} for c in m["tool_calls"]]
        out.append(m)
    return out


class ContextOverflow(Exception):
    """The prompt no longer fits the model context."""


class DeadlineExceeded(Exception):
    """The LLM did not answer within the sample's remaining time."""


def _parse(arguments):
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def run_agent(env, messages: list[dict], tools: list[dict], chat: ChatFn, max_steps: int = 8,
              rewrite: Callable[[str, dict], dict] | None = None, is_read: Callable[[str], bool] | None = None,
              deadline: float | None = None, clock: Callable[[], float] = time.monotonic,
              keep_reasoning: bool = False, fast_reserve: float | None = None,
              think_token_total: int | None = None) -> dict:
    messages = list(messages)
    start = clock()
    read_cache = {}
    stats = {"finish_reason": "max_steps", "llm_calls": 0, "prompt_tokens_max": 0, "completion_tokens": 0, "rejected": 0,
             "messages": messages}  # the transcript, grown in place
    fast = False
    for _ in range(max_steps):
        reply = None
        while reply is None:  # at most twice: a thinking step that times out is retried once without thinking
            kw = {}
            if think_token_total is not None and not fast and stats["completion_tokens"] >= think_token_total:
                fast = stats["fast"] = True
            if deadline is not None:
                left = deadline - (clock() - start)
                if left <= 0:
                    stats["finish_reason"] = "deadline"
                    return stats
                kw["timeout"] = left
                if fast_reserve is not None:
                    if not fast and left <= fast_reserve:
                        fast = stats["fast"] = True
                    if not fast:
                        kw["timeout"] = left - fast_reserve
            if fast:
                kw["think"] = False
            try:
                reply = chat(_for_server(messages, keep_reasoning), tools, **kw)
            except ContextOverflow:
                stats["finish_reason"] = "context_overflow"
                return stats
            except DeadlineExceeded:
                if fast_reserve is None or fast:
                    stats["finish_reason"] = "deadline"
                    return stats
                fast = stats["fast"] = True
        stats["llm_calls"] += 1
        usage = reply.get("usage") or {}
        stats["prompt_tokens_max"] = max(stats["prompt_tokens_max"], usage.get("prompt_tokens", 0))
        stats["completion_tokens"] += usage.get("completion_tokens", 0)
        calls = reply.get("tool_calls") or []
        content = _THINK.sub("", reply.get("content") or "").strip()
        if not calls:
            messages.append({"role": "assistant", "content": content, "reasoning": reply.get("reasoning")})
            stats["finish_reason"] = "stop"
            return stats
        parsed, shown = [], []
        for c in calls:
            args = _parse(c["arguments"])
            new = rewrite(c["name"], args) if args is not None and rewrite else args
            parsed.append(new)
            shown.append(c["arguments"] if new == args else json.dumps(new, ensure_ascii=False))
        messages.append({"role": "assistant", "content": content, "reasoning": reply.get("reasoning"), "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": a},
             "raw_arguments": c["arguments"]}
            for c, a in zip(calls, shown)]})
        asked = False
        for c, args in zip(calls, parsed):
            rejected = False
            key = json.dumps([c["name"], args], sort_keys=True, ensure_ascii=False)
            if args is None:
                result, rejected = {"ok": False, "error": "arguments không phải JSON object"}, True
            elif is_read and is_read(c["name"]) and key in read_cache:
                result = read_cache[key]
                stats["cached_reads"] = stats.get("cached_reads", 0) + 1
            else:
                check = env.validate(c["name"], args)
                if not check["ok"]:
                    stats["rejected"] += 1
                    result, rejected = {"ok": False, "error": check["error"]}, True
                else:
                    result = env.call(c["name"], args)
                    asked = asked or c["name"] == "sys.ask_missing_info"
                    if is_read and is_read(c["name"]):
                        read_cache[key] = result
            msg = {"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result, ensure_ascii=False)}
            messages.append({**msg, "rejected": True} if rejected else msg)
        if asked:
            stats["finish_reason"] = "ask"
            return stats
    return stats
