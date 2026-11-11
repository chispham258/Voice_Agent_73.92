import json
from pathlib import Path

import httpx2 as httpx
import openai
import pytest

from lifemate.agent import ContextOverflow, DeadlineExceeded
from lifemate.llm import load_config, make_chat

EXPECTED = {
    "oc-qwen38-27b": ("Qwen/Qwen3.8-27B-FP8", "qwen3_coder", True),
    "neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull": ("models/neohorse-sft-v3-avg3", "qwen3_coder", True),
}


def test_configs_valid():
    files = {p.stem: p for p in Path("configs/llm").glob("*.json")}
    assert set(EXPECTED) <= set(files)  # experiment variants (-rule, -rr, ...) only need the required keys
    for f in files.values():
        assert {"model", "tool_parser", "reasoning_parser", "serve_args", "chat_kwargs", "max_tokens"} <= set(load_config(f))
    for name, (model, parser, think) in EXPECTED.items():
        cfg = load_config(files[name])
        assert cfg["model"] == model and cfg["tool_parser"] == parser
        assert cfg["chat_kwargs"].get("enable_thinking") == think


class _Raise:
    def __init__(self, exc):
        self.exc = exc
        self.chat = self
        self.completions = self

    def create(self, **kw):
        raise self.exc


def test_make_chat_maps_context_error():
    err = openai.BadRequestError("This model's maximum context length is 16384 tokens",
                                 response=httpx.Response(400, request=httpx.Request("POST", "http://x")), body=None)
    chat = make_chat({"model": "m", "chat_kwargs": {}, "max_tokens": 8}, client=_Raise(err))
    with pytest.raises(ContextOverflow):
        chat([{"role": "user", "content": "hi"}], [])


class _Capture:
    def __init__(self):
        self.kw = None
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.kw = kw
        raise RuntimeError("stop")


def test_make_chat_sends_thinking_budget():
    cap = _Capture()
    chat = make_chat({"model": "m", "chat_kwargs": {"enable_thinking": True}, "max_tokens": 2048,
                      "thinking_token_budget": 1024}, client=cap)
    with pytest.raises(RuntimeError):
        chat([{"role": "user", "content": "hi"}], [])
    assert cap.kw["extra_body"]["thinking_token_budget"] == 1024


def test_budget_configs_set_reasoning_config():
    cfg = load_config(Path("configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json"))
    assert cfg["thinking_token_budget"] == 512 and "--reasoning-config" in cfg["serve_args"]


class _Timeout:
    """Fake client: with_options records its kwargs, create raises a request timeout."""

    def __init__(self):
        self.options = None
        self.chat = self
        self.completions = self

    def with_options(self, **kw):
        self.options = kw
        return self

    def create(self, **kw):
        raise openai.APITimeoutError(request=httpx.Request("POST", "http://x"))


def test_chat_timeout_is_passed_without_retries_and_raises_deadline():
    client = _Timeout()
    chat = make_chat({"model": "m", "chat_kwargs": {}}, client=client)
    with pytest.raises(DeadlineExceeded):
        chat([], [], timeout=5.0)
    assert client.options == {"timeout": 5.0, "max_retries": 0}


def test_make_chat_without_thinking_drops_budget_and_disables_thinking():
    cap = _Capture()
    chat = make_chat({"model": "m", "chat_kwargs": {"enable_thinking": True}, "thinking_token_budget": 512}, client=cap)
    with pytest.raises(RuntimeError):
        chat([{"role": "user", "content": "hi"}], [], think=False)
    assert cap.kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
