"""OpenAI-compatible chat client for a vLLM server, adapted to agent.ChatFn."""
import json
import os
from pathlib import Path

import openai

from lifemate.agent import ChatFn, ContextOverflow, DeadlineExceeded

BASE_URL = f"http://127.0.0.1:{os.environ.get('PORT', '8003')}/v1"


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def make_chat(cfg: dict, base_url: str = BASE_URL, client=None) -> ChatFn:
    client = client or openai.OpenAI(base_url=base_url, api_key="EMPTY", timeout=600)

    def chat(messages: list[dict], tools: list[dict], timeout: float | None = None, think: bool = True) -> dict:
        """think=False: this step without reasoning (agent fast path near the deadline), no thinking budget."""
        if not think:
            extra = {"chat_template_kwargs": {**cfg["chat_kwargs"], "enable_thinking": False}}
        else:
            extra = {"chat_template_kwargs": cfg["chat_kwargs"]}
        if think and cfg.get("thinking_token_budget"):
            extra["thinking_token_budget"] = cfg["thinking_token_budget"]  # vLLM forces the end of reasoning here
        kw = {"model": cfg["model"], "messages": messages, "temperature": 0, "seed": 0, "extra_body": extra}
        if tools:
            kw["tools"] = tools
        if cfg.get("max_tokens"):
            kw["max_tokens"] = cfg["max_tokens"]
        try:
            # no retries under a deadline: the openai client would otherwise resend a timed-out request twice
            c = client.with_options(timeout=timeout, max_retries=0) if timeout is not None else client
            r = c.chat.completions.create(**kw)
        except openai.APITimeoutError as e:
            if timeout is None:
                raise
            raise DeadlineExceeded(str(e)) from e
        except openai.BadRequestError as e:
            if "context length" in str(e) or "maximum context" in str(e):
                raise ContextOverflow(str(e)) from e
            raise
        msg = r.choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments} for c in msg.tool_calls or []]
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        return {"content": msg.content, "tool_calls": calls, "reasoning": reasoning,
                "usage": {"prompt_tokens": r.usage.prompt_tokens, "completion_tokens": r.usage.completion_tokens},
                "finish": r.choices[0].finish_reason}

    return chat
