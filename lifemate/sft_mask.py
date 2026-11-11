"""Loss masks for SFT examples (lifemate/sft_data.py): only assistant turns from `train_from` on are trained.

`render(msgs, gen)` is the chat template as text (gen = add_generation_prompt). An assistant turn's span is
[len(render(msgs[:i], gen=True)), len(render(msgs[:i + 1]))) inside render(all). A template whose renderings
are not prefixes of each other (e.g. one that rewrites earlier turns) yields None and the example is skipped.
"""
import json


def to_template_messages(msgs: list[dict]) -> list[dict]:
    """Trace format -> HF chat-template format: reasoning -> reasoning_content, JSON-string args -> dict."""
    out = []
    for m in msgs:
        m = dict(m)
        if m["role"] == "assistant":
            m["reasoning_content"] = m.pop("reasoning", "") or ""
            if m.get("tool_calls"):
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])
                                                      if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                                   for c in m["tool_calls"]]
        out.append(m)
    return out


def assistant_spans(render, msgs: list[dict], train_from: int) -> list[tuple[int, int]] | None:
    full = render(msgs)
    spans = []
    for i in range(train_from, len(msgs)):
        if msgs[i]["role"] != "assistant":
            continue
        start_text, end_text = render(msgs[:i], True), render(msgs[:i + 1])
        if not full.startswith(start_text) or not full.startswith(end_text) or len(end_text) < len(start_text):
            return None
        spans.append((len(start_text), len(end_text)))
    return spans


def keep_positions(labels: list[int]) -> list[int]:
    """Positions whose logits are needed: token p (label != -100) is predicted from position p - 1."""
    return [p - 1 for p, t in enumerate(labels) if t != -100 and p > 0]
