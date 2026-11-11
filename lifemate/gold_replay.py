"""Gold calls as a scripted ChatFn, so SFT targets come from the real agent loop (same prompt, rewrites and tool results as
teacher traces). Design: docs/superpowers/specs/2026-11-03-sft-v2-gold-replay-design.md."""
import json

from rapidfuzz.distance import Levenshtein

from lifemate.agent import ChatFn
from lifemate.asr_metrics import normalize_text

FINAL_ACT = "Xong rồi ạ."
FINAL_EMPTY = "Không thực hiện thao tác nào."


def scripted_chat(calls: list[dict]) -> ChatFn:
    """One gold call per step, then the final text (sys.ask_missing_info ends the turn before it is reached)."""
    todo = iter(enumerate(calls))
    final = FINAL_ACT if calls else FINAL_EMPTY

    def chat(messages: list[dict], tools: list[dict], timeout: float | None = None) -> dict:
        step = next(todo, None)
        if step is None:
            return {"content": final, "tool_calls": [], "reasoning": None, "usage": {}}
        i, c = step
        args = json.dumps(c.get("arguments") or {}, ensure_ascii=False)
        return {"content": "", "reasoning": None, "usage": {},
                "tool_calls": [{"id": f"gold_{i}", "name": c["name"], "arguments": args}]}

    return chat


def sample_wer(ref: str, hyp: str) -> float:
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    return Levenshtein.distance(r, h) / max(1, len(r))
