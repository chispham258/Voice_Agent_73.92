"""SFT examples from teacher traces (design: docs/superpowers/specs/2026-11-01-neohorse-sft-design.md).

A trace's `messages` (lifemate.agent.run_agent) hold the system prompt, the dataset history, the current user
turn and the teacher's steps: assistant messages with `reasoning`, `raw_arguments` per call, and tool messages
with `rejected` for calls that failed validation. An example is the sequence with rejected calls removed; loss
goes on assistant messages from `train_from` on (the teacher's steps), never on history or tool results.
Variants (FLAN mix): {zero-shot, few-shot} x {CoT, output only}; few-shot demos are other kept samples rendered
as text in the system prompt, never from the target sample and never sharing an app (gold or called) with it.
"""
import json
import random

from lifemate.scorer import score_submission

DEMO_HEAD = "Ví dụ tham khảo (app khác, cùng quy tắc):"
VARIANTS = ("zeroshot_out", "zeroshot_cot", "fewshot_out", "fewshot_cot")


def variants_for(cot_ok: bool, out_only: bool) -> tuple[str, ...]:
    """Output-only runs (gold replay) have no reasoning, so an empty CoT must not pass as a real one."""
    return ("zeroshot_out", "fewshot_out") + (("zeroshot_cot", "fewshot_cot") if cot_ok and not out_only else ())


def kept_ids(sub_rows: list[dict], gold_rows: list[dict], split: str, min_score: float = 0.9) -> set[str]:
    """Rejection rule: state hash matches gold and sample score >= min_score (empty gold: only [] scores 1)."""
    per = score_submission(sub_rows, gold_rows, split)["per_sample"]
    return {p["id"] for p in per if p["score"] >= min_score and (p["hash_ok"] or p["kind"] == "empty")}


def _call_app(name: str, args: dict) -> str | None:
    """The app a call touches; an ask counts as the app of the tool it asks about."""
    if name.startswith("sys."):
        target = args.get("tool_name") if isinstance(args, dict) else None
        return target.split(".")[0] if isinstance(target, str) and "." in target else None
    return name.split(".")[0]


def gold_apps(row: dict) -> set[str]:
    return {a for c in row["label"]["tool_calls"] if (a := _call_app(c["name"], c.get("arguments") or {}))}


def called_apps(msgs: list[dict]) -> set[str]:
    """Apps a trajectory really called (a sample scoring >= 0.9 may hold calls gold does not)."""
    out = set()
    for m in msgs:
        for c in m.get("tool_calls") or []:
            args = c["function"]["arguments"]
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {}
            if a := _call_app(c["function"]["name"], args):
                out.add(a)
    return out


def _last_user(msgs: list[dict]) -> int:
    return max(i for i, m in enumerate(msgs) if m["role"] == "user")


def target_messages(msgs: list[dict], cot: bool) -> list[dict]:
    """Drop rejected calls (and steps left with no call and no text), strip trace-only fields."""
    start = _last_user(msgs) + 1
    rejected = {m["tool_call_id"] for m in msgs[start:] if m["role"] == "tool" and m.get("rejected")}
    out = [dict(m) for m in msgs[:start]]
    for m in msgs[start:]:
        if m["role"] == "tool":
            if m["tool_call_id"] not in rejected:
                out.append({k: v for k, v in m.items() if k != "rejected"})
            continue
        calls = [{k: v for k, v in c.items() if k != "raw_arguments"}
                 for c in m.get("tool_calls") or [] if c["id"] not in rejected]
        if m.get("tool_calls") and not calls and not (m.get("content") or "").strip():
            continue
        a = {"role": "assistant", "content": m.get("content") or "", "reasoning": (m.get("reasoning") or "") if cot else ""}
        if calls:
            a["tool_calls"] = calls
        out.append(a)
    return out


def demo_text(msgs: list[dict], cot: bool) -> str:
    """One kept trace as a compact text demonstration (current turn only)."""
    t = target_messages(msgs, cot)
    start = _last_user(t)
    lines = [f"Người dùng: {t[start]['content']}"]
    for m in t[start + 1:]:
        if m["role"] == "assistant":
            if cot and m["reasoning"]:
                lines.append(f"(Suy nghĩ: {m['reasoning'].strip()})")
            for c in m.get("tool_calls") or []:
                lines.append(f"Gọi {c['function']['name']} {c['function']['arguments']}")
            if m["content"].strip():
                lines.append(f"Trả lời: {m['content'].strip()}")
        else:
            lines.append(f"Kết quả: {m['content']}")
    return "\n".join(lines)


def pick_demos(target_id: str, target_apps: set[str], pool: list[tuple[str, set[str], object]], k: int,
               rng: random.Random) -> list:
    """pool: (sample id, apps, demo). Never a demo of the target sample itself or one sharing an app with it."""
    ok = [d for sid, apps, d in pool if sid != target_id and not apps & target_apps]
    return rng.sample(ok, min(k, len(ok)))


def render_example(sample_id: str, variant: str, msgs: list[dict], tools: list[dict], demos: list[str],
                   rng: random.Random, count, budget: int = 12000) -> dict:
    """msgs: target_messages output. Demos are added to the system prompt while the whole example fits `budget`
    tokens (count: str -> int). Tool order is shuffled per example (anti-memorisation)."""
    msgs = [dict(m) for m in msgs]
    size = lambda: count(json.dumps(msgs, ensure_ascii=False))  # noqa: E731
    kept = list(demos)
    while kept:
        sys_extra = "\n\n" + DEMO_HEAD + "\n\n" + "\n\n".join(kept)
        trial = msgs[0]["content"] + sys_extra
        if count(json.dumps([{**msgs[0], "content": trial}] + msgs[1:], ensure_ascii=False)) <= budget:
            msgs[0]["content"] = trial
            break
        kept.pop()
    assert size() > 0
    tools = list(tools)
    rng.shuffle(tools)
    return {"id": sample_id, "variant": variant, "messages": msgs, "tools": tools, "train_from": _last_user(msgs) + 1}
