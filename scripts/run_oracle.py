"""Oracle run: transcripts (audio_text, or ASR hyps with --hyp-file) -> agent -> ToolEnv, one submission line per sample.

    python scripts/run_oracle.py --config configs/llm/qwen3-2507.json --ids-file data_splits/dev_ids.txt --out runs/qwen3-2507 [--limit 20]

Needs a running server (scripts/serve_vllm.sh). Writes <out>/submission.jsonl and <out>/trace.jsonl.
"""
import argparse
import json
import sys
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.agent import run_agent  # noqa: E402
from lifemate.rename_aug import load_synonyms  # noqa: E402
from lifemate.rename_probe import RenamedEnv, probe_setup  # noqa: E402
from lifemate.fewshot import FewShot  # noqa: E402
from lifemate.data import load_catalog, load_json_stream, load_split, load_toolenv, tool_env  # noqa: E402
from lifemate.llm import load_config, make_chat  # noqa: E402
from lifemate.read_rewrite import ReadRewriter  # noqa: E402
from lifemate.write_policy import WritePolicy  # noqa: E402
from lifemate.prompt import asr_texts, build_messages, build_tools, oracle_texts  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402


def _rewrite_fn(item, rewriter, wpolicy):
    if not rewriter and not wpolicy:
        return None

    def fn(name, args):
        args = rewriter.rewrite(name, args, item) if rewriter else args
        return wpolicy.rewrite(name, args) if wpolicy else args
    return fn


def run_one(item, split, catalog, chat, texts=oracle_texts, extra="", rewriter=None, wpolicy=None, mode="both",
            hint=False, calendar=False, fewshot=None, deadline=None, keep_reasoning=False, fast_reserve=None, think_token_total=None,
            effect=False, probe_syn=None):
    """wpolicy + mode: write meta args hidden from the schema ("hide"), dropped from calls ("rewrite") or both.
    fewshot: FewShot retriever; its per-sample examples follow the static extra rules.
    deadline, keep_reasoning, fast_reserve: config deadline_sec, keep_reasoning, fast_reserve_sec, think_token_total; see lifemate.agent.run_agent.
    effect: config effect_label, read/write label on tool descriptions (lifemate.prompt.EFFECT_LABELS).
    probe_syn: overfit probe (lifemate/rename_probe.py): renamed catalog per sample, calls mapped back to real names."""
    tools = build_tools(item, catalog, policy=wpolicy if mode in ("hide", "both") else None, hint=hint, effect=effect)
    env = tool_env(split, item["id"])  # exactly one env per sample
    t0 = time.time()
    try:
        user_text, history_texts = texts(item)
        demos = ""
        if fewshot:
            shots = fewshot.text(item, user_text)
            if fewshot.at_end:
                demos = shots
            else:
                extra = "\n\n".join(x for x in (extra, shots) if x)
        msgs = build_messages(item, user_text, history_texts, extra=extra, calendar=calendar, demos=demos)
        rewrite = _rewrite_fn(item, rewriter, wpolicy if mode in ("rewrite", "both") else None)
        is_read = rewriter.is_read if rewriter else None
        agent_env = env
        if probe_syn is not None:
            msgs, tools, mapping = probe_setup(msgs, tools, probe_syn, seed=zlib.crc32(item["id"].encode()))
            agent_env, rewrite, is_read = RenamedEnv(env, mapping), mapping.wrap_rewrite(rewrite), mapping.wrap_is_read(is_read)
        stats = run_agent(agent_env, msgs, tools, chat, rewrite=rewrite, is_read=is_read, deadline=deadline,
                          keep_reasoning=keep_reasoning, fast_reserve=fast_reserve,
                          think_token_total=think_token_total)
    except Exception:
        stats = {"finish_reason": "error", "error": traceback.format_exc(limit=3)}
    stats["wall_sec"] = round(time.time() - t0, 2)
    sub = {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
    return sub, {"id": item["id"], **stats}


def load_done(out: Path) -> dict[str, dict]:
    """Finished samples of an earlier (possibly killed) run: id -> {"sub", "trace"}. Rewrites parts.jsonl without a
    torn last line (the next append would otherwise merge into it) and without failed samples, which are retried."""
    done = {}
    f = Path(out) / "parts.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d["trace"].get("finish_reason") != "error":
                done[d["sub"]["id"]] = d
        f.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in done.values()), encoding="utf-8")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--split", default="train")
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--hyp-file", type=Path, help="ASR hyps.jsonl from scripts/run_asr.py; default: oracle audio_text")
    ap.add_argument("--resume", action="store_true", help="skip ids already in <out>/parts.jsonl (killed long runs)")
    ap.add_argument("--rename-probe", type=Path, help="synonym table: overfit probe on a renamed catalog (lifemate/rename_probe.py)")
    a = ap.parse_args()

    rows = load_split(a.split)
    if a.ids_file:
        keep = set(load_ids(a.ids_file))
        rows = [r for r in rows if r["id"] in keep]
    rows = rows[:a.limit] if a.limit else rows
    catalog = load_catalog(a.split)
    cfg = load_config(a.config)
    chat = make_chat(cfg)
    extra = Path(cfg["prompt_extra_file"]).read_text(encoding="utf-8").strip() if cfg.get("prompt_extra_file") else ""
    rewriter = ReadRewriter.from_file(catalog, cfg["read_rules"]) if cfg.get("read_rules") else None
    wpolicy = WritePolicy.from_file(catalog, cfg["write_policy"]) if cfg.get("write_policy") else None
    wkw = {"wpolicy": wpolicy, "mode": cfg.get("write_mode", "both"), "hint": cfg.get("optional_hint", False),
           "calendar": cfg.get("calendar", False), "fewshot": FewShot.from_config(cfg, a.split),
           "deadline": cfg.get("deadline_sec"), "keep_reasoning": cfg.get("keep_reasoning", False),
           "fast_reserve": cfg.get("fast_reserve_sec"), "think_token_total": cfg.get("think_token_total"), "effect": cfg.get("effect_label", False),
           "probe_syn": load_synonyms(a.rename_probe) if a.rename_probe else None}
    texts = oracle_texts
    if a.hyp_file:
        hyps = {(h["id"], h["turn"]): h["text"] for h in load_json_stream(a.hyp_file)}
        texts = lambda item: asr_texts(item, hyps)  # noqa: E731
    load_toolenv(a.split)  # import the split's zaic_tools once, before threads start; no env: one per sample only

    a.out.mkdir(parents=True, exist_ok=True)
    done = load_done(a.out) if a.resume else {}
    if not a.resume:
        (a.out / "parts.jsonl").write_text("", encoding="utf-8")
    todo = [r for r in rows if r["id"] not in done]
    lock = threading.Lock()

    def one(r):
        sub, trace = run_one(r, a.split, catalog, chat, texts, extra, rewriter, **wkw)
        with lock, open(a.out / "parts.jsonl", "a", encoding="utf-8") as fp:
            fp.write(json.dumps({"sub": sub, "trace": trace}, ensure_ascii=False) + "\n")
        done[r["id"]] = {"sub": sub, "trace": trace}

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(one, todo))
    results = [(done[r["id"]]["sub"], done[r["id"]]["trace"]) for r in rows]
    with open(a.out / "submission.jsonl", "w", encoding="utf-8") as fs, open(a.out / "trace.jsonl", "w", encoding="utf-8") as ft:
        for sub, trace in results:
            fs.write(json.dumps(sub, ensure_ascii=False) + "\n")
            ft.write(json.dumps(trace, ensure_ascii=False) + "\n")
    finish = {}
    for _, t in results:
        finish[t["finish_reason"]] = finish.get(t["finish_reason"], 0) + 1
    print(f"{len(results)} samples -> {a.out}  finish={finish}")


if __name__ == "__main__":
    main()
