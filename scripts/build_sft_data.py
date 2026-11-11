"""Teacher runs -> FLAN-mix SFT examples (lifemate/sft_data.py).

    python scripts/build_sft_data.py --config configs/llm/oc-qwen38-27b-b512.json \
        --runs runs/teacher-oracle runs/teacher-stock runs/teacher-ft [...-try2] --out data/sft/train.jsonl

Each run dir holds submission.jsonl + trace.jsonl from scripts/run_oracle.py. Dev and held-out ids are refused unless --full.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.data import load_catalog, load_json_stream, load_split  # noqa: E402
from lifemate.llm import load_config  # noqa: E402
from lifemate.prompt import build_tools  # noqa: E402
from lifemate.sft_data import called_apps, demo_text, gold_apps, kept_ids, pick_demos, render_example, target_messages, variants_for  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402
from lifemate.write_policy import WritePolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path, help="teacher config (tool schema policy as at run time)")
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--out-only-runs", nargs="*", default=[], help="run dir names without reasoning (gold replay): output-only variants")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--full", action="store_true", help="final retrain on all train ids: dev and held-out ids allowed (no eval set left)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--tokenizer", default="TokenRhythm/NeoHorse-1-4B")
    ap.add_argument("--budget", type=int, default=12000, help="max tokens per example (prompt + target)")
    ap.add_argument("--cot-max", type=int, default=512, help="max reasoning tokens per step for CoT variants")
    ap.add_argument("--min-score", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effect-label", action="store_true", help="read/write label on tool descriptions (inference config effect_label)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    count = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
    banned = set() if a.full else set(load_ids("data_splits/dev_ids.txt")) | set(load_ids("data_splits/heldout_apps_ids.txt"))
    gold = {r["id"]: r for r in load_split(a.split)}
    catalog = load_catalog(a.split)
    cfg = load_config(a.config)
    wp = WritePolicy.from_file(catalog, cfg["write_policy"]) if cfg.get("write_policy") else None
    hide = wp if cfg.get("write_mode", "both") in ("hide", "both") else None

    cands, stats = [], Counter()
    for run in a.runs:
        subs = list(load_json_stream(run / "submission.jsonl"))
        traces = {t["id"]: t for t in load_json_stream(run / "trace.jsonl")}
        assert not banned & {s["id"] for s in subs}, f"{run} holds dev/held-out ids"
        keep = kept_ids(subs, [gold[s["id"]] for s in subs], a.split, a.min_score)
        stats[f"{run.name}:samples"] += len(subs)
        stats[f"{run.name}:kept"] += len(keep)
        for sid in sorted(keep):
            msgs = traces[sid].get("messages")
            if msgs:
                cands.append((sid, run.name, msgs))

    rng = random.Random(a.seed)
    pool_cot = [(sid, gold_apps(gold[sid]) | called_apps(m), demo_text(m, cot=True)) for sid, run, m in cands if run not in a.out_only_runs]
    pool_out = [(sid, gold_apps(gold[sid]) | called_apps(m), demo_text(m, cot=False)) for sid, _, m in cands]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for sid, run, msgs in cands:
            item = gold[sid]
            tools = build_tools(item, catalog, policy=hide, hint=cfg.get("optional_hint", False), effect=a.effect_label)
            steps = [count(m.get("reasoning") or "") for m in msgs if m["role"] == "assistant"]
            cot_ok = max(steps, default=0) <= a.cot_max
            apps = gold_apps(item) | called_apps(msgs)
            for variant in variants_for(cot_ok, run in a.out_only_runs):
                cot = variant.endswith("cot")
                demos = pick_demos(sid, apps, pool_cot if cot else pool_out, rng.randint(1, 3), rng) if variant.startswith("few") else []
                ex = render_example(sid, variant, target_messages(msgs, cot), tools, demos, rng, count, a.budget)
                ex["source"] = run
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                n += 1
                stats[f"variant:{variant}"] += 1
                kind = "empty" if not item["label"]["tool_calls"] else "ask" if "sys.ask_missing_info" in {c["name"] for c in item["label"]["tool_calls"]} else "act"
                stats[f"kind:{kind}"] += 1
            stats["cot_dropped"] += not cot_ok
    stats["examples"] = n
    (a.out.parent / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=1), encoding="utf-8")
    print(json.dumps(dict(sorted(stats.items()))))


if __name__ == "__main__":
    main()
