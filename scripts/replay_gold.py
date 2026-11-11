"""Gold calls through the real agent loop -> a normal run directory for scripts/build_sft_data.py (output-only targets).

    python scripts/replay_gold.py --config configs/llm/oc-qwen38-27b.json --ids-file data_splits/sft_ids.txt \
        --exclude-kept data/sft/train.jsonl --out runs/gold-oracle [--hyp-file H --max-wer 0.08]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_oracle import run_one  # noqa: E402
from lifemate.data import load_catalog, load_json_stream, load_split  # noqa: E402
from lifemate.gold_replay import sample_wer, scripted_chat  # noqa: E402
from lifemate.llm import load_config  # noqa: E402
from lifemate.prompt import asr_texts, oracle_texts  # noqa: E402
from lifemate.read_rewrite import ReadRewriter  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402
from lifemate.write_policy import WritePolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path, help="teacher config (same prompt and rules as teacher traces)")
    ap.add_argument("--ids-file", required=True, type=Path)
    ap.add_argument("--exclude-kept", required=True, type=Path, help="SFT data whose ids already have a teacher trajectory")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--hyp-file", type=Path)
    ap.add_argument("--max-wer", type=float, default=0.08, help="with --hyp-file: keep samples whose final-turn WER is below this")
    a = ap.parse_args()

    gold = {r["id"]: r for r in load_split("train")}
    kept = {json.loads(line)["id"] for line in a.exclude_kept.read_text(encoding="utf-8").splitlines()}
    ids = [i for i in load_ids(a.ids_file) if i not in kept]
    texts, no_hyp, noisy = oracle_texts, 0, 0
    if a.hyp_file:
        hyps = {(h["id"], h["turn"]): h["text"] for h in load_json_stream(a.hyp_file)}
        texts = lambda item: asr_texts(item, hyps)  # noqa: E731
        no_hyp = sum((i, "final") not in hyps for i in ids)
        ids = [i for i in ids if (i, "final") in hyps]
        clean = [i for i in ids if sample_wer(gold[i]["audio_text"], hyps[(i, "final")]) < a.max_wer]
        noisy, ids = len(ids) - len(clean), clean

    catalog = load_catalog("train")
    cfg = load_config(a.config)
    assert not cfg.get("prompt_extra_file") and not cfg.get("fewshot"), "the replay prompt would differ from the config's"
    rewriter = ReadRewriter.from_file(catalog, cfg["read_rules"])
    wpolicy = WritePolicy.from_file(catalog, cfg["write_policy"])
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "submission.jsonl", "w", encoding="utf-8") as fs, open(a.out / "trace.jsonl", "w", encoding="utf-8") as ft:
        for i in ids:
            item = gold[i]
            sub, trace = run_one(item, "train", catalog, scripted_chat(item["label"]["tool_calls"]), texts, "", rewriter,
                                 wpolicy=wpolicy, mode=cfg.get("write_mode", "both"), hint=cfg.get("optional_hint", False),
                                 calendar=cfg.get("calendar", False))
            fs.write(json.dumps(sub, ensure_ascii=False) + "\n")
            ft.write(json.dumps(trace, ensure_ascii=False) + "\n")
    print(f"{len(ids)} samples -> {a.out}  excluded kept={len(kept)} no_hyp={no_hyp} wer>={a.max_wer}: {noisy}")


if __name__ == "__main__":
    main()
