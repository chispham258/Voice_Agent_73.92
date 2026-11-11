"""Evaluate ASR hypotheses against train audio_text.

    python scripts/asr_eval.py --split train --hyp hyps.jsonl [--turn final|all] [--by-length]

hyps.jsonl: one {"id", "turn", "text"} per line (scripts/run_asr.py); a line without "turn" is the final turn.
Only turns present in the file are scored. Keyword recall counts final turns only (gold args belong to them).
"""
import argparse
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.asr_metrics import asr_metrics, gold_keywords  # noqa: E402
from lifemate.asr import user_turns  # noqa: E402
from lifemate.data import load_json_stream, load_split  # noqa: E402

BUCKETS = [("<5s", 0, 5), ("5-10s", 5, 10), (">10s", 10, float("inf"))]


def report(name, items):
    refs, hyps, kws, _ = zip(*items)
    m = asr_metrics(list(refs), list(hyps), list(kws))
    print(f"{name:8s} n={len(items):5d}  WER {100 * m['wer']:6.2f}  CER {100 * m['cer']:6.2f}  "
          f"BLEU {m['bleu']:6.2f}  chrF {m['chrf']:6.2f}  kw-recall {100 * m['keyword_recall']:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--hyp", required=True, type=Path)
    ap.add_argument("--turn", choices=["final", "all"], default="final")
    ap.add_argument("--by-length", action="store_true")
    a = ap.parse_args()

    hyp = {(h["id"], h.get("turn", "final")): h["text"] for h in load_json_stream(a.hyp)}
    items = []  # (ref, hyp, keywords, wav path)
    for r in load_split(a.split):
        for k, path, ref in user_turns(r, a.split):
            if (r["id"], k) in hyp and (a.turn == "all" or k == "final"):
                items.append((ref, hyp[r["id"], k], gold_keywords(r) if k == "final" else [], path))
    report("all", items)
    if a.by_length:
        for name, lo, hi in BUCKETS:
            sel = []
            for it in items:
                with wave.open(str(it[3])) as w:
                    if lo <= w.getnframes() / w.getframerate() < hi:
                        sel.append(it)
            if sel:
                report(name, sel)


if __name__ == "__main__":
    main()
