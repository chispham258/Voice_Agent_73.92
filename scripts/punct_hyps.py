"""Restore case + punctuation on an ASR hyps.jsonl (lifemate/punct.py); needs torch + transformers (.venv-quan).

    .venv-quan/bin/python scripts/punct_hyps.py --model models/punct-xlmr --hyps runs/asr-X/hyps.jsonl --out runs/asr-X/hyps-punct.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.punct import load_punct  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--hyps", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.hyps, encoding="utf-8")]
    restore = load_punct(a.model, a.device)
    t0 = time.time()
    texts = restore([r["text"].lower() for r in rows])
    with open(a.out, "w", encoding="utf-8") as f:
        for r, t in zip(rows, texts):
            f.write(json.dumps(r | {"text": t}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} turns, {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
