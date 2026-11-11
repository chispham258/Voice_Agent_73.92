"""WER of an ASR backend on a key/wav/txt manifest (normalised targets), e.g. the FLEURS-vi regression guard.

    .venv-sherpa/bin/python -m asr_train.eval_tsv --model gipformer1.5 --tsv data_asr/fleurs_vi_test/data.tsv --limit 300
"""
import argparse
import json
from pathlib import Path

from lifemate.asr import load_asr
from lifemate.asr_metrics import asr_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tsv", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    rows = [line.rstrip("\n").split("\t") for line in open(a.tsv, encoding="utf-8")][1:]
    rows = rows[:a.limit] if a.limit else rows
    asr = load_asr(a.model, a.device)
    hyps = []
    for i in range(0, len(rows), 16):
        hyps += asr([Path(w) for _, w, _ in rows[i:i + 16]])
    m = asr_metrics([t for _, _, t in rows], hyps)
    print(json.dumps({"model": a.model, "tsv": str(a.tsv), "n": len(rows), "wer": round(100 * m["wer"], 2),
                      "cer": round(100 * m["cer"], 2)}))


if __name__ == "__main__":
    main()
