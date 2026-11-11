"""Transcribe every user turn (history + final) of a split with one ASR backend.

    python scripts/run_asr.py --model phowhisper-large --ids-file data_splits/dev_ids.txt --out runs/asr-phowhisper-large [--batch 16]
    python scripts/run_asr.py --model phowhisper-large --ids-file ... --out runs/asr-lat-phowhisper-large --per-sample --limit 50

Writes <out>/hyps.jsonl ({"id", "turn", "text"} per turn) and <out>/timing.json. --per-sample transcribes one
sample's turns per call, the way inference runs, and reports per-sample seconds p50/p95/max.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.asr import load_asr, user_turns  # noqa: E402
from lifemate.data import load_split  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--per-sample", action="store_true")
    a = ap.parse_args()

    rows = load_split(a.split)
    if a.ids_file:
        keep = set(load_ids(a.ids_file))
        rows = [r for r in rows if r["id"] in keep]
    rows = rows[:a.limit] if a.limit else rows
    turns = [(r["id"], k, p) for r in rows for k, p, _ in user_turns(r, a.split)]
    audio_sec = sum(sf.info(str(p)).duration for _, _, p in turns if p.is_file())

    t0 = time.time()
    asr = load_asr(a.model)
    load_sec = time.time() - t0
    asr([turns[0][2]])  # warm-up (CUDA kernels, allocator)

    texts, per = {}, []
    t0 = time.time()
    if a.per_sample:
        for r in rows:
            mine = [(i, k, p) for i, k, p in turns if i == r["id"]]
            s = time.time()
            for (i, k, _), t in zip(mine, asr([p for _, _, p in mine])):
                texts[i, k] = t
            per.append(time.time() - s)
    else:  # length-sorted batches: less padding waste
        order = sorted(turns, key=lambda x: sf.info(str(x[2])).frames if x[2].is_file() else 0)
        for b in range(0, len(order), a.batch):
            chunk = order[b:b + a.batch]
            for (i, k, _), t in zip(chunk, asr([p for _, _, p in chunk])):
                texts[i, k] = t
    total = time.time() - t0

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "hyps.jsonl", "w", encoding="utf-8") as f:
        for i, k, _ in turns:
            f.write(json.dumps({"id": i, "turn": k, "text": texts[i, k]}, ensure_ascii=False) + "\n")
    timing = {"model": a.model, "samples": len(rows), "turns": len(turns), "total_audio_sec": round(audio_sec, 1),
              "load_sec": round(load_sec, 1), "total_sec": round(total, 1), "rtf": round(total / audio_sec, 4)}
    if per:
        timing.update({f"sample_sec_{q}": round(float(np.percentile(per, v)), 3) for q, v in (("p50", 50), ("p95", 95))},
                      sample_sec_max=round(max(per), 3))
    json.dump(timing, open(a.out / "timing.json", "w"), indent=1)
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
