"""Score a submission on a labelled split with the local re-implementation of the official formula.

    python scripts/score.py --split train --submission submission.jsonl [--ids-file ids.txt] [--out per_sample.jsonl]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.data import load_json_stream, load_split  # noqa: E402
from lifemate.scorer import score_submission  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--submission", required=True, type=Path)
    ap.add_argument("--ids-file", type=Path, help="score only these ids (one per line)")
    ap.add_argument("--out", type=Path, help="write per-sample results as JSONL")
    a = ap.parse_args()

    gold = load_split(a.split)
    if a.ids_file:
        keep = set(a.ids_file.read_text().split())
        gold = [g for g in gold if g["id"] in keep]
    res = score_submission(load_json_stream(a.submission), gold, a.split)

    by_kind = defaultdict(list)
    for p in res["per_sample"]:
        by_kind[p["kind"]].append(p)
    print(f"score {res['score']:.2f}  (n={res['n']})")
    for k, ps in sorted(by_kind.items()):
        print(f"  {k:6s} n={len(ps):5d}  score {100 * sum(p['score'] for p in ps) / len(ps):6.2f}  hash_ok {sum(p['hash_ok'] for p in ps)}")
    flagged = sum(p["hash_mismatch_vs_submitted"] for p in res["per_sample"])
    if flagged:
        print(f"  warning: {flagged} submitted state_hash differ from replay")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for p in res["per_sample"]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
