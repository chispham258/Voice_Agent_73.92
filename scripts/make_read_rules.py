"""Build the read-rewrite drop table (lifemate/read_rewrite.py) from gold train reads.

    python scripts/make_read_rules.py --exclude-ids data_splits/dev_ids.txt --out configs/read_rules/train-nodev-r0.2.json
Leave out --exclude-ids for the final (full-train) table. --kind write builds the write_policy exempt table instead
(META_ARGS that gold fills in > --max-rate of a tool's calls; default rate 0.2 for both).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.data import load_catalog, load_split  # noqa: E402
from lifemate.read_rewrite import build_drop_table  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402
from lifemate.write_policy import build_exempt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-ids", type=Path)
    ap.add_argument("--max-rate", type=float, default=0.2)
    ap.add_argument("--min-n", type=int, default=5)
    ap.add_argument("--kind", choices=["read", "write"], default="read")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    skip = set(load_ids(a.exclude_ids)) if a.exclude_ids else set()
    rows = [r for r in load_split("train") if r["id"] not in skip]
    build = build_drop_table if a.kind == "read" else build_exempt
    table = build(rows, load_catalog("train"), a.max_rate, a.min_n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(table)} tools, {sum(map(len, table.values()))} args -> {a.out}")


if __name__ == "__main__":
    main()
