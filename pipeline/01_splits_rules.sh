#!/usr/bin/env bash
# Dev split + rule tables. All outputs are already committed (data_splits/, configs/read_rules/): this stage only proves
# they are reproducible from data/train+public_test (exit 1 if a regenerated file differs).
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
P=.venv/bin/python
$P scripts/make_dev_split.py --out "$T/dev_ids.txt"                    # 308 ids, stratified by act/ask/empty, seed 2026
$P scripts/make_read_rules.py --out "$T/train-full-r0.2.json"          # read rewrite table on all 1545 train ids (used at inference)
$P scripts/make_read_rules.py --exclude-ids data_splits/dev_ids.txt --out "$T/train-nodev-r0.2.json"   # teacher runs
$P scripts/make_read_rules.py --kind write --exclude-ids data_splits/dev_ids.txt --out "$T/write-exempt-nodev-r0.2.json"
cmp "$T/dev_ids.txt" data_splits/dev_ids.txt
for f in train-full-r0.2 train-nodev-r0.2 write-exempt-nodev-r0.2; do cmp "$T/$f.json" "configs/read_rules/$f.json"; done
echo "splits + rule tables reproduced"
