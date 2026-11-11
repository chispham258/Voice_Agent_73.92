#!/usr/bin/env bash
# SFT data v3: rejection-sampled teacher runs (state hash ok + score >= 0.9) in a FLAN-style variant mix, plus gold replay
# (gold calls replayed through the agent loop, output-only targets) for ids with no kept teacher run, then the T2 schema
# rename augmentation on ~1/3 of the records.  Expected: data/sft-full 11792 examples; data/sft-v3 11792, 3811 renamed.
set -eo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
T="runs/teacher-oracle runs/teacher-stock runs/teacher-ft runs/teacher415-oracle runs/teacher415-stock runs/teacher415-ft"
B=".venv-vllm/bin/python scripts/build_sft_data.py --full --config configs/llm/oc-qwen38-27b.json"
$B --runs $T --out data/sft-full-teacher/train.jsonl | tail -1 | cut -c1-300
G=".venv/bin/python scripts/replay_gold.py --config configs/llm/oc-qwen38-27b.json --ids-file data_splits/full_ids.txt --exclude-kept data/sft-full-teacher/train.jsonl"
$G --out runs/goldfull-oracle
$G --out runs/goldfull-ft --hyp-file runs/asr-full415/hyps-ft-all.jsonl --max-wer 0.08
$B --runs $T runs/goldfull-oracle runs/goldfull-ft --out-only-runs goldfull-oracle goldfull-ft --out data/sft-full/train.jsonl | tail -1
.venv-sft/bin/python scripts/augment_rename.py --src data/sft-full/train.jsonl --out data/sft-v3/train.jsonl \
  --syn configs/aug/name_synonyms.json --frac 0.333 --check
cat data/sft-v3/stats.json
