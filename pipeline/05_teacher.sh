#!/usr/bin/env bash
# Teacher trajectories: Qwen3.8-27B-FP8 (thinking, no budget) through the same agent harness as inference
# (read rewrite + write policy + calendar block, tables without dev ids), on every train id x {oracle, ft, stock} input.
# ~100 s/sample, 8 parallel workers on one 40 GB A100 -> about 17 h for 4635 runs. --resume: rerun after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
export PORT=${PORT:-8005}
CFG=configs/llm/oc-qwen38-27b.json
up() { curl -sf http://127.0.0.1:$PORT/health > /dev/null; }
GPU=${GPU:-0} GPU_UTIL=0.93 MAX_LEN=32768 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0} setsid scripts/serve_vllm.sh $CFG > runs/serve_teacher.log 2>&1 &
pg=$!
for _ in $(seq 1 240); do up && break; sleep 5; done
up || { echo "teacher server failed"; tail -20 runs/serve_teacher.log; kill -- -"$pg"; exit 1; }
run() {  # ids-file out [hyp-file]
  .venv/bin/python scripts/run_oracle.py --config $CFG --ids-file "$1" --out "$2" --workers 8 --resume ${3:+--hyp-file $3} 2>&1 | tail -1
}
# 1130 SFT ids (train minus dev minus held-out apps)
run data_splits/sft_ids.txt runs/teacher-oracle
run data_splits/sft_ids.txt runs/teacher-ft    runs/asr-gipformer1.5-ft-replay20-b8-train_nodev/hyps-punct.jsonl
run data_splits/sft_ids.txt runs/teacher-stock runs/asr-gipformer1.5-train_nodev/hyps.jsonl
# 415 dev + held-out ids (final full retrain uses every train id)
run data_splits/dev_plus_heldout_ids.txt runs/teacher415-oracle
run data_splits/dev_plus_heldout_ids.txt runs/teacher415-ft    runs/asr-full415/hyps-ft.jsonl
run data_splits/dev_plus_heldout_ids.txt runs/teacher415-stock runs/asr-full415/hyps-stock.jsonl
kill -- -"$pg"
