English | [Tiếng Việt](TUTORIAL.vi.md) | [README (EN)](../README.md) | [README (VI)](../README.vi.md)

# LifeMate Reproduction Tutorial — Zalo AI Challenge 2026 (Public LB 73.92)

This guide walks through reproducing the public LB **73.92** submission (`2026-11-09-05-gipformer15ft-b8-punct-sft-v3-avg3-keepr-d13.7-fast3-rrfull-seq`, sha256 `319ebd74ca2f…`) end-to-end from competition data to `submission.jsonl` and the offline Docker image.

> [!TIP]
> **Fast path:** If you only want to run inference or build the Docker image, download the pre-trained weights from Hugging Face in [Download Pre-trained Weights](#6-download-pre-trained-weights-fast-path) and skip Steps 2–7.

## 1. Hardware & Scope

- **Reference hardware:** 1× NVIDIA A100-PCIE 40 GB, 16+ CPU cores.
- **VRAM requirement:** Teacher `Qwen/Qwen3.8-27B-FP8` requires ~37 GB VRAM at `MAX_LEN=32768`.
- **End-to-end runtime:** ~35–40 hours on 1× A100 40 GB.
- **Prerequisites:** `uv`, CUDA 12.8-compatible NVIDIA driver, `hf` CLI (for downloading weights).

## 2. Repository Structure

```text
lifemate/        Core library: data/ToolEnv, agent, prompt, read_rewrite, write_policy, sft_data, rename_aug, scorer, asr, punct
scripts/         Step-by-step CLIs (run_asr, punct_hyps, run_oracle, build_sft_data, replay_gold, augment_rename, train_sft, ...)
asr_train/       gipformer fine-tuning + ONNX export (icefall), punct-xlmr training
configs/         llm/ (teacher + submission configs), read_rules/, sft/ (LoRA), aug/ (synonym table)
data_splits/     Fixed ID lists: dev (308), held-out apps (107), sft (1130), train_nodev (1237), full (1545)
pipeline/        00..08: sequential scripts to reproduce everything
docker/          Dockerfile + offline grading entrypoint (/data -> /result/submission.jsonl)
tests/           pytest suite (184 passed, 6 skipped)
```

## 3. Competition Data Setup

1. Unpack the competition data (v3.2.0) into `data/train+public_test/` with `train/`, `public_test/`, `*_tools_catalog.json`, and `zaic_tools/`.
2. **Strict rules:** Never modify `zaic_tools/` or `*_environment/`, and never read files inside `*_environment/`.

## 4. Pipeline Overview (Steps 0–8)

Run all commands from the repository root. Use `GPU=<id>` to select the GPU.

| Step | Command | Main Output | Time (A100 40GB) |
|---|---|---|---|
| 0 | `pipeline/00_envs.sh` | 6 venvs + `third_party/icefall` | ~20 min |
| 1 | `pipeline/01_splits_rules.sh` | Verifies `dev_ids.txt` and 3 `configs/read_rules/*` tables | ~1 min |
| 2 | `GPU=0 pipeline/02_asr_finetune.sh` | `models/gipformer1.5-ft-replay20/onnx` | ~40 min + FLEURS/VIVOS download |
| 3 | `GPU=0 pipeline/03_punct.sh` | `models/punct-xlmr` | < 1 h |
| 4 | `GPU=0 pipeline/04_asr_hyps.sh` | Train ASR transcripts (`ft` + `stock`), `runs/asr-full415/` | ~30 min |
| 5 | `GPU=0 pipeline/05_teacher.sh` | `runs/teacher{,415}-{oracle,ft,stock}/` | ~17 h |
| 6 | `pipeline/06_sft_data.sh` | `data/sft-full/` (11,792 examples), `data/sft-v3/` (3,811 renamed) | ~30 min (CPU) |
| 7 | `GPU=0 pipeline/07_train.sh` | `models/neohorse-sft-v3-avg3` (8.4 GB bf16) | 15–20 h |
| 8 | `GPU=0 pipeline/08_predict.sh` | `runs/public-v3-avg3/submission.jsonl` | ~1 h |

## 5. Step-by-Step Instructions

### Step 0: Create Python Environments (`pipeline/00_envs.sh`)

```bash
pipeline/00_envs.sh
```

Creates 6 isolated `uv` virtualenvs due to conflicting pins (torch 2.8 cu128 for icefall/punct vs torch 2.13 for vLLM/SFT), then runs `.venv/bin/pytest -q`:

| Venv | Purpose | Key Pins |
|---|---|---|
| `.venv` | Agent, scorer, data prep | Python 3.12, `requirements-dev.txt`, `huggingface_hub` |
| `.venv-vllm` | `vllm serve`, `build_sft_data.py` | Python 3.12, `vllm 0.32.0` (torch 2.13) |
| `.venv-sherpa` | ASR inference | Python 3.12, `sherpa-onnx 1.13.8` |
| `.venv-punct` | Punct train/infer (legacy docstrings call it `.venv-quan`) | Python 3.11, `torch==2.8.0` cu128, `transformers 5.22.1` |
| `.venv-sft` | LoRA SFT, checkpoint averaging | Python 3.12, `requirements-sft.txt` (torch 2.13, transformers 5.19, peft 0.21.2, flash-linear-attention 0.6.0) |
| `.venv-icefall` | gipformer fine-tuning (`asr_train/setup_icefall.sh`) | torch 2.8 cu128, k2, kaldifeat, `third_party/icefall @1c388ad9be94` |

### Step 1: Verify Splits & Rule Tables (`pipeline/01_splits_rules.sh`)

```bash
pipeline/01_splits_rules.sh
```

Regenerates `dev_ids.txt` (308 IDs, stratified by `act`/`ask`/`empty`, seed 2026) and 3 rule tables (`train-full-r0.2.json`, `train-nodev-r0.2.json`, `write-exempt-nodev-r0.2.json`) into a temp directory and `cmp`s them against committed files. Expected output: `splits + rule tables reproduced`.

### Step 2: Fine-tune ASR (`pipeline/02_asr_finetune.sh`)

```bash
GPU=0 pipeline/02_asr_finetune.sh
```

1. Builds `data_asr/lifemate_{train,dev}/data.tsv` (train minus dev).
2. Downloads FLEURS-vi + VIVOS replay (`scripts/fetch_replay_asr.py --workers 16`) with codec simulation (`lifemate/audio_aug.codec_sim`) matching the 5.5–7.5 kHz band-limited competition audio.
3. Fine-tunes `g-group-ai-lab/gipformer1.5-68M-rnnt` (1:1 hour replay ratio, 20 epochs, early-stop patience 4 on dev WER, lr `1e-3`).
4. Exports ONNX (`asr_train.gip_export`) to `models/gipformer1.5-ft-replay20/onnx` and evaluates beam 8 on dev.
   - **Expected dev metrics:** greedy WER 16.83 → **7.51** (beam 8 ~8.0), keyword recall 73 → 89.9.

### Step 3: Train Punctuation & Case Restorer (`pipeline/03_punct.sh`)

```bash
GPU=0 pipeline/03_punct.sh
```

Requires `data_asr/fleurs_vi_train` from Step 2. Word-level token classification `case ∈ {l, T, U} × punct ∈ {"", ",", ".", "?", "!"}` using `FacebookAI/xlm-roberta-base` (6 epochs, lr `5e-5`, bs 32) on `audio_text` (train minus dev) + FLEURS-vi text.
- **Output:** `models/punct-xlmr` and `runs/asr-gipformer1.5-ft-replay20-b8/hyps-punct.jsonl`.
- **Expected dev F1:** `,` 0.80, `.` 0.95, `?` 0.96 (omitting punctuation costs ~6 LB points).

### Step 4: Generate Train ASR Transcripts (`pipeline/04_asr_hyps.sh`)

```bash
GPU=0 pipeline/04_asr_hyps.sh
```

Runs `gipformer1.5` (stock, noisier for ASR-robustness training) and `gipformer1.5-ft-replay20-b8` (ft) + `punct-xlmr` on `train_nodev` and `dev`; builds `runs/asr-full415/{hyps-ft-all,hyps-ft,hyps-stock}.jsonl` (expected 5036 / 1262 / 1262 turns). Safe to rerun (skips non-empty files).

### Step 5: Generate Teacher Trajectories (`pipeline/05_teacher.sh`)

```bash
GPU=0 pipeline/05_teacher.sh
```

Serves `Qwen/Qwen3.8-27B-FP8` (`configs/llm/oc-qwen38-27b.json`) on `PORT=8005` (`GPU_UTIL=0.93`, `MAX_LEN=32768`, thinking enabled without budget, using dev-free rule tables `train-nodev-r0.2.json` + `write-exempt-nodev-r0.2.json`). Runs 8 parallel workers across `sft_ids.txt` (1130) and `dev_plus_heldout_ids.txt` (415) × `{oracle, ft, stock}` = 4635 runs (~17 h; uses `--resume` so it is safe to restart).
- **Reference:** dev60 oracle reaches 86.8 (base NeoHorse: 45.6).

### Step 6: Build SFT v3 Dataset (`pipeline/06_sft_data.sh`)

```bash
pipeline/06_sft_data.sh
```

CPU-only (~30 min), three stages:
1. **Rejection sampling** (`scripts/build_sft_data.py --full`): keeps runs with exact state hash and `score >= 0.9`; expands into FLAN mix `{zero-shot, few-shot} × {CoT (capped at 512 tokens/step), output-only}`, max 12,000 tokens/example.
2. **Gold replay** (`scripts/replay_gold.py`): for `full_ids.txt` IDs with no kept teacher run, replays gold calls through the agent loop on `oracle` and `ft` (`--max-wer 0.08`), output-only targets.
3. **Schema-rename augmentation** (`scripts/augment_rename.py`, `configs/aug/name_synonyms.json` 235 tokens, `--frac 0.333 --check`): consistently renames app/tool/arg names across schemas, calls, `ask_missing_info`, system prompt, descriptions, and reasoning (preserving tool results, user turns, values, and `sys.*`) to generalize to the 11 unseen apps in `public_test`.
- **Expected output:** `data/sft-full/train.jsonl` (11,792 examples), `data/sft-v3/train.jsonl` (11,792 examples, 3,811 renamed), and `data/sft-v3/stats.json`.

### Step 7: LoRA SFT & Checkpoint Averaging (`pipeline/07_train.sh`)

```bash
GPU=0 pipeline/07_train.sh
```

Fine-tunes `TokenRhythm/NeoHorse-1-4B` (`configs/sft/neohorse-lora-r16.json`: LoRA `r=16`, `alpha=32`, `dropout=0.05`, `all-linear`, 2 epochs = 1474 steps, lr `1e-4` cosine, warmup 3%, batch 1 × grad_accum 16, `max_len=16384`, `save_steps=200`, seed 0). Loss is computed on teacher turns only; trained on all 1545 IDs. Then `scripts/average_checkpoints.py` uniformly averages merged `checkpoint-{1200,1400,1474}` → `models/neohorse-sft-v3-avg3` (8.4 GB bf16, +1.0..+1.3 LB over the final checkpoint).

### Step 8: Run `public_test` Inference (`pipeline/08_predict.sh`)

```bash
GPU=0 pipeline/08_predict.sh
```

Sequential 1-worker inference on `public_test` (634 samples, ~1 h): ASR beam 8 → `punct-xlmr` → vLLM (`configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`, `PORT=8003`, KV budget 16400 MiB = `0.4 × 40 GB`, `MAX_SEQS=4`, `MAX_LEN=16384`, greedy, `--seed 0`) → `scripts/run_oracle.py --workers 1` → automatic `zaic_tools --validate`.
- **Output:** `runs/public-v3-avg3/submission.jsonl`.

## 6. Download Pre-trained Weights (Fast Path)

Hugging Face repo (private until competition end): `https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92`

| HF Folder | Local Target | Size |
|---|---|---|
| `llm/` | `models/neohorse-sft-v3-avg3` | 8.4 GB |
| `asr/` | `models/gipformer1.5-ft-replay20/onnx` | 272 MB |
| `punct/` | `models/punct-xlmr` | 1.1 GB |

```bash
hf auth login
hf download chispham258/Voice_Agent_Lifemate_73.92 --local-dir hfw
mkdir -p models/gipformer1.5-ft-replay20
mv hfw/llm models/neohorse-sft-v3-avg3
mv hfw/asr models/gipformer1.5-ft-replay20/onnx
mv hfw/punct models/punct-xlmr
```

## 7. Agent Harness Reference

Submission config `configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`:
- **Pre-call validation:** Schema-invalid calls are returned to the LLM without touching the environment (avoiding extra U that lowers precision).
- **Read rewrite** (`lifemate/read_rewrite.py`, `configs/read_rules/train-full-r0.2.json`): Drops optional read args used ≤ 20% in gold; drops `limit` on all read tools; drops `location` when matching home city; serves duplicate reads from cache.
- **Write policy** (`lifemate/write_policy.py`, mode `both`): Hides optional metadata args of write tools from the schema and strips them from calls.
- **Optional hint + calendar block** (`lifemate/prompt.py`): Marks optional args and injects this-week + next-week calendar dates from `current_time`.
- **keep_reasoning + budget:** Retains prior-step reasoning in history; `thinking_token_budget=512`.
- **Deadline 13.7 s + fast_reserve 3 s:** With ≤ 3 s left or after a thinking timeout, remaining steps run with `enable_thinking=False`. On deadline expiry, executed calls are kept (partial). Max 8 steps; `sys.ask_missing_info` ends the turn.

## 8. Docker & Verification

```bash
docker build -f docker/Dockerfile -t lifemate:latest .
docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
```

Supported `docker/predict.sh` env vars: `DATA_DIR` (`/data`), `RESULT_DIR` (`/result`), `LLM_CONFIG` (`neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull`), `KV_MB` (`16400`).
> [!WARNING]
> **Draft:** Not yet built/tested on A30. The 13.7 s deadline was tuned on A100; A30 has lower memory bandwidth (933 vs 1555 GB/s), so fast fallback may trigger earlier.

Verification:
```bash
.venv/bin/pytest -q                                                       # 184 passed, 6 skipped
.venv/bin/python scripts/score.py --split train --submission runs/<run>/submission.jsonl --ids-file data_splits/dev_ids.txt
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate <submission.jsonl>
```

## 9. Results, Ablations & What Did Not Help

| Change | Public LB |
|---|---|
| chunkformer ASR + NeoHorse-4B thinking b512 (zero-shot) | 35.98 |
| gipformer1.5 fine-tune + replay | 48.79 |
| + beam 8 + punct-xlmr | 54.41 |
| + read rewrite | 55.51 |
| + LoRA SFT r16 on Qwen3.8-27B trajectories | 68.55 |
| + gold replay for teacher-failed samples (v2) | 70.64 |
| Retrain on all 1545 IDs (full) | 72.28 |
| + full-train read rules (d30) | 72.90 |
| **+ schema-rename aug (v3) + avg3, d13.7 + fast3** | **73.92** |

2×2 ablation on v3:

| | deadline 13.7 s + fast3 | deadline 30 s |
|---|---|---|
| `avg3` | **73.92** | 73.12 |
| final checkpoint | 72.58 | 72.12 |

**Tried, did not help:** DPO/RPO (−1.0), thinking budget 1024 (−2.0), merging r16+v2, 6-checkpoint soup (−1.4), read/write labels on tools (−0.8), ASR trained on dev (−0.8), extra ViMedCSS/LSVSC replay, XLM-R large punct, numeric ITN, hotwords, RNN-LM fusion, speculative ngram.
