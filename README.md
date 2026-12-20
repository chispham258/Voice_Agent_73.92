English | [Tiếng Việt](README.vi.md) | [Reproduction Tutorial (EN)](docs/TUTORIAL.md) | [Hướng dẫn tái tạo (VI)](docs/TUTORIAL.vi.md)

# LifeMate — Zalo AI Challenge 2026 (Public LB 73.92)

Vietnamese voice agent: audio → ASR → tool-calling LLM on `zaic_tools.ToolEnv` → final app state (`submission.jsonl`).
Contains code and configs to reproduce public LB **73.92** (`2026-11-09-05-gipformer15ft-b8-punct-sft-v3-avg3-keepr-d13.7-fast3-rrfull-seq`, sha256 `319ebd74ca2f…`). No competition data or weights included.

## 1. Architecture

```text
audio (per user turn) ──► gipformer1.5-68M RNN-T fine-tuned (sherpa-onnx, CPU, beam 8)
                      ──► punct-xlmr (XLM-R base 278M: punctuation + casing)
                      ──► NeoHorse-1-4B + LoRA r16 SFT v3, avg3 (vLLM, thinking budget 512)
                      ──► agent loop (lifemate/agent.py) on ToolEnv ──► submission.jsonl
```

| Component | Base Model | Params | License |
|---|---|---|---|
| ASR | `g-group-ai-lab/gipformer1.5-68M-rnnt` | 0.07B | MIT |
| Punctuation | `FacebookAI/xlm-roberta-base` | 0.28B | MIT |
| LLM | `TokenRhythm/NeoHorse-1-4B` | 4.21B | Apache-2.0 |
| **Total** | | **≈ 4.56B** (< 6B; LLM < 5B) | |
| Teacher (dev only) | `Qwen/Qwen3.8-27B-FP8` | 27B | Apache-2.0 |

Agent harness (`configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`):
- **Pre-call validation:** Schema-invalid calls return to the LLM without touching `ToolEnv`.
- **Read rewrite** (`lifemate/read_rewrite.py`): Drops optional read args used ≤ 20% in gold, `limit`, and home-city `location`; caches duplicate reads.
- **Write policy** (`lifemate/write_policy.py`, `both`): Hides and strips optional metadata args on write tools.
- **Optional hint + calendar** (`lifemate/prompt.py`): Marks optional args and injects this-week + next-week dates from `current_time`.
- **keep_reasoning + deadline:** Retains prior-step reasoning; `13.7s` deadline with `3s` fast fallback (`enable_thinking=False`), max 8 steps.

## 2. Results (Public LB, 634 samples)

| Change | LB |
|---|---|
| chunkformer ASR + NeoHorse-4B thinking b512 (zero-shot) | 35.98 |
| gipformer1.5 fine-tune + replay | 48.79 |
| + beam 8 + punct-xlmr | 54.41 |
| + read rewrite | 55.51 |
| + LoRA SFT r16 on Qwen3.8-27B trajectories | 68.55 |
| + gold replay for teacher-failed samples (v2) | 70.64 |
| Retrain on all 1545 IDs (full) + full read rules (d30) | 72.90 |
| **+ schema-rename aug (v3) + avg3, d13.7 + fast3** | **73.92** |

2×2 ablation on v3 (`avg3` vs final checkpoint × `13.7s+fast3` vs `30s`): **73.92** vs 73.12 / 72.58 / 72.12. See [docs/TUTORIAL.md](docs/TUTORIAL.md) for negative experiments.

## 3. Run with Docker

Download pre-trained weights into `models/` first (private HF repo `chispham258/Voice_Agent_Lifemate_73.92`):

```bash
hf auth login
hf download chispham258/Voice_Agent_Lifemate_73.92 --local-dir hfw
mkdir -p models/gipformer1.5-ft-replay20
mv hfw/llm models/neohorse-sft-v3-avg3 && mv hfw/asr models/gipformer1.5-ft-replay20/onnx && mv hfw/punct models/punct-xlmr
docker build -f docker/Dockerfile -t lifemate:latest .
docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
```

Env vars (`docker/predict.sh`): `DATA_DIR` (`/data`), `RESULT_DIR` (`/result`), `LLM_CONFIG`, `KV_MB` (`16400`).

## 4. Verification

```bash
.venv/bin/pytest -q                                                       # 184 passed, 6 skipped
.venv/bin/python scripts/score.py --split train --submission runs/<run>/submission.jsonl --ids-file data_splits/dev_ids.txt
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate <submission.jsonl>
```

> Note: the final model is trained on all 1545 train IDs (including dev), so its dev score is not held-out. For full training & reproduction from scratch (`pipeline/00_envs.sh` → `08_predict.sh`), see [docs/TUTORIAL.md](docs/TUTORIAL.md).
