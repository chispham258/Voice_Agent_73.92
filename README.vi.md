[English](README.md) | Tiếng Việt | [Hướng dẫn tái tạo (VI)](docs/TUTORIAL.vi.md) | [Reproduction Tutorial (EN)](docs/TUTORIAL.md)

# LifeMate — Zalo AI Challenge 2026 (Public LB 73.92)

Voice agent tiếng Việt: audio → ASR → LLM gọi tool trên `zaic_tools.ToolEnv` → final app state (`submission.jsonl`).
Repo chứa code và config để tái lập bản nộp public LB **73.92** (`2026-11-09-05-gipformer15ft-b8-punct-sft-v3-avg3-keepr-d13.7-fast3-rrfull-seq`, sha256 `319ebd74ca2f…`). Không kèm data cuộc thi hay weights.

## 1. Kiến trúc

```text
audio (mọi user turn) ──► gipformer1.5-68M RNN-T fine-tune (sherpa-onnx, CPU, beam 8)
                      ──► punct-xlmr (XLM-R base 278M: khôi phục dấu câu + hoa)
                      ──► NeoHorse-1-4B + LoRA r16 SFT v3, avg3 (vLLM, thinking budget 512)
                      ──► agent loop (lifemate/agent.py) trên ToolEnv ──► submission.jsonl
```

| Thành phần | Model gốc | Params | License |
|---|---|---|---|
| ASR | `g-group-ai-lab/gipformer1.5-68M-rnnt` | 0.07B | MIT |
| Dấu câu | `FacebookAI/xlm-roberta-base` | 0.28B | MIT |
| LLM | `TokenRhythm/NeoHorse-1-4B` | 4.21B | Apache-2.0 |
| **Tổng** | | **≈ 4.56B** (< 6B; LLM < 5B) | |
| Teacher (chỉ lúc dev) | `Qwen/Qwen3.8-27B-FP8` | 27B | Apache-2.0 |

Agent harness (`configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`):
- **Validate trước khi call:** Call sai schema bị trả lại cho LLM, không chạm `ToolEnv`.
- **Read rewrite** (`lifemate/read_rewrite.py`): Bỏ arg tùy chọn dùng ≤ 20% trong gold, bỏ `limit`, bỏ `location` trùng thành phố nhà; cache read trùng lặp.
- **Write policy** (`lifemate/write_policy.py`, `both`): Ẩn và xóa arg metadata tùy chọn của tool ghi.
- **Optional hint + lịch** (`lifemate/prompt.py`): Đánh dấu arg tùy chọn và chèn lịch tuần này + tuần sau theo `current_time`.
- **keep_reasoning + deadline:** Giữ reasoning các bước trước; deadline `13.7s` với `3s` fast fallback (`enable_thinking=False`), tối đa 8 bước.

## 2. Kết quả (Public LB, 634 mẫu)

| Thay đổi | LB |
|---|---|
| chunkformer ASR + NeoHorse-4B thinking b512 (zero-shot) | 35.98 |
| gipformer1.5 fine-tune + replay | 48.79 |
| + beam 8 + punct-xlmr | 54.41 |
| + read rewrite | 55.51 |
| + LoRA SFT r16 trên trajectory Qwen3.8-27B | 68.55 |
| + gold replay cho mẫu teacher fail (v2) | 70.64 |
| Retrain trên toàn bộ 1545 id (full) + bảng read rule full (d30) | 72.90 |
| **+ schema-rename aug (v3) + avg3, d13.7 + fast3** | **73.92** |

Ablation 2×2 trên v3 (`avg3` vs checkpoint cuối × `13.7s+fast3` vs `30s`): **73.92** vs 73.12 / 72.58 / 72.12. Xem [docs/TUTORIAL.vi.md](docs/TUTORIAL.vi.md) cho danh sách thử nghiệm không hiệu quả.

## 3. Chạy Docker

Tải weights vào `models/` trước khi build (repo HF private `chispham258/Voice_Agent_Lifemate_73.92`):

```bash
hf auth login
hf download chispham258/Voice_Agent_Lifemate_73.92 --local-dir hfw
mkdir -p models/gipformer1.5-ft-replay20
mv hfw/llm models/neohorse-sft-v3-avg3 && mv hfw/asr models/gipformer1.5-ft-replay20/onnx && mv hfw/punct models/punct-xlmr
docker build -f docker/Dockerfile -t lifemate:latest .
docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
```

Biến môi trường (`docker/predict.sh`): `DATA_DIR` (`/data`), `RESULT_DIR` (`/result`), `LLM_CONFIG`, `KV_MB` (`16400`).

## 4. Kiểm tra

```bash
.venv/bin/pytest -q                                                       # 184 passed, 6 skipped
.venv/bin/python scripts/score.py --split train --submission runs/<run>/submission.jsonl --ids-file data_splits/dev_ids.txt
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate <submission.jsonl>
```

> Lưu ý: model cuối train trên toàn bộ 1545 id (gồm cả dev), nên điểm dev không còn là held-out. Để train và tái tạo từ đầu (`pipeline/00_envs.sh` → `08_predict.sh`), xem [docs/TUTORIAL.vi.md](docs/TUTORIAL.vi.md).
