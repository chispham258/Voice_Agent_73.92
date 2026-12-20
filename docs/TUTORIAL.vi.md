[English](TUTORIAL.md) | Tiếng Việt | [README (VI)](../README.vi.md) | [README (EN)](../README.md)

# Hướng dẫn tái tạo LifeMate — Zalo AI Challenge 2026 (Public LB 73.92)

Tài liệu này hướng dẫn từng bước tái tạo đầy đủ bản nộp public LB **73.92** (`2026-11-09-05-gipformer15ft-b8-punct-sft-v3-avg3-keepr-d13.7-fast3-rrfull-seq`, sha256 `319ebd74ca2f…`) từ dữ liệu cuộc thi đến file `submission.jsonl` và image Docker chấm offline.

> [!TIP]
> **Đường tắt:** Nếu bạn chỉ muốn chạy inference hoặc build Docker, hãy tải sẵn weights từ Hugging Face ở mục [Tải weights có sẵn](#6-tải-weights-có-sẵn-đường-tắt) để bỏ qua Bước 2–7.

## 1. Phần cứng & Mục tiêu

- **Phần cứng tham chiếu:** 1× NVIDIA A100-PCIE 40 GB, CPU 16+ core.
- **Yêu cầu VRAM:** Teacher `Qwen/Qwen3.8-27B-FP8` cần ~37 GB VRAM ở `MAX_LEN=32768`.
- **Tổng thời gian chạy từ đầu:** ~35–40 giờ trên 1× A100 40 GB.
- **Công cụ cần có:** `uv`, driver NVIDIA tương thích CUDA 12.8, `hf` CLI (nếu tải weights).

## 2. Cấu trúc repository

```text
lifemate/        Thư viện lõi: data/ToolEnv, agent, prompt, read_rewrite, write_policy, sft_data, rename_aug, scorer, asr, punct
scripts/         CLI cho từng bước (run_asr, punct_hyps, run_oracle, build_sft_data, replay_gold, augment_rename, train_sft, ...)
asr_train/       Fine-tune + export ONNX cho gipformer (icefall), train punct-xlmr
configs/         llm/ (teacher + config nộp), read_rules/, sft/ (LoRA), aug/ (bảng từ đồng nghĩa)
data_splits/     ID list cố định: dev (308), held-out apps (107), sft (1130), train_nodev (1237), full (1545)
pipeline/        00..08: các script chạy tuần tự để tái tạo toàn bộ
docker/          Dockerfile + entrypoint chấm offline (/data -> /result/submission.jsonl)
tests/           Bộ kiểm thử pytest (184 passed, 6 skipped)
```

## 3. Chuẩn bị dữ liệu cuộc thi

1. Giải nén dữ liệu cuộc thi (v3.2.0) vào `data/train+public_test/` sao cho có: `train/`, `public_test/`, `*_tools_catalog.json`, `zaic_tools/`.
2. **Quy tắc bắt buộc:** Không sửa `zaic_tools/` hay `*_environment/`, và không đọc file bên trong `*_environment/`.

## 4. Tổng quan pipeline (Bước 0–8)

Chạy toàn bộ lệnh từ thư mục gốc repository. Dùng `GPU=<id>` để chọn GPU.

| Bước | Lệnh | Output chính | Thời gian (A100 40GB) |
|---|---|---|---|
| 0 | `pipeline/00_envs.sh` | 6 venv + `third_party/icefall` | ~20 phút |
| 1 | `pipeline/01_splits_rules.sh` | Kiểm tra `dev_ids.txt` và 3 bảng `configs/read_rules/*` | ~1 phút |
| 2 | `GPU=0 pipeline/02_asr_finetune.sh` | `models/gipformer1.5-ft-replay20/onnx` | ~40 phút + tải FLEURS/VIVOS |
| 3 | `GPU=0 pipeline/03_punct.sh` | `models/punct-xlmr` | < 1 giờ |
| 4 | `GPU=0 pipeline/04_asr_hyps.sh` | Transcript ASR cho train (`ft` + `stock`), `runs/asr-full415/` | ~30 phút |
| 5 | `GPU=0 pipeline/05_teacher.sh` | `runs/teacher{,415}-{oracle,ft,stock}/` | ~17 giờ |
| 6 | `pipeline/06_sft_data.sh` | `data/sft-full/` (11.792 mẫu), `data/sft-v3/` (3.811 mẫu đổi tên) | ~30 phút (CPU) |
| 7 | `GPU=0 pipeline/07_train.sh` | `models/neohorse-sft-v3-avg3` (8.4 GB bf16) | 15–20 giờ |
| 8 | `GPU=0 pipeline/08_predict.sh` | `runs/public-v3-avg3/submission.jsonl` | ~1 giờ |

## 5. Hướng dẫn từng bước

### Bước 0: Tạo môi trường Python (`pipeline/00_envs.sh`)

```bash
pipeline/00_envs.sh
```

Script tạo 6 virtualenv tách biệt bằng `uv` do xung đột phiên bản (torch 2.8 cu128 cho icefall/punct vs torch 2.13 cho vLLM/SFT), sau đó chạy `.venv/bin/pytest -q`:

| Venv | Mục đích | Pin chính |
|---|---|---|
| `.venv` | Agent, scorer, xử lý dữ liệu | Python 3.12, `requirements-dev.txt`, `huggingface_hub` |
| `.venv-vllm` | `vllm serve`, `build_sft_data.py` | Python 3.12, `vllm 0.32.0` (torch 2.13) |
| `.venv-sherpa` | ASR inference | Python 3.12, `sherpa-onnx 1.13.8` |
| `.venv-punct` | Train/infer dấu câu (code cũ gọi `.venv-quan`) | Python 3.11, `torch==2.8.0` cu128, `transformers 5.22.1` |
| `.venv-sft` | LoRA SFT, trung bình checkpoint | Python 3.12, `requirements-sft.txt` (torch 2.13, transformers 5.19, peft 0.21.2, flash-linear-attention 0.6.0) |
| `.venv-icefall` | Fine-tune gipformer (`asr_train/setup_icefall.sh`) | torch 2.8 cu128, k2, kaldifeat, `third_party/icefall @1c388ad9be94` |

### Bước 1: Kiểm tra chia tập và bảng rule (`pipeline/01_splits_rules.sh`)

```bash
pipeline/01_splits_rules.sh
```

Tạo lại `dev_ids.txt` (308 ID, phân tầng theo `act`/`ask`/`empty`, seed 2026) và 3 bảng rule (`train-full-r0.2.json`, `train-nodev-r0.2.json`, `write-exempt-nodev-r0.2.json`) vào thư mục tạm rồi `cmp` với file đã commit. Kỳ vọng: `splits + rule tables reproduced`.

### Bước 2: Fine-tune ASR (`pipeline/02_asr_finetune.sh`)

```bash
GPU=0 pipeline/02_asr_finetune.sh
```

1. Tạo manifest `data_asr/lifemate_{train,dev}/data.tsv` (train trừ dev).
2. Tải replay FLEURS-vi + VIVOS (`scripts/fetch_replay_asr.py --workers 16`) và chạy giả lập codec (`lifemate/audio_aug.codec_sim`) do audio cuộc thi bị cắt băng ~5.5–7.5 kHz.
3. Fine-tune `g-group-ai-lab/gipformer1.5-68M-rnnt` (tỉ lệ replay 1:1 giờ, 20 epoch, early stop patience 4 theo dev WER, lr `1e-3`).
4. Export ONNX (`asr_train.gip_export`) ra `models/gipformer1.5-ft-replay20/onnx` và đánh giá beam 8 trên dev.
   - **Kết quả dev kỳ vọng:** WER greedy 16.83 → **7.51** (beam 8 ~8.0), keyword recall 73 → 89.9.

### Bước 3: Train mô hình khôi phục dấu câu & viết hoa (`pipeline/03_punct.sh`)

```bash
GPU=0 pipeline/03_punct.sh
```

Yêu cầu `data_asr/fleurs_vi_train` từ Bước 2. Train token classification theo từ: `case ∈ {l, T, U} × punct ∈ {"", ",", ".", "?", "!"}` trên `FacebookAI/xlm-roberta-base` (6 epoch, lr `5e-5`, bs 32) với `audio_text` (train trừ dev) + text FLEURS-vi.
- **Output:** `models/punct-xlmr` và `runs/asr-gipformer1.5-ft-replay20-b8/hyps-punct.jsonl`.
- **Dev F1 kỳ vọng:** `,` 0.80, `.` 0.95, `?` 0.96 (thiếu dấu câu mất ~6 điểm LB).

### Bước 4: Sinh transcript ASR cho tập train (`pipeline/04_asr_hyps.sh`)

```bash
GPU=0 pipeline/04_asr_hyps.sh
```

Chạy `gipformer1.5` (stock, nhiễu hơn để học chịu lỗi ASR) và `gipformer1.5-ft-replay20-b8` (ft) + `punct-xlmr` trên `train_nodev` và `dev`; gom vào `runs/asr-full415/{hyps-ft-all,hyps-ft,hyps-stock}.jsonl` (kỳ vọng 5036 / 1262 / 1262 lượt). Có thể chạy lại an toàn vì script bỏ qua file đã có nội dung.

### Bước 5: Sinh trajectory từ Teacher (`pipeline/05_teacher.sh`)

```bash
GPU=0 pipeline/05_teacher.sh
```

Serve `Qwen/Qwen3.8-27B-FP8` (`configs/llm/oc-qwen38-27b.json`) trên `PORT=8005` (`GPU_UTIL=0.93`, `MAX_LEN=32768`, bật thinking không giới hạn budget, dùng bảng rule không chứa dev `train-nodev-r0.2.json` + `write-exempt-nodev-r0.2.json`). Chạy 8 worker song song cho `sft_ids.txt` (1130) và `dev_plus_heldout_ids.txt` (415) × `{oracle, ft, stock}` = 4635 lượt (~17 giờ; có `--resume` để chạy tiếp nếu gián đoạn).
- **Mốc tham chiếu:** Oracle dev60 đạt 86.8 (NeoHorse gốc: 45.6).

### Bước 6: Tạo dữ liệu SFT v3 (`pipeline/06_sft_data.sh`)

```bash
pipeline/06_sft_data.sh
```

Chạy CPU (~30 phút), gồm 3 giai đoạn:
1. **Rejection sampling** (`scripts/build_sft_data.py --full`): giữ run có state hash đúng và `score >= 0.9`; tạo biến thể kiểu FLAN `{zero-shot, few-shot} × {CoT (cắt ở 512 token/bước), output-only}`, tối đa 12.000 token/ví dụ.
2. **Gold replay** (`scripts/replay_gold.py`): với ID trong `full_ids.txt` không có run nào được giữ, phát lại gold call qua đúng agent loop trên `oracle` và `ft` (`--max-wer 0.08`), dạng output-only.
3. **Schema-rename augmentation** (`scripts/augment_rename.py`, `configs/aug/name_synonyms.json` 235 token, `--frac 0.333 --check`): đổi tên app/tool/arg nhất quán ở schema, call, `ask_missing_info`, system prompt, description và reasoning (không đổi tool result, user turn, giá trị, `sys.*`) để tổng quát hóa sang 11 app mới trong `public_test`.
- **Output kỳ vọng:** `data/sft-full/train.jsonl` (11.792 ví dụ), `data/sft-v3/train.jsonl` (11.792 ví dụ, 3.811 bản đổi tên) và `data/sft-v3/stats.json`.

### Bước 7: Fine-tune LoRA & trung bình checkpoint (`pipeline/07_train.sh`)

```bash
GPU=0 pipeline/07_train.sh
```

Fine-tune `TokenRhythm/NeoHorse-1-4B` (`configs/sft/neohorse-lora-r16.json`: LoRA `r=16`, `alpha=32`, `dropout=0.05`, `all-linear`, 2 epoch = 1474 bước, lr `1e-4` cosine, warmup 3%, batch 1 × grad_accum 16, `max_len=16384`, `save_steps=200`, seed 0). Loss chỉ tính trên các bước của teacher; train trên toàn bộ 1545 ID. Sau đó `scripts/average_checkpoints.py` lấy trung bình đều 3 checkpoint đã merge (`checkpoint-{1200,1400,1474}`) → `models/neohorse-sft-v3-avg3` (8.4 GB bf16, +1.0..+1.3 LB so với checkpoint cuối).

### Bước 8: Chạy inference `public_test` (`pipeline/08_predict.sh`)

```bash
GPU=0 pipeline/08_predict.sh
```

Chạy tuần tự 1 worker trên `public_test` (634 mẫu, ~1 giờ): ASR beam 8 → `punct-xlmr` → vLLM (`configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`, `PORT=8003`, KV budget 16400 MiB = `0.4 × 40 GB`, `MAX_SEQS=4`, `MAX_LEN=16384`, greedy, `--seed 0`) → `scripts/run_oracle.py --workers 1` → tự động chạy `zaic_tools --validate`.
- **Output:** `runs/public-v3-avg3/submission.jsonl`.

## 6. Tải weights có sẵn (đường tắt)

Repo Hugging Face (private tới khi hết cuộc thi): `https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92`

| Thư mục HF | Đặt vào | Kích thước |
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

## 7. Chi tiết Agent Harness

Cấu hình nộp `configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`:
- **Validate trước khi call:** Call sai schema bị trả lại cho LLM, không chạm env (tránh tăng U làm giảm precision).
- **Read rewrite** (`lifemate/read_rewrite.py`, `configs/read_rules/train-full-r0.2.json`): Bỏ arg tùy chọn của tool đọc nếu gold dùng ≤ 20%; bỏ `limit` ở mọi tool đọc; bỏ `location` khi trùng thành phố nhà; trả từ cache nếu read trùng lặp.
- **Write policy** (`lifemate/write_policy.py`, mode `both`): Ẩn arg metadata tùy chọn của tool ghi khỏi schema và xóa khỏi call.
- **Optional hint + calendar block** (`lifemate/prompt.py`): Đánh dấu arg tùy chọn và chèn lịch tuần này + tuần sau theo `current_time`.
- **keep_reasoning + budget:** Giữ reasoning các bước trước; `thinking_token_budget=512`.
- **Deadline 13.7 s + fast_reserve 3 s:** Khi còn ≤ 3 s hoặc một bước thinking timeout, các bước sau chạy `enable_thinking=False`. Hết deadline thì giữ partial calls. Tối đa 8 bước; `sys.ask_missing_info` kết thúc lượt.

## 8. Docker & Kiểm tra

```bash
docker build -f docker/Dockerfile -t lifemate:latest .
docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
```

Biến môi trường hỗ trợ trong `docker/predict.sh`: `DATA_DIR` (`/data`), `RESULT_DIR` (`/result`), `LLM_CONFIG` (`neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull`), `KV_MB` (`16400`).
> [!WARNING]
> **Bản nháp:** Chưa build/chạy thử trên A30. Deadline 13.7 s được tinh chỉnh trên A100; A30 có băng thông thấp hơn (933 vs 1555 GB/s) nên fast fallback có thể kích hoạt sớm hơn.

Kiểm tra:
```bash
.venv/bin/pytest -q                                                       # 184 passed, 6 skipped
.venv/bin/python scripts/score.py --split train --submission runs/<run>/submission.jsonl --ids-file data_splits/dev_ids.txt
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate <submission.jsonl>
```

## 9. Kết quả, Ablation & Các thử nghiệm không hiệu quả

| Thay đổi | Public LB |
|---|---|
| chunkformer ASR + NeoHorse-4B thinking b512 (zero-shot) | 35.98 |
| gipformer1.5 fine-tune + replay | 48.79 |
| + beam 8 + punct-xlmr | 54.41 |
| + read rewrite | 55.51 |
| + LoRA SFT r16 trên trajectory Qwen3.8-27B | 68.55 |
| + gold replay cho mẫu teacher fail (v2) | 70.64 |
| Retrain trên toàn bộ 1545 id (full) | 72.28 |
| + bảng read rule full train (d30) | 72.90 |
| **+ schema-rename aug (v3) + avg3, d13.7 + fast3** | **73.92** |

Ablation 2×2 trên v3:

| | deadline 13.7 s + fast3 | deadline 30 s |
|---|---|---|
| `avg3` | **73.92** | 73.12 |
| checkpoint cuối | 72.58 | 72.12 |

**Đã thử nhưng không giúp:** DPO/RPO (−1.0), thinking budget 1024 (−2.0), merge r16+v2, soup 6 checkpoint (−1.4), nhãn read/write trên tool (−0.8), ASR train trên cả dev (−0.8), thêm replay ViMedCSS/LSVSC, punct XLM-R large, ITN số, hotword, RNN-LM fusion, speculative ngram.
