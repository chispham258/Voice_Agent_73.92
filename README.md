# LifeMate — Zalo AI Challenge 2026 (public LB 73.92)

Voice agent tiếng Việt: audio → ASR → LLM gọi tool trên `zaic_tools.ToolEnv` → final app state.
Repo này chỉ chứa code + config nhỏ để **tái lập bản nộp public LB 73.92**
(`2026-11-09-05-gipformer15ft-b8-punct-sft-v3-avg3-keepr-d13.7-fast3-rrfull-seq`, sha256 `319ebd74ca2f…`).
Không kèm data cuộc thi, weights hay output trung gian.

## 1. Kiến trúc

```
audio (mọi user turn) ──► gipformer1.5-68M RNN-T fine-tune (sherpa-onnx, CPU, beam 8)
                     ──► punct-xlmr (XLM-R base 278M: khôi phục dấu câu + hoa)
                     ──► NeoHorse-1-4B + LoRA r16 SFT v3, avg3 checkpoint (vLLM, thinking budget 512)
                     ──► agent loop (lifemate/agent.py) trên ToolEnv ──► submission.jsonl
```

| Thành phần | Model gốc | Params | License |
|---|---|---|---|
| ASR | `g-group-ai-lab/gipformer1.5-68M-rnnt` | 0.07B | MIT |
| Dấu câu | `FacebookAI/xlm-roberta-base` | 0.28B | MIT |
| LLM | `TokenRhythm/NeoHorse-1-4B` (text-only) | 4.21B | Apache-2.0 |
| **Tổng** | | **≈ 4.56B** (< 6B; LLM < 5B) | |
| Teacher (chỉ lúc dev, không dùng lúc inference) | `Qwen/Qwen3.8-27B-FP8` | 27B | Apache-2.0 |

Agent harness (dùng cả lúc sinh teacher và lúc inference; config `configs/llm/neohorse-sft-v3-avg3-b512-keepr-d13.7-fast3-rrfull.json`):

- **Validate trước khi call**: call sai schema bị trả lại cho LLM, không chạm env (call lỗi vẫn tính vào U nên làm giảm precision).
- **Read rewrite** (`lifemate/read_rewrite.py`, bảng `configs/read_rules/train-full-r0.2.json`): bỏ arg tùy chọn của tool đọc mà gold dùng ≤ 20% số lần. Bỏ `limit` ở mọi tool đọc. Bỏ `location` khi trùng thành phố nhà. Read trùng lặp được trả từ cache.
- **Write policy** (`lifemate/write_policy.py`, mode `both`): ẩn arg "metadata" tùy chọn của tool ghi (note, label, repeat…) khỏi schema, và xoá chúng khỏi call.
- **Optional hint + calendar block** (`lifemate/prompt.py`): đánh dấu arg tùy chọn, chèn lịch tuần này + tuần sau (thứ → ngày) theo `current_time` để quy đổi ngày tương đối ("thứ ba tuần sau").
- **keep_reasoning**: giữ reasoning của các bước trước trong history.
- **Deadline 13.7 s + fast_reserve 3 s**: còn ≤ 3 s, hoặc một bước thinking bị timeout, thì các bước còn lại chạy `enable_thinking=False`. Hết deadline thì giữ các call đã chạy (partial). Tối đa 8 bước; `sys.ask_missing_info` kết thúc lượt.

## 2. Cấu trúc repo

```
lifemate/        thư viện: data/ToolEnv, agent, prompt, read_rewrite, write_policy, sft_data, rename_aug, scorer, asr, punct
scripts/         CLI từng bước (run_asr, punct_hyps, run_oracle, build_sft_data, replay_gold, augment_rename, train_sft, ...)
asr_train/       fine-tune + export gipformer (icefall), train punct-xlmr
configs/         llm/ (teacher + config nộp), read_rules/, sft/ (LoRA), aug/ (bảng đồng nghĩa)
data_splits/     id list cố định: dev 308, held-out apps 107, sft 1130, train_nodev 1237, full 1545
pipeline/        00..08: script chạy theo thứ tự để tái lập
docker/          Dockerfile + entrypoint chấm offline (/data -> /result/submission.jsonl)
tests/           pytest (184 test)
```

## 3. Chuẩn bị

1. Data cuộc thi (v3.2.0) giải nén vào `data/train+public_test/`: `train/`, `public_test/`, `*_tools_catalog.json`, `zaic_tools/`.
   Không sửa `zaic_tools/` hay `*_environment/`, và không đọc file trong `*_environment/`.
2. `pipeline/00_envs.sh`: tạo các venv bằng `uv`. Cần tách venv vì các pin xung đột nhau:

| venv | Dùng cho | Pin chính |
|---|---|---|
| `.venv` | agent, scorer, data prep | `requirements-dev.txt` (openai, transformers, jiwer…) |
| `.venv-vllm` | `vllm serve`, `build_sft_data.py` | vllm 0.32.0 (torch 2.13) |
| `.venv-sherpa` | ASR inference | sherpa-onnx 1.13.8 |
| `.venv-punct` | punct train/infer | torch 2.8.0 cu128, transformers 5.22.1 |
| `.venv-icefall` | fine-tune gipformer | `asr_train/setup_icefall.sh`: torch 2.8 cu128, k2, kaldifeat, icefall @1c388ad9be94 |
| `.venv-sft` | LoRA SFT, trung bình checkpoint | `requirements-sft.txt`: torch 2.13, transformers 5.19, peft 0.21.2, flash-linear-attention 0.6.0 |

Docstring trong code cũ gọi `.venv-punct` là `.venv-quan`; hai tên là cùng một env.

Phần cứng đã dùng: A100-PCIE 40 GB (1 GPU mỗi bước), CPU 16+ core. Teacher 27B-FP8 cần ~37 GB VRAM với `MAX_LEN=32768`.

## 4. Tái lập từng bước

Chạy từ gốc repo. `GPU=<id>` chọn GPU.

| Bước | Lệnh | Output | Thời gian (A100 40GB) |
|---|---|---|---|
| 0 | `pipeline/00_envs.sh` | venvs, `third_party/icefall` | ~20 phút |
| 1 | `pipeline/01_splits_rules.sh` | kiểm tra `data_splits/dev_ids.txt` và 3 bảng `configs/read_rules/*` tái tạo giống hệt | 1 phút |
| 2 | `GPU=0 pipeline/02_asr_finetune.sh` | `models/gipformer1.5-ft-replay20/onnx` | ~40 phút (20 epoch × ~100 s) + tải FLEURS/VIVOS |
| 3 | `GPU=0 pipeline/03_punct.sh` | `models/punct-xlmr` | < 1 giờ |
| 4 | `GPU=0 pipeline/04_asr_hyps.sh` | hyps ASR cho train (ft + stock), `runs/asr-full415/` | ~30 phút |
| 5 | `GPU=0 pipeline/05_teacher.sh` | `runs/teacher{,415}-{oracle,ft,stock}/` | ~17 giờ (4635 lượt, 8 worker) |
| 6 | `pipeline/06_sft_data.sh` | `data/sft-full/` (11792 ví dụ), `data/sft-v3/` (3811 bản đổi tên) | ~30 phút, CPU |
| 7 | `GPU=0 pipeline/07_train.sh` | `models/neohorse-sft-v3-avg3` (8.4 GB bf16) | 15–20 giờ |
| 8 | `GPU=0 pipeline/08_predict.sh` | `runs/public-v3-avg3/submission.jsonl` | ~1 giờ (634 mẫu tuần tự) |

### Chi tiết

**Bước 2: ASR.** Fine-tune trên LifeMate train trừ dev. Trộn thêm replay FLEURS-vi + VIVOS với số giờ 1:1 so với data LifeMate, cả hai đã qua codec giả lập (`lifemate/audio_aug.codec_sim`), vì audio cuộc thi bị cắt băng ~5.5–7.5 kHz. Chạy 20 epoch, early stop patience 4, lr 1e-3. Kết quả dev: WER 16.83 → **7.51** (greedy), keyword recall 73 → 89.9. Decode beam 8.

**Bước 3: dấu câu.** Token classification theo từ: case ∈ {l, T, U} × dấu ∈ {"", ",", ".", "?", "!"}. Train trên `audio_text` của train trừ dev, cộng text FLEURS. Dev F1: `,` 0.80, `.` 0.95, `?` 0.96. Nếu thiếu dấu câu thì mất ~6 điểm downstream.

**Bước 5: teacher.** Qwen3.8-27B-FP8 bật thinking, không giới hạn budget, chạy cùng harness với lúc inference. Dùng bảng rule không chứa dev (`train-nodev`, `write-exempt-nodev`). Mỗi id train chạy với 3 loại input: transcript gold (`oracle`), ASR fine-tune + punct (`ft`), và ASR gốc chưa fine-tune (`stock`, nhiễu hơn để model học chịu lỗi ASR). Oracle dev60 đạt 86.8 điểm (NeoHorse gốc: 45.6).

**Bước 6: data SFT v3.**
- *Rejection sampling*: chỉ giữ run có state hash đúng và score ≥ 0.9. Mỗi run kept sinh các biến thể kiểu FLAN: {zero-shot, few-shot} × {CoT, output-only}. CoT cắt ở 512 token mỗi bước. Mỗi ví dụ tối đa 12000 token.
- *Gold replay*: id không có run nào được giữ thì phát lại gold call qua đúng agent loop. Có 2 nguồn input: oracle, và ASR ft nếu WER < 8%. Các ví dụ này là output-only.
- *Schema-rename augmentation* (`lifemate/rename_aug.py`, `configs/aug/name_synonyms.json`, 235 token): ~1/3 record được đổi tên app/tool/arg sang từ đồng nghĩa. Mỗi record đổi nhất quán ở mọi chỗ: schema, call, `ask_missing_info`, system prompt, description, reasoning. Không đổi tool result, user turn, giá trị, `sys.*`. Mục tiêu: model chọn tool bằng cách đọc catalog thay vì nhớ tên app train. Public test có 11 app không có trong train.

**Bước 7: SFT.** LoRA r16, alpha 32, dropout 0.05, all-linear. Chạy 2 epoch, lr 1e-4 cosine, warmup 3%, batch 1 × grad-accum 16, max_len 16384, seed 0. Loss chỉ tính trên các bước của teacher. Train trên toàn bộ 1545 id train: không còn dev sạch, nên chỉ đo được bằng LB. Bước cuối lấy trung bình đều 3 checkpoint đã merge (1200/1400/1474).

**Bước 8: inference.** Chạy tuần tự 1 worker, KV budget 16400 MiB (`--max-num-seqs 4`, `--max-model-len 16384`), `--seed 0`, greedy.

## 5. Docker (chấm offline)

```bash
# tải weights vào models/ trước (mục 6)
docker build -f docker/Dockerfile -t lifemate:latest .
docker run --rm --gpus all --network none -v <split dir>:/data -v <out dir>:/result lifemate:latest
```

Base image `vllm/vllm-openai:v0.32.0` + sherpa-onnx. Entrypoint `docker/predict.sh` chạy các bước giống `pipeline/08_predict.sh`.
⚠️ **Bản nháp: chưa build/chạy thử trên A30.** Deadline 13.7 s được chọn trên A100. A30 băng thông thấp hơn (933 vs 1555 GB/s), nên fast fallback có thể bật sớm hơn.

## 6. Weights

Hugging Face (private cho tới khi hết cuộc thi): https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92

| Thư mục HF | Đặt vào | Kích thước |
|---|---|---|
| [`llm/`](https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92/tree/main/llm) | `models/neohorse-sft-v3-avg3` | 8.4 GB |
| [`asr/`](https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92/tree/main/asr) | `models/gipformer1.5-ft-replay20/onnx` | 272 MB |
| [`punct/`](https://huggingface.co/chispham258/Voice_Agent_Lifemate_73.92/tree/main/punct) | `models/punct-xlmr` | 1.1 GB |

```bash
hf auth login   # repo private: cần token có quyền đọc
hf download chispham258/Voice_Agent_Lifemate_73.92 --local-dir hfw
mkdir -p models/gipformer1.5-ft-replay20
mv hfw/llm models/neohorse-sft-v3-avg3
mv hfw/asr models/gipformer1.5-ft-replay20/onnx
mv hfw/punct models/punct-xlmr
```

Có weights thì bỏ qua được bước 2–7, chạy thẳng bước 8 hoặc Docker.

## 7. Kết quả và ablation (public LB, 634 mẫu)

Các mốc chính:

| Thay đổi | LB |
|---|---|
| chunkformer ASR + NeoHorse-4B thinking b512 (zero-shot) | 35.98 |
| gipformer1.5 fine-tune + replay | 48.79 |
| + beam 8 + punct-xlmr | 54.41 |
| + read rewrite | 55.51 |
| + LoRA SFT r16 trên trajectory Qwen3.8-27B | 68.55 |
| + gold replay cho mẫu teacher fail (v2) | 70.64 |
| retrain trên toàn bộ 1545 id (full) | 72.28 |
| + bảng read rule full train (d30) | 72.90 |
| **+ schema-rename aug (v3) + avg3, d13.7 + fast3** | **73.92** |

Ablation 2×2 trên v3. Hai hiệu ứng cộng dồn, không tương tác:

| | deadline 13.7 s + fast3 | deadline 30 s |
|---|---|---|
| avg3 | **73.92** | 73.12 |
| checkpoint cuối | 72.58 | 72.12 |

Đã thử, không giúp: DPO/RPO (−1.0), thinking budget 1024 (−2.0), merge r16+v2, soup 6 checkpoint (−1.4), nhãn read/write trên tool (−0.8), ASR train trên cả dev (−0.8), thêm replay ViMedCSS/LSVSC, punct XLM-R large, ITN số, hotword, RNN-LM fusion, speculative ngram.

## 8. Kiểm tra

```bash
.venv/bin/pytest -q                                                       # 184 passed, 6 skipped
.venv/bin/python scripts/score.py --split train --submission runs/<run>/submission.jsonl --ids-file data_splits/dev_ids.txt
cd data/train+public_test && PYTHONPATH=public_test python3 -m zaic_tools --split public_test --root . --validate <submission.jsonl>
```

Lưu ý: model cuối train trên cả dev, nên điểm dev của nó không còn là held-out.
