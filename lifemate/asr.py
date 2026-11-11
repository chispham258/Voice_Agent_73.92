"""ASR backends behind one interface: load_asr(name)(paths) -> transcripts, greedy and deterministic.

Each backend is a batch function over 16 kHz mono float32 waveforms; guard() reads the files and turns a
missing/unreadable file into "" without calling the model. Heavy imports (torch, NeMo, chunkformer) stay inside
the loaders so the rest of lifemate does not need them.
"""
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np

from lifemate.data import ROOT

SR = 16000
REPO = Path(__file__).resolve().parent.parent
Transcribe = Callable[[list[Path]], list[str]]

MODELS = {  # key -> (HF id, family)
    "phowhisper-large": ("vinai/PhoWhisper-large", "whisper"),
    "phowhisper-medium": ("vinai/PhoWhisper-medium", "whisper"),
    "whisper-v3-turbo": ("openai/whisper-large-v3-turbo", "whisper"),
    "qwen3-asr-0.6b": ("Qwen/Qwen3-ASR-0.6B-hf", "qwen3asr"),
    "chunkformer-vie": ("khanhld/chunkformer-rnnt-large-vie", "chunkformer"),
    "parakeet-vi": ("nvidia/parakeet-ctc-0.6b-Vietnamese", "parakeet"),
    "chunkformer-ctc": ("khanhld/chunkformer-ctc-large-vie", "chunkformer"),
    "whisper-large-v3": ("openai/whisper-large-v3", "whisper"),
    "erax-wow-turbo": ("erax-ai/EraX-WoW-Turbo-V1.1", "whisper"),
    "gipformer1.5": ("g-group-ai-lab/gipformer1.5-68M-rnnt", "sherpa"),
    "gipformer1": ("g-group-ai-lab/gipformer-68M-rnnt", "sherpa"),
    "zipformer-30m": ("hynt/Zipformer-30M-RNNT-6000h", "sherpa"),  # CC-BY-NC-ND: inference only, no fine-tuning
    "wav2vec2-vi-250h": ("nguyenvulebinh/wav2vec2-base-vietnamese-250h", "wav2vec2"),  # CC-BY-NC
}
# fine-tuned exports (asr_train/): <base>-ft-lm = LifeMate only, <base>-ft-replay = LifeMate + FLEURS/VIVOS replay
for _base in ("gipformer1.5", "gipformer1", "zipformer-30m"):
    for _v in ("lm", "replay", "replay20", "replay40", "replay20p", "replay30", "replayx"):
        MODELS[f"{_base}-ft-{_v}"] = (f"models/{_base}-ft-{_v}/onnx", "sherpa")
MODELS["gipformer1.5-ft-replay20-b8"] = ("models/gipformer1.5-ft-replay20/onnx", "sherpa-b8")  # beam 8 (§17)
MODELS["gipformer1.5-ft-replay30-b8"] = ("models/gipformer1.5-ft-replay30/onnx", "sherpa-b8")
MODELS["gipformer1.5-ft-replayx-b8"] = ("models/gipformer1.5-ft-replayx/onnx", "sherpa-b8")  # plan S5
for _n in (20, 25, 30):  # plan S1b: all train ids (dev included) + replay, fixed epochs
    MODELS[f"gipformer1.5-ft-full{_n}"] = (f"models/gipformer1.5-ft-full{_n}/onnx", "sherpa")
    MODELS[f"gipformer1.5-ft-full{_n}-b8"] = (f"models/gipformer1.5-ft-full{_n}/onnx", "sherpa-b8")
    MODELS[f"gipformer1.5-ft-fullx{_n}"] = (f"models/gipformer1.5-ft-fullx{_n}/onnx", "sherpa")
    MODELS[f"gipformer1.5-ft-fullx{_n}-b8"] = (f"models/gipformer1.5-ft-fullx{_n}/onnx", "sherpa-b8")  # plan S5 + full train
MODELS["chunkformer-vie-ft-replay"] = ("models/chunkformer-vie-ft-replay", "chunkformer")  # asr_train/chunkformer_ft
# VieGem-ASR (5CD-AI, 19/10/2026, CC-BY-NC-SA-4.0, 359M CTC on EmbeddingGemma 2 audio tower; vi + vi-en code-switch).
# Code + weights pinned at 95eae70b21 in third_party/VieGem-ASR (code reviewed: torch/transformers only); encoder
# google/embeddinggemma-2 pinned at 914f7f8914 (06/10/2026, Apache-2.0). Env: .venv-quan.
MODELS["viegem"] = ("third_party/VieGem-ASR", "viegem")
MODELS["viegem-lm"] = ("third_party/VieGem-ASR", "viegem-lm")
VIEGEM_ENCODER_REV = "914f7f89142e33e77833254d9c9b90c3cef7303b"
SHERPA_SUFFIX = {"hynt/Zipformer-30M-RNNT-6000h": "-epoch-20-avg-10"}  # ONNX names differ per repo


def user_turns(item: dict, split: str) -> list[tuple[str, Path, str]]:
    """(turn_key, wav_path, ref_text) for every user turn: history turns u1, u2, ... then the final turn."""
    users = [t for t in item["history"] if t["role"] == "user"]
    out = [(f"u{k}", ROOT / split / t.get("audio", ""), t.get("audio_text", "")) for k, t in enumerate(users, 1)]
    return out + [("final", ROOT / split / item["audio"], item.get("audio_text", ""))]


def read_wave(path: Path) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly  # only when resampling (some ASR venvs have no scipy)
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def guard(fn: Callable[[list[np.ndarray]], list[str]]) -> Transcribe:
    def run(paths: list[Path]) -> list[str]:
        waves = {}
        for i, p in enumerate(paths):
            try:
                waves[i] = read_wave(p)
            except Exception:  # missing or unreadable audio -> empty transcript
                pass
        texts = fn(list(waves.values())) if waves else []
        got = dict(zip(waves, texts))
        return [got.get(i, "").strip() for i in range(len(paths))]
    return run


def _whisper(hf_id: str, device: str):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(hf_id)
    model = WhisperForConditionalGeneration.from_pretrained(hf_id, torch_dtype=torch.float16).to(device).eval()

    @torch.inference_mode()
    def fn(waves):
        feats = proc.feature_extractor(waves, sampling_rate=SR, return_tensors="pt").input_features
        out = model.generate(feats.to(device, torch.float16), language="vi", task="transcribe",
                             num_beams=1, do_sample=False, max_new_tokens=200)
        return proc.batch_decode(out, skip_special_tokens=True)
    return fn


def _qwen3asr(hf_id: str, device: str):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    proc = AutoProcessor.from_pretrained(hf_id)
    proc.tokenizer.padding_side = "left"  # batched generation
    model = AutoModelForMultimodalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device).eval()

    @torch.inference_mode()
    def fn(waves):
        inputs = proc.apply_transcription_request(audio=waves, language="Vietnamese").to(device, torch.bfloat16)
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False, num_beams=1)
        return proc.decode(out[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")
    return fn


def _chunkformer(hf_id: str, device: str):
    import tempfile

    import soundfile as sf
    import torch
    from chunkformer import ChunkFormerModel

    local = REPO / hf_id
    model = ChunkFormerModel.from_pretrained(str(local) if local.is_dir() else hf_id).to(device).eval()
    tmp = Path(tempfile.mkdtemp(prefix="chunkformer-"))

    @torch.inference_mode()
    def fn(waves):  # its API reads files
        paths = []
        for i, w in enumerate(waves):
            paths.append(str(tmp / f"{i}.wav"))
            sf.write(paths[-1], w, SR)
        return [str(t) for t in model.batch_decode(audio_paths=paths, chunk_size=64, left_context_size=128,
                                                   right_context_size=128, total_batch_duration=1800)]
    return fn


def _parakeet(hf_id: str, device: str):
    import nemo.collections.asr as nemo_asr
    import torch
    from huggingface_hub import hf_hub_download

    # restore the HF-cached .nemo directly: from_pretrained() looks for an unpacked copy that is never created
    path = hf_hub_download(hf_id, "parakeet-ctc-0.6b-vi.nemo")
    model = nemo_asr.models.ASRModel.restore_from(path, map_location=device).eval()

    @torch.inference_mode()
    def fn(waves):
        return [h.text for h in model.transcribe(waves, batch_size=len(waves), verbose=False)]
    return fn


def _sherpa_tokens(hf_id: str) -> str:
    """tokens.txt from the repo, or built from its bpe.model ("<piece> <id>" per line) when the repo has none."""
    import tempfile

    import sentencepiece as spm
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return hf_hub_download(hf_id, "tokens.txt")
    except EntryNotFoundError:
        sp = spm.SentencePieceProcessor(model_file=hf_hub_download(hf_id, "bpe.model"))
        out = Path(tempfile.mkdtemp(prefix="sherpa-")) / "tokens.txt"
        out.write_text("".join(f"{sp.id_to_piece(i)} {i}\n" for i in range(sp.get_piece_size())), encoding="utf-8")
        return str(out)


def _wav2vec2(hf_id: str, device: str):
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(hf_id)
    model = Wav2Vec2ForCTC.from_pretrained(hf_id).to(device).eval()

    @torch.inference_mode()
    def fn(waves):  # CTC greedy (argmax), no n-gram LM
        inputs = proc(waves, sampling_rate=SR, return_tensors="pt", padding=True)
        logits = model(inputs.input_values.to(device), attention_mask=inputs.get("attention_mask")).logits
        return proc.batch_decode(logits.argmax(-1))
    return fn


def _sherpa(hf_id: str, device: str, method: str = "greedy_search", paths: int = 4):
    import sherpa_onnx
    from huggingface_hub import hf_hub_download

    # Zipformer RNN-T exported to ONNX (fp32), greedy or modified beam search (deterministic); CPU via sherpa-onnx
    local = Path(hf_id) if Path(hf_id).is_absolute() else REPO / hf_id  # fine-tuned export dir
    if local.is_dir():
        f = {k: str(local / f"{k}.onnx") for k in ("encoder", "decoder", "joiner")}
        tokens = str(local / "tokens.txt")
    else:
        suffix = SHERPA_SUFFIX.get(hf_id, "")
        f = {k: hf_hub_download(hf_id, f"{k}{suffix}.onnx") for k in ("encoder", "decoder", "joiner")}
        tokens = _sherpa_tokens(hf_id)
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(**f, tokens=tokens, num_threads=8,
                                                        sample_rate=SR, feature_dim=80, decoding_method=method,
                                                        max_active_paths=paths)

    def fn(waves):
        streams = []
        for w in waves:
            streams.append(rec.create_stream())
            streams[-1].accept_waveform(SR, w)
        rec.decode_streams(streams)
        return [s.result.text.lower() for s in streams]  # BPE vocab is upper case; the LLM reads lower case
    return fn


def _viegem(path: str, device: str, lm: bool = False):
    import sys
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    root = Path(path).resolve()
    sys.path.insert(0, str(root))
    from asr.model import CTCModel, ModelConfig, greedy_decode
    from asr.text import Units
    ck = torch.load(root / "viegem_asr.pt", map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(ck["model_config"])
    cfg.encoder_id = snapshot_download(cfg.encoder_id, revision=VIEGEM_ENCODER_REV)  # pinned, local after first fetch
    units = Units(ck["gemma_ids"])
    tok = AutoTokenizer.from_pretrained(cfg.encoder_id)
    model = CTCModel(cfg, units.gemma_ids)
    model.load_state_dict(ck["model"], strict=False)
    model = model.to(device).eval()
    dec = None
    if lm:
        from asr.lm_decode import LMDecoder
        words = (root / "lm/viegem_lm.unigrams.txt").read_text(encoding="utf-8").split()
        dec = LMDecoder(str(root / "lm/viegem_lm.bin"), unigrams=words, alpha=0.35, beta=1.5)
        pieces = ["", ""] + tok.convert_ids_to_tokens(units.gemma_ids)

    def fn(waves: list[np.ndarray]) -> list[str]:
        n = max(len(w) for w in waves)
        x = torch.zeros(len(waves), n)
        for i, w in enumerate(waves):
            x[i, : len(w)] = torch.from_numpy(w)
        lens = torch.tensor([len(w) for w in waves])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, olens = model(x.to(device), lens.to(device), streaming=False)
        if dec is None:
            return [units.decode(tok, ids) for ids in greedy_decode(logits, olens)]
        out = []
        for i in range(len(waves)):
            lp = torch.log_softmax(logits[i, : olens[i]].float(), -1).cpu().numpy()
            out.append(units.decode(tok, dec.decode(lp, pieces, beam_width=32)))
        return out
    return fn


LOADERS = {"whisper": _whisper, "qwen3asr": _qwen3asr, "chunkformer": _chunkformer, "parakeet": _parakeet,
           "sherpa": _sherpa, "wav2vec2": _wav2vec2, "viegem": _viegem,
           "viegem-lm": lambda hf_id, device: _viegem(hf_id, device, lm=True),
           "sherpa-b8": lambda hf_id, device: _sherpa(hf_id, device, "modified_beam_search", 8)}


def load_asr(name: str, device: str = "cuda") -> Transcribe:
    hf_id, family = MODELS[name]
    return guard(LOADERS[family](hf_id, device))
