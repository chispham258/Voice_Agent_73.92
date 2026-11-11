from pathlib import Path

import numpy as np

from lifemate.asr import guard, user_turns
from lifemate.data import ROOT, load_split
from lifemate.prompt import asr_texts, build_messages

ROWS = {r["id"]: r for r in load_split("train")}


def test_user_turns_train_0008():
    item = ROWS["train_0008"]
    turns = user_turns(item, "train")
    assert [k for k, _, _ in turns] == ["u1", "u2", "final"]
    assert turns[0][1] == ROOT / "train" / "audio/train_0008/train_0008_u1.wav" and turns[0][1].exists()
    assert turns[1][2] == "Xóa cái sớm nhất giúp tôi nhé."
    assert turns[2][2] == item["audio_text"]


def test_missing_audio_empty():
    seen = []

    def fake(waves):
        seen.append([len(w) for w in waves])
        return ["xin chào"] * len(waves)

    ok = ROOT / "train" / "audio/train_0008/train_0008_u1.wav"
    out = guard(fake)([Path("/nonexistent/a.wav"), ok])
    assert out == ["", "xin chào"]
    assert len(seen) == 1 and len(seen[0]) == 1 and seen[0][0] > 16000  # only the readable file, at 16 kHz


def test_guard_all_missing_skips_model():
    out = guard(lambda waves: (_ for _ in ()).throw(AssertionError("called")))([Path("/nope.wav")])
    assert out == [""]


def test_hyp_texts_order():
    item = ROWS["train_0008"]
    hyps = {("train_0008", "u1"): "một", ("train_0008", "u2"): "hai", ("train_0008", "final"): "ba"}
    user, hist = asr_texts(item, hyps)
    assert (user, hist) == ("ba", ["một", "hai"])
    msgs = build_messages(item, user, hist)
    assert [m["content"] for m in msgs if m["role"] == "user"] == ["một", "hai", "ba"]


def test_asr_texts_missing_turn_falls_back_empty():
    item = ROWS["train_0008"]
    assert asr_texts(item, {("train_0008", "final"): "ba"}) == ("ba", ["", ""])


def test_guard_resamples_to_16k(tmp_path):
    import wave
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes((np.zeros(8000, dtype=np.int16)).tobytes())
    got = []
    guard(lambda waves: got.extend(waves) or ["x"])([p])
    assert len(got[0]) == 16000 and got[0].dtype == np.float32


def test_every_model_has_a_loader_and_round2_models_listed():
    from lifemate.asr import LOADERS, MODELS

    assert all(family in LOADERS for _, family in MODELS.values())
    for name in ("gipformer1.5", "gipformer1", "chunkformer-ctc", "whisper-large-v3", "erax-wow-turbo"):
        assert name in MODELS
    assert MODELS["gipformer1.5"] == ("g-group-ai-lab/gipformer1.5-68M-rnnt", "sherpa")


def test_noncommercial_candidates_listed():
    from lifemate.asr import LOADERS, MODELS

    assert MODELS["zipformer-30m"] == ("hynt/Zipformer-30M-RNNT-6000h", "sherpa")
    assert MODELS["wav2vec2-vi-250h"] == ("nguyenvulebinh/wav2vec2-base-vietnamese-250h", "wav2vec2")
    assert "wav2vec2" in LOADERS


def test_chunkformer_ft_dir_loads():
    import pytest

    from lifemate.asr import REPO, load_asr

    pytest.importorskip("chunkformer")
    if not (REPO / "models/chunkformer-vie-ft-replay/pytorch_model.pt").exists():
        pytest.skip("fine-tuned chunkformer not built")
    utts = [p for _, p, _ in user_turns(ROWS["train_0008"], "train")]
    assert all(load_asr("chunkformer-vie-ft-replay", "cuda")(utts))


def test_beam8_variant_uses_modified_beam_search(monkeypatch):
    import sys
    import types

    from lifemate.asr import LOADERS, MODELS, REPO

    assert MODELS["gipformer1.5-ft-replay20-b8"] == ("models/gipformer1.5-ft-replay20/onnx", "sherpa-b8")
    seen = {}
    fake = types.SimpleNamespace(OfflineRecognizer=types.SimpleNamespace(
        from_transducer=lambda **kw: seen.update(kw) or object()))
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr("pathlib.Path.is_dir", lambda self: True)
    LOADERS["sherpa-b8"]("models/gipformer1.5-ft-replay20/onnx", "cpu")
    assert seen["decoding_method"] == "modified_beam_search" and seen["max_active_paths"] == 8
    assert seen["encoder"] == str(REPO / "models/gipformer1.5-ft-replay20/onnx/encoder.onnx")
