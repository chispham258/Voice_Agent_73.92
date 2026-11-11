"""gipformer fine-tune loop and ONNX export round trip. Runs only in .venv-icefall (k2 + kaldifeat + sherpa-onnx)."""
from pathlib import Path

import pytest

pytest.importorskip("k2")
pytest.importorskip("kaldifeat")

from asr_train.gip_export import export_onnx  # noqa: E402
from asr_train.gip_finetune import compute_batch_loss, make_optimizer  # noqa: E402
from asr_train.gip_model import load_gipformer  # noqa: E402
from lifemate.asr import _sherpa, read_wave  # noqa: E402
from lifemate.asr_data import lifemate_utts  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402

GIP = "g-group-ai-lab/gipformer1.5-68M-rnnt"
DEV = set(load_ids(Path("data_splits/dev_ids.txt")))


def test_overfit_tiny():
    utts = lifemate_utts("train", None, exclude=DEV)[:16]
    model, sp, params = load_gipformer(GIP, "cuda")
    opt, sched = make_optimizer(model, lr=3e-3)
    waves, texts = [read_wave(u.wav) for u in utts], [u.text for u in utts]
    losses = []
    for step in range(30):
        loss = compute_batch_loss(model, sp, params, waves, texts, "cuda", step=step, spec_aug=False)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step_batch(step)
        losses.append(loss.item())
    assert losses[-1] <= 0.5 * losses[0], losses


def test_export_roundtrip_matches_stock(tmp_path):
    export_onnx(GIP, None, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} >= {"encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"}
    utts = lifemate_utts("train", DEV, exclude=set())[:5]
    waves = [read_wave(u.wav) for u in utts]
    assert _sherpa(str(tmp_path), "cpu")(waves) == _sherpa(GIP, "cpu")(waves)
