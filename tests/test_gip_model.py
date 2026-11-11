"""gipformer PyTorch loader: strict weights and parity with the sherpa-onnx transcripts. Runs only in .venv-icefall."""
import json
from pathlib import Path

import pytest

pytest.importorskip("k2")
pytest.importorskip("kaldifeat")

from asr_train.gip_model import fbank, greedy_decode, load_gipformer  # noqa: E402
from lifemate.asr import read_wave  # noqa: E402
from lifemate.asr_data import lifemate_utts  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402

REPOS = ["g-group-ai-lab/gipformer1.5-68M-rnnt", "g-group-ai-lab/gipformer-68M-rnnt", "hynt/Zipformer-30M-RNNT-6000h"]


@pytest.mark.parametrize("repo", REPOS)
def test_state_dict_strict(repo):
    model, sp, params = load_gipformer(repo, "cpu")  # loads with strict=True inside
    n = sum(p.numel() for p in model.parameters())
    assert sp.get_piece_size() == 2000
    assert (n == 69651511) if "gipformer" in repo else (n == 25978115)


@pytest.mark.parametrize("repo,hyps", [("g-group-ai-lab/gipformer1.5-68M-rnnt", "runs/asr-gipformer1.5/hyps.jsonl"),
                                       ("hynt/Zipformer-30M-RNNT-6000h", "runs/asr-zipformer-30m/hyps.jsonl")])
def test_parity_with_sherpa(repo, hyps):
    ref = {(r["id"], r["turn"]): r["text"] for r in map(json.loads, open(hyps, encoding="utf-8"))}
    utts = lifemate_utts("train", set(load_ids(Path("data_splits/dev_ids.txt"))), exclude=set())[:100]
    model, sp, _ = load_gipformer(repo, "cuda")
    feats, lens = fbank([read_wave(u.wav) for u in utts], "cuda")
    got = greedy_decode(model, feats, lens, sp)
    same = sum(g == ref[tuple(u.key.split("__"))] for g, u in zip(got, utts))
    assert same >= 95, same
