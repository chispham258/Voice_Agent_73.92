"""Zipformer RNN-T (gipformer 1/1.5, hynt Zipformer-30M) as an icefall PyTorch model, for fine-tuning and parity checks.

icefall is the pinned clone in third_party/icefall (asr_train/setup_icefall.sh). Its train.py imports lhotse, which we
do not need, so lhotse is stubbed the way gipformer's own infer_pytorch.py does it.
"""
import importlib.abc
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ICEFALL = REPO / "third_party" / "icefall"
SR = 16000

# icefall zipformer args per checkpoint family (gipformer = recipe defaults + CTC head; hynt = the "small" recipe)
ARCH = {
    "gipformer": {"use_ctc": True},
    "hynt": {"num_encoder_layers": "2,2,2,2,2,2", "feedforward_dim": "512,768,768,768,768,768",
             "encoder_dim": "192,256,256,256,256,256", "encoder_unmasked_dim": "192,192,192,192,192,192"},
}


class _Stub(types.ModuleType):
    class _Dummy:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, *a, **kw):
            return self

        def __getattr__(self, name):
            return type(self)()

    def __getattr__(self, name):
        return self._Dummy


class _LhotseStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lhotse" or fullname.startswith("lhotse."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _Stub(spec.name)
        mod.__path__, mod.__file__, mod.__version__ = [], "<lhotse stub>", "0.0.0"
        return mod

    def exec_module(self, module):
        pass


def _setup_icefall():
    if not any(isinstance(f, _LhotseStub) for f in sys.meta_path):
        sys.meta_path.insert(0, _LhotseStub())
    for p in (ICEFALL, ICEFALL / "egs/librispeech/ASR", ICEFALL / "egs/librispeech/ASR/zipformer"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _family(hf_id) -> str:
    return "hynt" if "Zipformer-30M" in str(hf_id) else "gipformer"


def _state_dict(hf_id):
    import torch
    from huggingface_hub import hf_hub_download

    p = Path(hf_id)
    if p.is_file():  # our own fine-tuned checkpoint
        return torch.load(p, map_location="cpu", weights_only=True)["model"]
    if _family(hf_id) == "hynt":  # only a TorchScript export is published; its encoder sits one level deeper
        sd = torch.jit.load(hf_hub_download(hf_id, "jit_script.pt"), map_location="cpu").state_dict()
        return {k.replace("encoder.encoder.", "encoder.", 1): v for k, v in sd.items()
                if not k.startswith("encoder.encoder_embed.")}  # duplicate of encoder_embed.* in the export
    return torch.load(hf_hub_download(hf_id, "model.pt"), map_location="cpu", weights_only=True)["model"]


def load_gipformer(hf_id, device: str, init_from=None):
    """(model, sentencepiece, params). hf_id picks the architecture and BPE; init_from (a .pt) overrides weights."""
    import sentencepiece as spm
    from huggingface_hub import hf_hub_download

    _setup_icefall()
    from train import get_model, get_params, get_parser

    args = get_parser().parse_args([])  # recipe defaults, incl. loss scales used by train.compute_loss
    for k, v in ARCH[_family(hf_id)].items():
        setattr(args, k, v)
    params = get_params()
    params.update(vars(args))
    params.blank_id, params.vocab_size = 0, 2000

    model = get_model(params)
    model.load_state_dict(_state_dict(init_from or hf_id), strict=True)
    model.to(device).eval()
    bpe = "bpe.model"
    sp = spm.SentencePieceProcessor(model_file=hf_hub_download(str(hf_id), bpe))
    return model, sp, params


_FBANK = {}


def fbank(waves: list[np.ndarray], device):
    """80-bin kaldi fbank as sherpa-onnx computes it (dither 0, snip_edges False, high_freq -400), log(1e-10) padded."""
    import kaldifeat
    import torch
    from torch.nn.utils.rnn import pad_sequence

    if str(device) not in _FBANK:
        o = kaldifeat.FbankOptions()
        o.device = torch.device(device)
        o.frame_opts.dither = 0
        o.frame_opts.snip_edges = False
        o.frame_opts.samp_freq = SR
        o.mel_opts.num_bins = 80
        o.mel_opts.high_freq = -400
        _FBANK[str(device)] = kaldifeat.Fbank(o)
    feats = _FBANK[str(device)]([torch.from_numpy(w).to(device) for w in waves])
    lens = torch.tensor([f.size(0) for f in feats], device=device)
    return pad_sequence(feats, batch_first=True, padding_value=math.log(1e-10)), lens


def greedy_decode(model, feats, feat_lens, sp) -> list[str]:
    import torch
    from beam_search import greedy_search_batch

    with torch.no_grad():
        enc, enc_lens = model.forward_encoder(feats, feat_lens)
        hyps = greedy_search_batch(model=model, encoder_out=enc, encoder_out_lens=enc_lens)
    return [sp.decode(h).lower() for h in hyps]
