"""Export a (fine-tuned) gipformer/Zipformer checkpoint to the sherpa-onnx layout: encoder/decoder/joiner.onnx + tokens.txt.

    .venv-icefall/bin/python -m asr_train.gip_export --init g-group-ai-lab/gipformer1.5-68M-rnnt \
        --ckpt models/gipformer1.5-ft/best.pt --out models/gipformer1.5-ft/onnx

Same steps as icefall's zipformer/export-onnx.py (non-streaming, fp32, opset 13), minus its checkpoint discovery.
"""
import argparse
import importlib.util
import shutil
from pathlib import Path

from asr_train.gip_model import ICEFALL, load_gipformer


def _export_module():
    spec = importlib.util.spec_from_file_location("icefall_export_onnx", ICEFALL / "egs/librispeech/ASR/zipformer/export-onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_onnx(hf_id: str, ckpt: Path | None, out: Path) -> None:
    import torch

    with torch.no_grad():  # as icefall's export main(): tracing with autograd on fails the trace check
        _export(hf_id, ckpt, out)


def _export(hf_id: str, ckpt: Path | None, out: Path) -> None:
    from lifemate.asr import _sherpa_tokens

    model, _, _ = load_gipformer(hf_id, "cpu", init_from=ckpt)
    ex = _export_module()
    from scaling_converter import convert_scaled_to_non_scaled

    model.eval()
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)
    out.mkdir(parents=True, exist_ok=True)
    enc = ex.OnnxEncoder(encoder=model.encoder, encoder_embed=model.encoder_embed, encoder_proj=model.joiner.encoder_proj)
    dec = ex.OnnxDecoder(decoder=model.decoder, decoder_proj=model.joiner.decoder_proj)
    joi = ex.OnnxJoiner(output_linear=model.joiner.output_linear)
    ex.export_encoder_model_onnx(enc, str(out / "encoder.onnx"), max_len=-1, dynamic_axes=1, use_int32_inputs=0,
                                 keep_x_lens=-1, opset_version=13)
    ex.export_decoder_model_onnx(dec, str(out / "decoder.onnx"), dynamic_axes=1, use_int32_inputs=0, opset_version=13)
    ex.export_joiner_model_onnx(joi, str(out / "joiner.onnx"), dynamic_axes=1, opset_version=13)
    shutil.copy(_sherpa_tokens(hf_id), out / "tokens.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="HF repo the checkpoint was fine-tuned from (architecture + BPE)")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    export_onnx(a.init, a.ckpt, a.out)
    print("exported", a.out)


if __name__ == "__main__":
    main()
