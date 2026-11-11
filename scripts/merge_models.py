"""Linear merge of two fine-tunes of the same base (plan item C, Evolutionary Model Merging 2403.13187 grid step).

    .venv-sft/bin/python scripts/merge_models.py --a models/neohorse-sft-r16 --b models/neohorse-sft-r16-v2 \
        --alpha 0.3 0.5 0.7 --out-prefix models/neohorse-merge-r16-v2

W = (1 - alpha) * W_a + alpha * W_b, computed in fp32, saved in the original dtype. With a shared base this equals
base + (1 - alpha) * delta_a + alpha * delta_b (LoRA delta interpolation). Non-weight files are copied from --b.
"""
import argparse
import shutil
from pathlib import Path


def lerp_state(a: dict, b: dict, alpha: float) -> dict:
    if a.keys() != b.keys():
        raise ValueError(f"key mismatch: {sorted(a.keys() ^ b.keys())[:5]}")
    return {k: ((1 - alpha) * a[k].float() + alpha * b[k].float()).to(a[k].dtype) for k in a}


def mean_state(states: list[dict]) -> dict:
    """Uniform average of several state dicts (checkpoint averaging within one run, plan R2)."""
    keys = states[0].keys()
    if any(s.keys() != keys for s in states):
        raise ValueError("key mismatch between checkpoints")
    return {k: (sum(s[k].float() for s in states) / len(states)).to(states[0][k].dtype) for k in keys}


def merged_lora_state(base: str, adapter: Path) -> dict:
    """Base + LoRA adapter merged (merge before averaging: a mean of A and B is not the mean of the products B @ A)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    return {k: v.clone() for k, v in PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().state_dict().items()}


def main():
    from safetensors.torch import load_file, save_file
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--alpha", nargs="+", type=float, required=True, help="weight on --b")
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    sa, sb = load_file(args.a / "model.safetensors"), load_file(args.b / "model.safetensors")
    for alpha in args.alpha:
        out = Path(f"{args.out_prefix}-a{alpha:g}")
        out.mkdir(parents=True, exist_ok=True)
        for f in args.b.iterdir():
            if f.is_file() and f.name != "model.safetensors":
                shutil.copy(f, out / f.name)
        save_file(lerp_state(sa, sb, alpha), str(out / "model.safetensors"), metadata={"format": "pt"})
        print(out)


if __name__ == "__main__":
    main()
