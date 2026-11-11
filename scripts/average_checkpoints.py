"""Checkpoint averaging within one LoRA run (plan R2): merge each adapter into the base, average uniformly, save like
scripts/train_sft.py --merged (save_pretrained + tokenizer).

    CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 .venv-sft/bin/python scripts/average_checkpoints.py \
        --adapters models/neohorse-sft-full-lora/checkpoint-{1200,1400,1474} --out models/neohorse-sft-full-avg3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge_models import mean_state, merged_lora_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = json.load(open(a.adapters[0] / "adapter_config.json"))["base_model_name_or_path"]
    states = [merged_lora_state(base, p) for p in a.adapters]
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model.load_state_dict(mean_state(states), strict=True)
    model.save_pretrained(str(a.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(str(a.out))
    print(f"averaged {len(states)} -> {a.out}")


if __name__ == "__main__":
    main()
