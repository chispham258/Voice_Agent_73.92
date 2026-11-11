"""LoRA SFT of NeoHorse on data/sft/train.jsonl (scripts/build_sft_data.py), loss on teacher turns only.

    CUDA_VISIBLE_DEVICES=3 .venv-sft/bin/python scripts/train_sft.py --config configs/sft/neohorse-lora-r16.json \
        --data data/sft/train.jsonl --out models/neohorse-sft-r16-lora --merged models/neohorse-sft-r16 [--limit 20 --max-steps 5]

Resumes from the newest checkpoint in --out. *_cot variants are rendered with enable_thinking=True, *_out with
enable_thinking=False (each matches its inference mode). Examples longer than max_len or whose template is not
prefix-stable are skipped and counted.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.sft_mask import assistant_spans, keep_positions, to_template_messages  # noqa: E402


def encode(tok, ex: dict, max_len: int) -> dict | None:
    msgs = to_template_messages(ex["messages"])
    think = ex["variant"].endswith("cot")
    render = lambda ms, gen=False: tok.apply_chat_template(  # noqa: E731
        ms, tools=ex["tools"], tokenize=False, add_generation_prompt=gen, enable_thinking=think)
    spans = assistant_spans(render, msgs, ex["train_from"])
    if not spans:
        return None
    enc = tok(render(msgs), add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [t if any(a <= s < b for a, b in spans) else -100 for t, (s, _) in zip(ids, enc["offset_mapping"])]
    return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    import torch
    pad = lambda xs, v: [x + [v] * (n - len(x)) for x in xs]  # noqa: E731
    ids = pad([b["input_ids"] for b in batch], pad_id)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(pad([b["labels"] for b in batch], -100)),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--merged", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=-1)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    rows = [json.loads(line) for line in a.data.read_text(encoding="utf-8").splitlines()][:a.limit]
    data, skipped = [], 0
    for ex in rows:
        e = encode(tok, ex, cfg["max_len"])
        if e is None or not any(t != -100 for t in e["labels"]):
            skipped += 1
            continue
        data.append(e)
    print(f"{len(data)} examples, {skipped} skipped", flush=True)

    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=str(a.out), num_train_epochs=cfg["epochs"], max_steps=a.max_steps, learning_rate=cfg["lr"],
        lr_scheduler_type=cfg["scheduler"], warmup_steps=cfg["warmup_ratio"],  # transformers 5: float = ratio
        per_device_train_batch_size=cfg["per_device_batch"], gradient_accumulation_steps=cfg["grad_accum"],
        bf16=True, logging_steps=10, save_steps=cfg["save_steps"], save_total_limit=3, report_to=[],
        seed=cfg["seed"], data_seed=cfg["seed"], remove_unused_columns=False, gradient_checkpointing=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    class SFTTrainer(Trainer):
        """Logits only at labelled positions: vocab 248k x 13k tokens would otherwise cost > 6 GB per example."""
        loss_is_scaled_for_ga = False  # our loss is a per-example mean: Trainer must divide by grad_accum itself

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            assert labels.shape[0] == 1, "per_device_batch must be 1"
            keep = torch.tensor(keep_positions(labels[0].tolist()), device=labels.device)
            out = model(**inputs, logits_to_keep=keep)
            loss = torch.nn.functional.cross_entropy(out.logits[0], labels[0][keep + 1])
            return (loss, out) if return_outputs else loss

    trainer = SFTTrainer(model=model, args=args, train_dataset=data, data_collator=lambda b: collate(b, pad_id))
    resume = any(a.out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(a.out / "final"))
    if a.merged:
        merged = model.merge_and_unload()
        merged.save_pretrained(str(a.merged), safe_serialization=True)
        tok.save_pretrained(str(a.merged))
        print(f"merged -> {a.merged}")


if __name__ == "__main__":
    main()
