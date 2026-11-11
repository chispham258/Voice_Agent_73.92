"""Train the punctuation + capitalisation restorer (token classification) on data_asr/punct/{train,dev}.jsonl.

    CUDA_VISIBLE_DEVICES=2 .venv-quan/bin/python -m asr_train.punct_train --base FacebookAI/xlm-roberta-base \
        --out models/punct-xlmr

Loss on the first sub-token of each word; best epoch by dev macro-F1 over the punctuation marks. Seeds fixed.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 2026


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def encode(tok, rows, lab2id):
    enc = tok([r["words"] for r in rows], is_split_into_words=True, truncation=True, max_length=256)
    out = []
    for b, r in enumerate(rows):
        y, seen = [], set()
        for wid in enc.word_ids(b):
            if wid is None or wid in seen:
                y.append(-100)
            else:
                seen.add(wid)
                y.append(lab2id.get(r["labels"][wid], lab2id["l"]))
        out.append({"input_ids": enc["input_ids"][b], "attention_mask": enc["attention_mask"][b], "labels": y})
    return out


def collate(items, pad_id):
    n = max(len(x["input_ids"]) for x in items)
    f = lambda k, v: torch.tensor([x[k] + [v] * (n - len(x[k])) for x in items])  # noqa: E731
    return {"input_ids": f("input_ids", pad_id), "attention_mask": f("attention_mask", 0), "labels": f("labels", -100)}


def punct_f1(gold: list[str], pred: list[str]) -> dict:
    res = {}
    for m in (",", ".", "?"):
        tp = sum(g[1:] == m and p[1:] == m for g, p in zip(gold, pred))
        fp = sum(g[1:] != m and p[1:] == m for g, p in zip(gold, pred))
        fn = sum(g[1:] == m and p[1:] != m for g, p in zip(gold, pred))
        res[m] = 2 * tp / max(1, 2 * tp + fp + fn)
    res["case_acc"] = sum(g[0] == p[0] for g, p in zip(gold, pred)) / max(1, len(gold))
    res["macro"] = sum(res[m] for m in (",", ".", "?")) / 3
    return res


@torch.no_grad()
def evaluate(model, data, rows, id2label, pad_id, device):
    model.eval()
    gold, pred = [], []
    for i in range(0, len(data), 64):
        batch = collate(data[i:i + 64], pad_id)
        logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
        p = logits.argmax(-1).cpu()
        for b in range(p.size(0)):
            m = batch["labels"][b] != -100
            pred += [id2label[int(x)] for x in p[b][m]]
            gold += [id2label[int(x)] for x in batch["labels"][b][m]]
    return punct_f1(gold, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--data", type=Path, default=Path("data_asr/punct"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train, dev = read(a.data / "train.jsonl"), read(a.data / "dev.jsonl")
    labels = sorted({x for r in train for x in r["labels"]} | {"l"}, key=lambda s: (-Counter(
        x for r in train for x in r["labels"])[s], s))
    lab2id = {s: i for i, s in enumerate(labels)}
    id2label = dict(enumerate(labels))
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForTokenClassification.from_pretrained(a.base, num_labels=len(labels), id2label=id2label,
                                                            label2id=lab2id).cuda()
    tr, dv = encode(tok, train, lab2id), encode(tok, dev, lab2id)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    best = -1.0
    a.out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(tr)))
        random.Random(SEED + ep).shuffle(order)
        tot = 0.0
        for i in range(0, len(order), a.bs):
            batch = {k: v.cuda() for k, v in collate([tr[j] for j in order[i:i + a.bs]], tok.pad_token_id).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        ev = evaluate(model, dv, dev, id2label, tok.pad_token_id, "cuda")
        print(json.dumps({"epoch": ep, "loss": tot / (len(order) / a.bs)} | {k: round(v, 4) for k, v in ev.items()}), flush=True)
        if ev["macro"] > best:
            best = ev["macro"]
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
    print("best macro F1", best)


if __name__ == "__main__":
    main()
