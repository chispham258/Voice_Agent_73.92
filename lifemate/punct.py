"""Punctuation + capitalisation restorer for ASR text (token classification over words, asr_train/punct_train.py).

    restore = load_punct("models/punct-xlmr")      # needs torch + transformers
    restore(["mở vtv sáu trên tivi nhé"])          # -> ["Mở VTV sáu trên tivi nhé."]

Labels are "<case><punct>" per word (see scripts/make_punct_data.py): case l/T/U, punct "", ",", ".", "?", "!".
Greedy argmax over the first sub-token of each word: deterministic.
"""
from pathlib import Path


def apply_labels(words: list[str], labels: list[str]) -> str:
    out = []
    for w, lab in zip(words, labels):
        case, mark = lab[0], lab[1:]
        w = w.upper() if case == "U" else (w[:1].upper() + w[1:] if case == "T" else w)
        out.append(w + mark)
    return " ".join(out)


def load_punct(path: str | Path, device: str = "cuda", batch: int = 32):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForTokenClassification.from_pretrained(str(path)).to(device).eval()
    id2label = model.config.id2label

    @torch.inference_mode()
    def restore(texts: list[str]) -> list[str]:
        out = []
        for i in range(0, len(texts), batch):
            ws = [t.split() for t in texts[i:i + batch]]
            enc = tok(ws, is_split_into_words=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
            pred = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu()
            for b, words in enumerate(ws):
                labels, seen = ["l"] * len(words), set()
                for t, wid in enumerate(enc.word_ids(b)):
                    if wid is not None and wid not in seen:
                        seen.add(wid)
                        labels[wid] = id2label[int(pred[b, t])]
                out.append(apply_labels(words, labels) if words else "")
        return out
    return restore
