"""Word-level punctuation + capitalisation labels for training a restorer that maps ASR-style text back to written text.

    .venv/bin/python scripts/make_punct_data.py

Each user turn's audio_text becomes {"words": [...], "labels": [...]}: words are what an ASR backend emits (lowercase,
no punctuation, numbers spelled out by normalize_target), labels are "<case><punct>" for each word, case in
{l, T, U} (lower, Title, UPPER) and punct in {"", ",", ".", "?", "!"} — the mark that follows the word.
Outputs data_asr/punct/{train,dev}.jsonl (train = train split minus dev ids, plus FLEURS-vi train raw transcriptions).
--assistant also adds the assistant replies in those samples' history (written Vietnamese) -> data_asr/punct-asst/.
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.asr import user_turns  # noqa: E402
from lifemate.asr_data import normalize_target  # noqa: E402
from lifemate.data import load_split  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data_asr" / "punct"
PUNCT = {",": ",", ";": ",", ":": ",", ".": ".", "…": ".", "?": "?", "!": "!"}


def labelled(text: str) -> dict:
    words, labels = [], []
    for tok in unicodedata.normalize("NFC", text).split():
        core = tok.strip("\"'“”‘’()[]«»")
        mark = ""
        while core and not core[-1].isalnum():
            mark = PUNCT.get(core[-1], mark) if not mark else mark
            core = core[:-1]
        core = core.lstrip("-–—")
        if not core:
            if mark and labels:  # stray mark ("abc ?")
                labels[-1] = labels[-1][0] + mark
            continue
        spoken = normalize_target(core).split()
        if not spoken:
            continue
        if core.isupper() and len(core) > 1 and not any(c.isdigit() for c in core):
            case = "U"
        elif core[0].isupper():
            case = "T"
        else:
            case = "l"
        for i, w in enumerate(spoken):
            words.append(w)
            labels.append((case if (case == "U" or i == 0) and not w.isdigit() else "l") + (mark if i == len(spoken) - 1 else ""))
    return {"words": words, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant", action="store_true")
    a = ap.parse_args()
    out = OUT.with_name("punct-asst") if a.assistant else OUT
    out.mkdir(parents=True, exist_ok=True)
    dev = set((REPO / "data_splits" / "dev_ids.txt").read_text().split())
    tr, dv = [], []
    for r in load_split("train"):
        for _, _, ref in user_turns(r, "train"):
            (dv if r["id"] in dev else tr).append(labelled(ref))
        if a.assistant and r["id"] not in dev:
            tr += [labelled(h["text"]) for h in r.get("history") or [] if h.get("role") == "assistant" and h.get("text")]
    fleurs = REPO / "data_asr" / "raw" / "hf"
    tsvs = list(fleurs.rglob("vi_vn/train.tsv"))
    if tsvs:
        with open(tsvs[0], encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                tr.append(labelled(row[2]))
    for name, rows in (("train", tr), ("dev", dv)):
        rows = [x for x in rows if x["words"]]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
