"""ASR fine-tune data: normalised targets and key/wav/txt manifests (one row per user turn).

Targets are lower case, NFC, no punctuation, numbers in spoken form; the same normaliser is used for LifeMate
train/dev turns and for the replay sets, so every training set speaks the same text format.
"""
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple

from num2words import num2words

from lifemate.asr import user_turns
from lifemate.data import load_split

DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


class Utt(NamedTuple):
    key: str
    wav: Path
    text: str


def _number(m: re.Match) -> str:
    s = m.group()
    if len(s) >= 7:  # phone / account numbers are read digit by digit
        return " ".join(DIGITS[int(c)] for c in s)
    return f" {num2words(int(s), lang='vi')} "


def normalize_target(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    t = re.sub(r"(\d{1,2}):(\d{2})", r"\1 giờ \2 phút", t)
    t = t.replace("%", " phần trăm")
    t = re.sub(r"\d+", _number, t)
    t = re.sub(r"[^\w\s]|_", " ", t)
    return " ".join(t.split())


def lifemate_utts(split: str, ids: set[str] | None, exclude: set[str]) -> list[Utt]:
    """Every user turn (history + final) of the split's samples in `ids` (all if None), minus `exclude` ids."""
    out = []
    for r in load_split(split):
        if r["id"] in exclude or (ids is not None and r["id"] not in ids):
            continue
        for turn, wav, ref in user_turns(r, split):
            out.append(Utt(f"{r['id']}__{turn}", wav.resolve(), normalize_target(ref)))
    return out


def write_tsv(utts: list[Utt], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("key\twav\ttxt\n")
        for u in utts:
            f.write(f"{u.key}\t{u.wav}\t{u.text}\n")
