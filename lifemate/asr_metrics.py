"""ASR quality metrics against the train transcripts (audio_text): WER, CER, BLEU, chrF, keyword recall.

All metrics run on normalize_text output so casing and punctuation do not count as errors.
keyword_recall measures what matters downstream: are the strings the gold tool calls need
(names, message content, places) recoverable from the hypothesis.
"""
import re
import unicodedata

import jiwer
from sacrebleu.metrics import BLEU, CHRF

# punctuation (and _), except . , : between two digits (6:30, 500.000)
_PUNCT = re.compile(r"(?!(?<=\d)[.,:](?=\d))(?:[^\w\s]|_)")


def normalize_text(s: str) -> str:
    """NFC, lowercase, punctuation removed except . , : between digits, whitespace collapsed."""
    s = _PUNCT.sub(" ", unicodedata.normalize("NFC", s).lower())
    return " ".join(s.split())


def gold_keywords(row: dict) -> list[str]:
    """String arguments of the gold calls that occur verbatim (after normalisation) in the transcript."""
    text = normalize_text(row["audio_text"])
    out = []
    for c in row["label"]["tool_calls"]:
        for v in (c.get("arguments") or {}).values():
            if isinstance(v, str):
                k = normalize_text(v)
                if k and k in text and k not in out:
                    out.append(k)
    return out


def keyword_recall(refs_keywords: list[list[str]], hyps: list[str]) -> float:
    """Micro-averaged share of keywords found as substrings of the normalised hypothesis."""
    total = found = 0
    for kws, h in zip(refs_keywords, hyps):
        h = normalize_text(h)
        total += len(kws)
        found += sum(normalize_text(k) in h for k in kws)
    return found / total if total else float("nan")


def asr_metrics(refs: list[str], hyps: list[str], keywords: list[list[str]] | None = None) -> dict:
    r = [normalize_text(x) for x in refs]
    h = [normalize_text(x) for x in hyps]
    out = {
        "wer": jiwer.wer(r, h),
        "cer": jiwer.cer(r, h),
        "bleu": BLEU(tokenize="none", effective_order=True).corpus_score(h, [r]).score,
        "chrf": CHRF().corpus_score(h, [r]).score,
    }
    if keywords is not None:
        out["keyword_recall"] = keyword_recall(keywords, hyps)
    return out
