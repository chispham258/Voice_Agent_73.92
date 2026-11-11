"""Retrieval few-shot: gold tool calls of the k most similar train samples, shown in the system prompt.

Config keys: fewshot_k (0/missing = off), fewshot_pool ("nodev": train minus dev ids, "all": full train),
fewshot_unseen (dev eval only: drop pool samples sharing any app with the target's gold calls, to mimic
public-test apps never seen in train). Deterministic: rapidfuzz token_set_ratio, ties by sample id.
With fewshot_demos (a file from scripts/build_demo_pool.py), TraceFewShot retrieves teacher traces rendered exactly
as SFT few-shot examples were trained on, placed at the end of the system prompt (at_end).
"""
import json
from pathlib import Path

from rapidfuzz import fuzz

from lifemate.asr_data import normalize_target
from lifemate.sft_data import DEMO_HEAD

HEADER = ("Ví dụ cách gọi tool cho các yêu cầu tương tự (chỉ tham khảo cách chọn tool và tham số; "
          "giá trị phải lấy từ yêu cầu hiện tại và kết quả tool):")
DEV_IDS = Path(__file__).resolve().parent.parent / "data_splits" / "dev_ids.txt"


def _apps(calls: list[dict]) -> set[str]:
    return {c["name"].split(".", 1)[0] for c in calls if not c["name"].startswith("sys.")}


def mask_ids(value):
    """ID-like args ("id", "*_id") -> "<ID>", recursively: the model must read IDs, not copy them."""
    if isinstance(value, dict):
        return {k: "<ID>" if k == "id" or k.endswith("_id") else mask_ids(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_ids(v) for v in value]
    return value


class TraceFewShot:
    at_end = True

    def __init__(self, demos: list[dict], k: int = 3):
        """demos: {"id", "text", "apps", "demo"}."""
        self.k = k
        self.pool = [{**d, "apps": set(d["apps"]), "norm": normalize_target(d["text"])} for d in demos]

    @classmethod
    def from_file(cls, path, k: int = 3):
        return cls([json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()], k=k)

    def select(self, item: dict, user_text: str) -> list[dict]:
        installed = set(item["context"].get("installed_apps") or {})
        q = normalize_target(user_text or "")
        cands = [e for e in self.pool if e["id"] != item["id"] and e["apps"] <= installed]
        cands.sort(key=lambda e: (-fuzz.token_set_ratio(q, e["norm"]), e["id"]))
        out, seen = [], set()
        for e in cands:
            if e["id"] not in seen:
                seen.add(e["id"])
                out.append(e)
            if len(out) == self.k:
                break
        return out

    def text(self, item: dict, user_text: str) -> str:
        ex = self.select(item, user_text)
        return DEMO_HEAD + "\n\n" + "\n\n".join(e["demo"] for e in ex) if ex else ""


class FewShot:
    at_end = False

    def __init__(self, rows: list[dict], k: int = 3, exclude_ids=frozenset(), unseen: bool = False):
        self.k, self.unseen = k, unseen
        self.pool = [{"id": r["id"], "text": r["audio_text"], "norm": normalize_target(r["audio_text"]),
                      "calls": r["label"]["tool_calls"], "apps": _apps(r["label"]["tool_calls"])}
                     for r in rows if r["id"] not in exclude_ids]

    @classmethod
    def from_config(cls, cfg: dict, split: str):
        if not cfg.get("fewshot_k"):
            return None
        if cfg.get("fewshot_demos"):
            return TraceFewShot.from_file(cfg["fewshot_demos"], k=int(cfg["fewshot_k"]))
        unseen = bool(cfg.get("fewshot_unseen"))
        if unseen and split != "train":
            raise ValueError("fewshot_unseen reads the target's gold calls: train/dev only")
        from lifemate.data import load_split
        exclude = set(DEV_IDS.read_text().split()) if cfg.get("fewshot_pool", "nodev") == "nodev" else set()
        return cls(load_split("train"), k=int(cfg["fewshot_k"]), exclude_ids=exclude, unseen=unseen)

    def select(self, item: dict, user_text: str) -> list[dict]:
        installed = set(item["context"].get("installed_apps") or {})
        banned = _apps(item["label"]["tool_calls"]) if self.unseen else set()
        q = normalize_target(user_text or "")
        cands = [e for e in self.pool if e["id"] != item["id"] and e["apps"] <= installed and not e["apps"] & banned]
        cands.sort(key=lambda e: (-fuzz.token_set_ratio(q, e["norm"]), e["id"]))
        out, seen = [], set()
        for e in cands:
            sig = tuple(c["name"] for c in e["calls"])
            if sig in seen:
                continue
            seen.add(sig)
            out.append(e)
            if len(out) == self.k:
                break
        return out

    def text(self, item: dict, user_text: str) -> str:
        ex = self.select(item, user_text)
        if not ex:
            return ""
        lines = [HEADER]
        for i, e in enumerate(ex, 1):
            calls = "; ".join(f'{c["name"]}({json.dumps(mask_ids(c.get("arguments") or {}), ensure_ascii=False)})'
                              for c in e["calls"]) or "(không gọi tool)"
            lines.append(f'{i}. "{e["text"]}" → {calls}')
        return "\n".join(lines)
