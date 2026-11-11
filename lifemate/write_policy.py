"""Keep the LLM off optional "metadata" args of write tools that gold almost never fills.

The LLM adds plausible but unrequested values (banking.transfer note="Hoá đơn nước tháng này", alarm.create label,
reminders.create repeat="once"); each is a non-fuzzy arg, so the state hash breaks and the sample scores 0.
These values are usually copied from the user's words, so a "did the user say it?" check would keep them: the
fix is the gold convention itself. A meta arg is an optional, non-one-of arg of a write tool whose name is in
META_ARGS (gold use 0-4% per tool on train) -- by name, so it carries over to unseen apps (grocery/ecommerce
checkout). Known tools where gold uses it > max_rate are exempt (video_meeting.create attendees 3/10).
Used two ways: hidden from the tool schema shown to the LLM, and dropped from calls before they reach the env.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

META_ARGS = frozenset({"note", "label", "repeat", "payment", "priority", "cc", "seat_class", "attendees", "address"})


def _params(spec: dict) -> dict:
    return spec.get("parameters") or {}


def build_exempt(rows: list[dict], catalog: dict, max_rate: float = 0.2, min_n: int = 5) -> dict[str, list[str]]:
    n, used = Counter(), defaultdict(Counter)
    for r in rows:
        for c in r["label"]["tool_calls"]:
            if catalog.get(c["name"], {}).get("kind") == "write":
                n[c["name"]] += 1
                for k in c.get("arguments") or {}:
                    used[c["name"]][k] += 1
    out = {}
    for name, cnt in n.items():
        keys = [k for k in _params(catalog[name]).get("properties") or {}
                if k in META_ARGS and cnt >= min_n and used[name][k] / cnt > max_rate]
        if keys:
            out[name] = keys
    return dict(sorted(out.items()))


class WritePolicy:
    def __init__(self, catalog: dict, exempt: dict[str, list[str]]):
        self.catalog, self.exempt = catalog, exempt

    @classmethod
    def from_file(cls, catalog: dict, path: Path):
        return cls(catalog, json.loads(Path(path).read_text(encoding="utf-8")))

    def meta(self, name: str) -> set[str]:
        spec = self.catalog.get(name) or {}
        if spec.get("kind") != "write":
            return set()
        p = _params(spec)
        keep = set(p.get("required") or []) | {k for g in p.get("x-one-of") or [] for k in g} | set(self.exempt.get(name, ()))
        return {k for k in p.get("properties") or {} if k in META_ARGS and k not in keep}

    def rewrite(self, name: str, args: dict) -> dict:
        drop = self.meta(name)
        return {k: v for k, v in args.items() if k not in drop} if drop else args
