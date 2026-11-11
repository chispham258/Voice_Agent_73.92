"""Rewrite read-tool arguments toward the gold style before they reach the env.

Gold reads rarely filter (smart_home.get_status room 9%, bill_payment.list_bills type 0%, ...), while the LLM adds
filters often; every extra filter makes the read call unmatchable. Rules:
- drop optional args that gold uses in <= max_rate of a tool's train reads (table built from train minus dev);
- drop an optional `limit` on any read tool (gold uses it 0% everywhere; generalises to unseen apps);
- drop an optional `location` equal to the user's home city (weather defaults to it).
`location` is never table-dropped (a different city is real intent; only the home-city rule removes it).
Required args and write tools are never touched. Reads do not change state, so the hash is unaffected.
"""
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def _norm(s) -> str:
    return " ".join(unicodedata.normalize("NFC", str(s)).lower().split())


def _required(tool: dict) -> set:
    return set((tool.get("parameters") or {}).get("required") or [])


def build_drop_table(rows: list[dict], catalog: dict, max_rate: float = 0.1, min_n: int = 5) -> dict[str, list[str]]:
    n, used = Counter(), defaultdict(Counter)
    for r in rows:
        for c in r["label"]["tool_calls"]:
            if catalog.get(c["name"], {}).get("kind") != "read":
                continue
            n[c["name"]] += 1
            for k in c.get("arguments") or {}:
                used[c["name"]][k] += 1
    table = {}
    for name, cnt in n.items():
        if cnt < min_n:
            continue
        props = (catalog[name].get("parameters") or {}).get("properties") or {}
        drop = [k for k in props if k not in _required(catalog[name]) and k != "location"
                and used[name][k] / cnt <= max_rate]
        if drop:
            table[name] = drop
    return dict(sorted(table.items()))


class ReadRewriter:
    def __init__(self, catalog: dict, drop_table: dict[str, list[str]]):
        self.catalog, self.drop = catalog, drop_table

    @classmethod
    def from_file(cls, catalog: dict, path: Path):
        return cls(catalog, json.loads(Path(path).read_text(encoding="utf-8")))

    def is_read(self, name: str) -> bool:
        return self.catalog.get(name, {}).get("kind") == "read"

    def rewrite(self, name: str, args: dict, item: dict) -> dict:
        if not self.is_read(name):
            return args
        req = _required(self.catalog[name])
        city = ((item.get("context") or {}).get("user_profile") or {}).get("city")
        out = {}
        for k, v in args.items():
            if k not in req and (k in self.drop.get(name, ()) or k == "limit"
                                 or (k == "location" and city and _norm(v) == _norm(city))):
                continue
            out[k] = v
        return out
