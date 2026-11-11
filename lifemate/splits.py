"""Fixed dev split of train, stratified by gold kind (act / ask / empty)."""
import random
from collections import defaultdict
from pathlib import Path

from lifemate.scorer import gold_kind


def make_dev_split(rows: list[dict], frac: float = 0.2, seed: int = 2026) -> list[str]:
    strata = defaultdict(list)
    for r in rows:
        strata[gold_kind(r["label"]["tool_calls"])].append(r["id"])
    rng = random.Random(seed)
    dev = []
    for kind in sorted(strata):
        ids = sorted(strata[kind])
        rng.shuffle(ids)
        dev += ids[:round(frac * len(ids))]
    return sorted(dev)


def load_ids(path: Path) -> list[str]:
    return Path(path).read_text().split()
