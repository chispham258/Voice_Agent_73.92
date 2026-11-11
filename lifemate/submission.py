"""Structural checks on a submission.jsonl before it leaves the machine (schema of each call: zaic_tools --validate)."""
import json
from pathlib import Path

from lifemate.data import load_split


def check_submission(path: Path, split: str) -> list[str]:
    """Problems that would cost score or get the file rejected: one line per split id, list tool_calls, hex hash."""
    errs, seen = [], []
    for n, raw in enumerate(open(path, encoding="utf-8"), 1):
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            errs.append(f"line {n}: not JSON")
            continue
        i = row.get("id")
        seen.append(i)
        calls, h = row.get("tool_calls"), row.get("state_hash")
        if not isinstance(calls, list) or not all(isinstance(c, dict) and "name" in c and isinstance(c.get("arguments", {}), dict) for c in calls):
            errs.append(f"{i}: tool_calls must be a list of {{name, arguments}}")
        if not isinstance(h, str) or not h or any(ch not in "0123456789abcdef" for ch in h):
            errs.append(f"{i}: state_hash must be a non-empty hex string")
    ids = [r["id"] for r in load_split(split)]
    if missing := sorted(set(ids) - set(seen)):
        errs.append(f"missing {len(missing)} ids, e.g. {missing[:3]}")
    if extra := sorted(set(seen) - set(ids)):
        errs.append(f"unknown {len(extra)} ids, e.g. {extra[:3]}")
    if dup := sorted({i for i in seen if seen.count(i) > 1}):
        errs.append(f"duplicate {len(dup)} ids, e.g. {dup[:3]}")
    return errs
