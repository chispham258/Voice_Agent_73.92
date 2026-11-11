"""SFT v3 (plan T2): schema-rename augmentation on rendered SFT records.

A selected record gets consistent synonym names for its app/tool/argument tokens (snake_case parts), applied to the tool
schemas, assistant calls (incl. sys.ask_missing_info tool_name/params values), the system prompt, tool descriptions and
assistant reasoning/content. Tool results and user turns are untouched; enum values, IDs and argument values never change.
Goal: make the model pick tools by reading the catalog, not by memorising train app names (unseen apps at test time).
"""
import copy
import json
import re
import zlib
from collections import Counter
from pathlib import Path

_PARTS = re.compile(r"([._])")


def load_synonyms(path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text())


def selected(sample_id: str, variant: str, frac: float = 1 / 3) -> bool:
    return zlib.crc32(f"{sample_id}|{variant}".encode()) % 1000 < frac * 1000


def _stem(tok: str) -> str:
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") else tok


def _resolve(groups: list[list[str]], cand: dict[str, str]) -> dict[str, str]:
    """Revert (to identity) every name whose new name clashes with another name of a group, until stable."""
    m = dict(cand)
    changed = True
    while changed:
        changed = False
        for g in groups:
            seen = Counter(m.get(n, n) for n in g)
            for n in g:
                if m.get(n, n) != n and seen[m[n]] > 1:
                    m[n] = n
                    changed = True
    return {k: v for k, v in m.items() if k != v}


def _sub_text(text: str, pattern, mapping: dict[str, str]) -> str:
    return pattern.sub(lambda mt: mapping[mt.group(0)], text) if pattern and text else text


def rename_record(rec: dict, syn: dict[str, list[str]], rng) -> tuple[dict, dict[str, str], dict[str, str]]:
    """Returns (renamed copy with "renamed": True, tool map old->new, arg map old->new). Input is not mutated."""
    new = copy.deepcopy(rec)
    fns = [t["function"] for t in new["tools"]]
    own = [f for f in fns if not f["name"].startswith("sys.")]
    choice: dict[str, str] = {}
    # A synonym may not reuse (up to a plural "s") another token's choice or any original token of the record, so two
    # apps/tools never collapse to look-alike names (bill_payment -> charge_charge, reminders/alarm -> alerts/alert).
    orig = {_stem(p) for f in own for n in [f["name"], *f["parameters"].get("properties", {})] for p in _PARTS.split(n)}
    used: dict[str, str] = {}

    def ren(name: str) -> str:
        out = []
        for p in _PARTS.split(name):
            if p in syn and p not in choice:
                sp = _stem(p)
                ok = [c for c in syn[p] if used.get(_stem(c), sp) == sp and (_stem(c) == sp or _stem(c) not in orig)]
                choice[p] = rng.choice(ok) if ok else p
                used.setdefault(_stem(choice[p]), sp)
            out.append(choice.get(p, p))
        return "".join(out)

    tmap = _resolve([[f["name"] for f in fns]], {f["name"]: ren(f["name"]) for f in own})
    arg_groups = [list(f["parameters"].get("properties", {})) for f in own]
    amap = _resolve(arg_groups, {a: ren(a) for g in arg_groups for a in g})

    keys = {**tmap, **{a: b for a, b in amap.items() if "_" in a}}
    pat = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(keys, key=len, reverse=True))) + r")(?!\w)") if keys else None
    for f in own:
        params = f["parameters"]
        props = params.get("properties", {})
        for p in props.values():
            if isinstance(p, dict) and "description" in p:
                p["description"] = _sub_text(p["description"], pat, keys)
        params["properties"] = {amap.get(k, k): v for k, v in props.items()}
        if "required" in params:
            params["required"] = [amap.get(r, r) for r in params["required"]]
        f["description"] = _sub_text(f.get("description", ""), pat, keys)
        f["name"] = tmap.get(f["name"], f["name"])
    for m in new["messages"]:
        if m["role"] == "system":
            m["content"] = _sub_text(m["content"], pat, keys)
        if m["role"] != "assistant":
            continue
        for k in ("reasoning", "content"):
            if isinstance(m.get(k), str):
                m[k] = _sub_text(m[k], pat, keys)
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            fn["name"] = tmap.get(fn["name"], fn["name"])
            try:
                args = json.loads(fn["arguments"])
            except (json.JSONDecodeError, TypeError):
                continue
            if fn["name"] == "sys.ask_missing_info" and isinstance(args, dict):
                if "tool_name" in args:
                    args["tool_name"] = tmap.get(args["tool_name"], args["tool_name"])
                if isinstance(args.get("params"), list):
                    args["params"] = [amap.get(p, p) for p in args["params"]]
            elif isinstance(args, dict):
                args = {amap.get(a, a): v for a, v in args.items()}
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
    new["renamed"] = True
    return new, tmap, amap
