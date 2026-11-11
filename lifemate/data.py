"""Data access: split files, tool catalogs, and a ToolEnv bound to the right split's zaic_tools package."""
import importlib
import json
import os
import sys
from pathlib import Path

# LIFEMATE_DATA_ROOT: a dir holding <split>/ (Docker: a symlink <root>/<split> -> /data)
ROOT = Path(os.environ.get("LIFEMATE_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data" / "train+public_test")


def load_json_stream(path: Path) -> list[dict]:
    """train.jsonl is not strict JSONL (first records are pretty-printed): decode concatenated objects."""
    s, dec, i, out = open(path, encoding="utf-8").read(), json.JSONDecoder(), 0, []
    while True:
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            return out
        o, i = dec.raw_decode(s, i)
        out.append(o)


def load_split(split: str) -> list[dict]:
    return load_json_stream(ROOT / split / f"{split}.jsonl")


def load_catalog(split: str) -> dict[str, dict]:
    cat = json.load(open(ROOT / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {t["name"]: t for a in cat["apps"] for t in a["tools"]}


def fuzzy_args(catalog: dict[str, dict]) -> set[tuple[str, str]]:
    return {(name, k) for name, t in catalog.items()
            for k, p in (t.get("parameters") or {}).get("properties", {}).items() if p.get("x-match") == "fuzzy"}


_TOOLENV = {}  # split -> that split's ToolEnv factory


def _purge_zaic():
    for m in [m for m in sys.modules if m == "zaic_tools" or m.startswith("zaic_tools.")]:
        del sys.modules[m]


def load_toolenv(split: str):
    """The ToolEnv class from <ROOT>/<split>/zaic_tools, without creating an env. Every split ships a package named
    zaic_tools with different apps and canon rules, so each split's package is imported in isolation and cached."""
    if split not in _TOOLENV:
        _purge_zaic()
        sys.path.insert(0, str(ROOT / split))
        try:
            _TOOLENV[split] = importlib.import_module("zaic_tools").ToolEnv
        finally:
            sys.path.remove(str(ROOT / split))
            _purge_zaic()
    return _TOOLENV[split]


def tool_env(split: str, sample_id: str):
    return load_toolenv(split)(split, sample_id, root=ROOT)
