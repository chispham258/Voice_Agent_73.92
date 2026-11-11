"""SFT v3 (plan T2): rewrite ~1/3 of the SFT records with synonym app/tool/arg names (lifemate/rename_aug.py).

    .venv-sft/bin/python scripts/augment_rename.py --src data/sft-full/train.jsonl --out data/sft-v3/train.jsonl \
        --syn configs/aug/name_synonyms.json --frac 0.333 --check

Same records, same order; a selected record (crc32 of id|variant) is replaced by its renamed copy, seeded by the same key.
--check: a renamed record may not have more check_record problems (call to a tool not in its record, argument not in
the tool's properties) than its source record (exit 1 otherwise); source records already have some (write policy hides args).
Writes stats.json next to --out (examples, renamed, renamed_by_variant, tokens_max, tokens_over_budget).
"""
import argparse
import json
import random
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.rename_aug import load_synonyms, rename_record, selected  # noqa: E402


def check_record(rec: dict) -> list[str]:
    tools = {t["function"]["name"]: set(t["function"]["parameters"].get("properties", {})) for t in rec["tools"]}
    probs = []
    for m in rec["messages"]:
        for tc in m.get("tool_calls") or []:
            name, raw = tc["function"]["name"], tc["function"]["arguments"]
            if name not in tools:
                probs.append(f"{rec['id']}: unknown tool {name}")
                continue
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                probs.append(f"{rec['id']}: bad JSON arguments for {name}")
                continue
            extra = [] if name.startswith("sys.") else sorted(set(args) - tools[name])
            if extra:
                probs.append(f"{rec['id']}: {name} unknown args {extra}")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--syn", required=True, type=Path)
    ap.add_argument("--frac", type=float, default=1 / 3)
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--tokenizer", default="TokenRhythm/NeoHorse-1-4B")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    syn = load_synonyms(a.syn)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    st, by_var, probs, tmax = Counter(), Counter(), [], 0
    with open(a.src) as fi, open(a.out, "w") as fo:
        for line in fi:
            rec = json.loads(line)
            st["examples"] += 1
            if selected(rec["id"], rec["variant"], a.frac):
                before = len(check_record(rec)) if a.check else 0
                rec, _, _ = rename_record(rec, syn, random.Random(zlib.crc32(f"{rec['id']}|{rec['variant']}".encode())))
                st["renamed"] += 1
                by_var[rec["variant"]] += 1
                n = len(tok(json.dumps(rec["messages"], ensure_ascii=False))["input_ids"])
                tmax = max(tmax, n)
                st["tokens_over_budget"] += n > a.budget
                if a.check:  # only problems the rename added (the source has calls with args hidden by write policy)
                    after = check_record(rec)
                    if len(after) > before:
                        probs += after
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats = {**st, "renamed_by_variant": dict(by_var), "tokens_max": tmax, "problems": len(probs)}
    (a.out.parent / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    print(json.dumps(stats))
    for p in probs[:20]:
        print(p)
    sys.exit(1 if a.check and probs else 0)


if __name__ == "__main__":
    main()
