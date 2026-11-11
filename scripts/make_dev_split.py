"""Write the fixed dev split: python scripts/make_dev_split.py [--out data_splits/dev_ids.txt]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.data import load_split  # noqa: E402
from lifemate.splits import make_dev_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("data_splits/dev_ids.txt"))
a = ap.parse_args()
ids = make_dev_split(load_split("train"))
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text("\n".join(ids) + "\n")
print(f"{len(ids)} ids -> {a.out}")
