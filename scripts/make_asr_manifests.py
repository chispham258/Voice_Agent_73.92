"""Write ASR fine-tune manifests: data_asr/lifemate_train (train minus dev) and data_asr/lifemate_dev (dev ids).

    python scripts/make_asr_manifests.py [--full]
--full also writes data_asr/lifemate_full (every train id, dev included): final ASR retrain (plan S1b), no clean dev left.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.asr_data import lifemate_utts, write_tsv  # noqa: E402
from lifemate.splits import load_ids  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main():
    dev = set(load_ids(REPO / "data_splits" / "dev_ids.txt"))
    sets = [("lifemate_train", lifemate_utts("train", None, exclude=dev)),
            ("lifemate_dev", lifemate_utts("train", dev, exclude=set()))]
    if "--full" in sys.argv:
        sets.append(("lifemate_full", lifemate_utts("train", None, exclude=set())))
    for name, utts in sets:
        write_tsv(utts, REPO / "data_asr" / name / "data.tsv")
        print(name, len(utts))


if __name__ == "__main__":
    main()
