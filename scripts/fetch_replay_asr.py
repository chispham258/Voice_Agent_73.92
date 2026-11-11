"""Fetch replay ASR sets (FLEURS vi_vn train/test, VIVOS train), codec-simulate them, write key/wav/txt manifests.

    python scripts/fetch_replay_asr.py [--workers 16]

Outputs data_asr/{fleurs_vi_train,fleurs_vi_test,vivos_train}/{data.tsv,wav/}. Dataset revisions are pinned below
(both last modified before 26/10/2026). Raw archives go to data_asr/raw/ and are extracted with tarfile's "data" filter.
"""
import argparse
import csv
import sys
import tarfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.asr import read_wave  # noqa: E402
from lifemate.asr_data import Utt, normalize_target, write_tsv  # noqa: E402
from lifemate.audio_aug import codec_sim  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data_asr"
RAW = OUT / "raw"
FLEURS = ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
VIVOS = ("AILAB-VNUHCM/vivos", "3cbfb2502e5e84776b4b778b020a09759f723f52")
MAX_GB = 40


def fetch(repo: tuple[str, str], name: str) -> Path:
    return Path(hf_hub_download(repo[0], name, repo_type="dataset", revision=repo[1], cache_dir=RAW / "hf"))


def extract(archive: Path, dest: Path) -> Path:
    if not (dest / ".done").exists():
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
        (dest / ".done").touch()
    return dest


def fleurs(split: str) -> list[tuple[str, Path, str]]:
    tsv = fetch(FLEURS, f"data/vi_vn/{split}.tsv")
    root = extract(fetch(FLEURS, f"data/vi_vn/audio/{split}.tar.gz"), RAW / f"fleurs_{split}")
    wavs = {p.name: p for p in root.rglob("*.wav")}
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r[1] in wavs:  # id, file_name, raw_transcription, ...
                rows.append((f"fleurs_{Path(r[1]).stem}", wavs[r[1]], r[2]))
    return rows


def vivos() -> list[tuple[str, Path, str]]:
    root = extract(fetch(VIVOS, "data/vivos.tar.gz"), RAW / "vivos")
    train = next(root.rglob("train/prompts.txt")).parent
    rows = []
    for line in open(train / "prompts.txt", encoding="utf-8"):
        key, text = line.strip().split(" ", 1)
        rows.append((f"vivos_{key}", train / "waves" / key.split("_")[0] / f"{key}.wav", text))
    return rows


def _one(job):
    key, src, dst = job
    if not dst.exists():
        x = read_wave(src)
        sf.write(dst, codec_sim(x, np.random.default_rng(zlib.crc32(key.encode()))), 16000, subtype="PCM_16")
    return sf.info(str(dst)).duration


def build(name: str, rows: list[tuple[str, Path, str]], workers: int) -> None:
    wav_dir = OUT / name / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(k, src, wav_dir / f"{k}.wav") for k, src, _ in rows]
    with Pool(workers) as p:
        secs = p.map(_one, jobs, chunksize=16)
    write_tsv([Utt(k, (wav_dir / f"{k}.wav").resolve(), normalize_target(t)) for k, _, t in rows], OUT / name / "data.tsv")
    gb = sum(f.stat().st_size for f in wav_dir.iterdir()) / 1e9
    print(f"{name}: {len(rows)} utts, {sum(secs) / 3600:.2f} h, {gb:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    print("revisions:", FLEURS, VIVOS)
    build("fleurs_vi_train", fleurs("train"), a.workers)
    build("fleurs_vi_test", fleurs("test"), a.workers)
    build("vivos_train", vivos(), a.workers)
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9
    print(f"data_asr total {total:.1f} GB")
    if total > MAX_GB:
        sys.exit(f"over the {MAX_GB} GB budget")


if __name__ == "__main__":
    main()
