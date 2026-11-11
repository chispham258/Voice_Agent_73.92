"""Fine-tune a gipformer / Zipformer RNN-T on key/wav/txt manifests (LifeMate train + optional replay sets).

    CUDA_VISIBLE_DEVICES=2 .venv-icefall/bin/python -m asr_train.gip_finetune --init g-group-ai-lab/gipformer1.5-68M-rnnt \
        --train data_asr/lifemate_train/data.tsv --replay data_asr/fleurs_vi_train/data.tsv data_asr/vivos_train/data.tsv \
        --replay-ratio 1.0 --out models/gipformer1.5-ft-replay

Loss is icefall's train.compute_loss (pruned RNN-T + simple loss, + CTC when the checkpoint has a CTC head), optimiser
ScaledAdam + Eden. Every epoch decodes dev greedily and logs WER; best.pt is the epoch with the lowest normalised WER.
Writes <out>/{epoch-K.pt, best.pt, log.jsonl}.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from asr_train.gip_model import fbank, greedy_decode, load_gipformer
from lifemate.asr import read_wave, user_turns
from lifemate.asr_data import Utt
from lifemate.asr_metrics import asr_metrics
from lifemate.data import load_split

SEED = 2026
SPEEDS = (0.9, 1.0, 1.1)


def read_tsv(path: Path) -> list[Utt]:
    rows = [line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8")][1:]
    return [Utt(k, Path(w), t) for k, w, t in rows if t]


def durations(utts: list[Utt]) -> dict[str, float]:
    return {u.key: sf.info(str(u.wav)).duration for u in utts}


def make_optimizer(model, lr: float, lr_batches: float = 5000, lr_epochs: float = 4, warmup: float = 200):
    from optim import Eden, ScaledAdam

    from icefall.utils import get_parameter_groups_with_lrs

    opt = ScaledAdam(get_parameter_groups_with_lrs(model, lr=lr, include_names=True), lr=lr, clipping_scale=2.0)
    return opt, Eden(opt, lr_batches, lr_epochs, warmup_batches=warmup)


def spec_augment(feats: torch.Tensor, lens: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """2 frequency masks (<=27 bins) and 10 time masks (each <=5% of the utterance), filled with the batch mean."""
    feats = feats.clone()
    fill = feats.mean()
    for b in range(feats.size(0)):
        n = int(lens[b])
        for _ in range(2):
            w = int(torch.randint(0, 28, (1,), generator=gen))
            f0 = int(torch.randint(0, feats.size(2) - w + 1, (1,), generator=gen))
            feats[b, :n, f0:f0 + w] = fill
        for _ in range(10):
            w = int(torch.randint(0, max(1, int(0.05 * n)) + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, max(1, n - w) + 1, (1,), generator=gen))
            feats[b, t0:t0 + w, :] = fill
    return feats


def compute_batch_loss(model, sp, params, waves, texts, device, step: int, spec_aug: bool, gen=None):
    """Summed loss for one batch (icefall reduction=sum). Targets are upper-cased for the upper-case BPE vocab."""
    from train import compute_loss

    from icefall.utils import AttributeDict  # noqa: F401  (params is one)

    feats, lens = fbank(waves, device)
    if spec_aug:
        feats = spec_augment(feats, lens, gen or torch.Generator().manual_seed(step))
    for m in model.modules():  # finetune.py: ScheduledFloats at their end values
        if hasattr(m, "batch_count"):
            m.batch_count = 100000 + step
    params.batch_idx_train, params.warm_step = step, 0
    params.spec_aug_time_warp_factor = 80  # read by compute_loss only for CR-CTC (off)
    model.train()
    batch = {"inputs": feats, "supervisions": {"num_frames": lens, "text": [t.upper() for t in texts]}}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        loss, _ = compute_loss(params, model, sp, batch, is_training=True)
    return loss


def batches(utts: list[Utt], dur: dict[str, float], max_sec: float, rng: random.Random) -> list[list[Utt]]:
    """Duration-sorted buckets of <= max_sec audio, in shuffled order."""
    out, cur, tot = [], [], 0.0
    for u in sorted(utts, key=lambda u: dur[u.key]):
        if cur and tot + dur[u.key] > max_sec:
            out.append(cur)
            cur, tot = [], 0.0
        cur.append(u)
        tot += dur[u.key]
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def load_audio(u: Utt, speed: float, pitch: float = 1.0) -> np.ndarray:
    x = read_wave(u.wav)
    if speed != 1.0:  # speed perturbation = resample and play back at 16 kHz
        x = resample_poly(x, 10, round(10 * speed)).astype(np.float32)
    if pitch != 1.0:  # pitch perturbation at the same duration
        from lifemate.audio_aug import pitch_shift
        x = pitch_shift(x, pitch)
    return x


def evaluate(model, sp, dev: list[Utt], raw: dict[str, str], device, bs: int = 32) -> dict:
    model.eval()
    hyps = {}
    order = sorted(dev, key=lambda u: sf.info(str(u.wav)).frames)
    for i in range(0, len(order), bs):
        chunk = order[i:i + bs]
        feats, lens = fbank([read_wave(u.wav) for u in chunk], device)
        for u, h in zip(chunk, greedy_decode(model, feats, lens, sp)):
            hyps[u.key] = h
    keys = [u.key for u in dev]
    norm = asr_metrics([u.text for u in dev], [hyps[k] for k in keys])
    vs_raw = asr_metrics([raw[k] for k in keys], [hyps[k] for k in keys])
    return {"wer": norm["wer"] * 100, "wer_raw": vs_raw["wer"] * 100, "cer_raw": vs_raw["cer"] * 100, "hyps": hyps}


def raw_refs(split: str = "train") -> dict[str, str]:
    """id__turn -> original audio_text, so dev WER is comparable with scripts/asr_eval.py."""
    return {f"{r['id']}__{t}": ref for r in load_split(split) for t, _, ref in user_turns(r, split)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--train", nargs="+", required=True, type=Path)
    ap.add_argument("--replay", nargs="*", default=[], type=Path)
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="replay hours per epoch / LifeMate hours")
    ap.add_argument("--dev", type=Path, default=Path("data_asr/lifemate_dev/data.tsv"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-sec", type=float, default=300.0)
    ap.add_argument("--pitch-prob", type=float, default=0.0, help="share of utterances pitch-shifted by 0.89-1.12x")
    a = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda"
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "log.jsonl", "a", encoding="utf-8")

    def emit(rec):
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log.flush()

    model, sp, params = load_gipformer(a.init, device)
    train = [u for p in a.train for u in read_tsv(p)]
    replay = [u for p in a.replay for u in read_tsv(p)]
    dev, raw = read_tsv(a.dev), raw_refs()
    dur = durations(train + replay)
    train_h = sum(dur[u.key] for u in train) / 3600
    opt, sched = make_optimizer(model, a.lr)

    base = evaluate(model, sp, dev, raw, device)
    emit({"epoch": 0, "wer": base["wer"], "wer_raw": base["wer_raw"], "train_h": train_h, "args": vars(a) | {
        "train": [str(p) for p in a.train], "replay": [str(p) for p in a.replay], "dev": str(a.dev), "out": str(a.out)}})
    best, bad, step = base["wer"], 0, 0
    torch.save({"model": model.state_dict()}, a.out / "best.pt")
    gen = torch.Generator().manual_seed(SEED)
    for epoch in range(1, a.epochs + 1):
        rng = random.Random(SEED + epoch)
        picked, h = [], 0.0
        for u in rng.sample(replay, len(replay)):
            if h >= a.replay_ratio * train_h:
                break
            picked.append(u)
            h += dur[u.key] / 3600
        utts = [(u, rng.choice(SPEEDS), round(rng.uniform(0.89, 1.12), 3) if rng.random() < a.pitch_prob else 1.0)
                for u in train + picked]
        sdur = {f"{u.key}@{s}@{p}": dur[u.key] / s for u, s, p in utts}
        keyed = [Utt(f"{u.key}@{s}@{p}", u.wav, u.text) for u, s, p in utts]
        t0, tot, frames = time.time(), 0.0, 0
        sched.step_epoch(epoch - 1)
        for b in batches(keyed, sdur, a.max_sec, rng):
            waves = [load_audio(u, *map(float, u.key.split("@")[1:])) for u in b]
            loss = compute_batch_loss(model, sp, params, waves, [u.text for u in b], device, step, True, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step_batch(step)
            step += 1
            tot += loss.item()
            frames += sum(len(w) for w in waves) // 640  # 10 ms frames / subsampling 4
        ev = evaluate(model, sp, dev, raw, device)
        torch.save({"model": model.state_dict()}, a.out / f"epoch-{epoch}.pt")
        improved = ev["wer"] < best
        if improved:
            best, bad = ev["wer"], 0
            torch.save({"model": model.state_dict()}, a.out / "best.pt")
            with open(a.out / "best_dev_hyps.json", "w", encoding="utf-8") as f:
                json.dump(ev["hyps"], f, ensure_ascii=False)
        else:
            bad += 1
        emit({"epoch": epoch, "step": step, "loss_per_frame": tot / max(frames, 1), "wer": ev["wer"],
              "wer_raw": ev["wer_raw"], "cer_raw": ev["cer_raw"], "replay_h": h, "best": best,
              "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0)})
        if bad >= a.patience:
            break
    print("best dev WER (normalised)", best, file=sys.stderr)


if __name__ == "__main__":
    main()
