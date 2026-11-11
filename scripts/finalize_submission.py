"""Check a public_test run, freeze it under runs/submissions/, and log it in knowledge/submissions.md.

    python scripts/finalize_submission.py --run runs/public-chunkformer-b512 --tag chunkformer-b512 \
        --asr chunkformer-vie --config configs/llm/neohorse-think-b512.json --dev-score 40.12 [--notes "..."]

Fails (exit 1, nothing frozen) on a structural problem (lifemate.submission) or any zaic_tools schema error.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lifemate.data import ROOT  # noqa: E402
from lifemate.submission import check_submission  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "knowledge" / "submissions.md"
HEADER = ("# Submissions (public leaderboard)\n\nOne row per frozen file; fill `LB` after the portal shows the score.\n"
          "Frozen copies: `runs/submissions/<name>/` (submission.jsonl + manifest.json).\n\n"
          "| name | date | git | ASR | LLM config | workers | dev score | sha256[:12] | LB | notes |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n")


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path, help="run_oracle.py --split public_test output dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dev-score", required=True, help="score.py on dev for the same ASR+LLM, or 'n/a'")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    sub = a.run / "submission.jsonl"
    errs = check_submission(sub, a.split)
    v = subprocess.run([sys.executable, "-m", "zaic_tools", "--split", a.split, "--root", ".", "--validate", str(sub.resolve())],
                       cwd=ROOT, env={"PYTHONPATH": a.split, "PATH": ""}, capture_output=True, text=True)
    summary = (v.stdout.strip().splitlines() or ["(no output) " + v.stderr[-300:]])[-1]
    if v.returncode or not summary.endswith(" 0 schema errors"):
        errs.append(f"zaic_tools --validate: {summary}")
    if errs:
        print("NOT FROZEN:\n  " + "\n  ".join(errs))
        sys.exit(1)

    finish = Counter(json.loads(x).get("finish_reason") for x in open(a.run / "trace.jsonl", encoding="utf-8"))
    sha = hashlib.sha256(sub.read_bytes()).hexdigest()
    date = datetime.now().strftime("%Y-%m-%d")
    out_root = REPO / "runs" / "submissions"
    n = 1 + sum(1 for p in out_root.glob(f"{date}-*")) if out_root.exists() else 1
    name = f"{date}-{n:02d}-{a.tag}"
    out = out_root / name
    out.mkdir(parents=True)
    shutil.copy(sub, out / "submission.jsonl")
    head, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    manifest = {"name": name, "date": date, "git": head, "git_dirty": dirty, "asr": a.asr, "llm_config": str(a.config),
                "llm_config_body": json.load(open(a.config)), "workers": a.workers, "dev_score": a.dev_score,
                "sha256": sha, "lines": sum(1 for _ in open(sub)), "finish": dict(finish), "validate": summary,
                "source_run": str(a.run), "notes": a.notes}
    json.dump(manifest, open(out / "manifest.json", "w"), indent=1, ensure_ascii=False)
    if not LOG.exists():
        LOG.write_text(HEADER)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"| {name} | {date} | {head}{'+dirty' if dirty else ''} | {a.asr} | {a.config.stem} | {a.workers} | "
                f"{a.dev_score} | {sha[:12]} | TBD | {a.notes} |\n")
    print(f"FROZEN {out / 'submission.jsonl'}  sha256 {sha[:12]}  finish={dict(finish)}  {summary}")


if __name__ == "__main__":
    main()
