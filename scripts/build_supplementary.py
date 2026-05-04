#!/usr/bin/env python3
"""Build the anonymized NeurIPS supplementary zip from the current repo state.

Usage:
    python scripts/build_supplementary.py

Outputs:
    _submission_staging/judgerm-supplementary/      (staging tree)
    _submission_staging/judgerm-supplementary.zip   (bundle for OpenReview upload)

Anonymization is enforced by a post-build grep — the script exits non-zero if
any identifying token slips into a text file in the staged tree.
"""
from __future__ import annotations

import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "_submission_staging"
PKG = STAGING / "judgerm-supplementary"

EXPERIMENTS_KEEP = [
    "ablation_arch_depth.csv",
    "ablation_data_scale.csv",
    "ablation_loss_function.csv",
    "ablation_supervision.csv",
    "bootstrap_cross_reasoner_humaneval.csv",
    "bootstrap_cross_reasoner_humaneval.json",
    "calibration_ece.csv",
    "controller_bootstrap_ci.csv",
    "cross_reasoner_correlation.csv",
    "cross_reasoner_hs_prm_gptoss.csv",
    "cross_reasoner_hs_prm_v3.csv",
    "cross_reasoner_math500_bootstrap.csv",
    "cross_reasoner_math500_hard.csv",
    "ensemble_size_ablation.csv",
    "ensemble_size_ablation_summary.csv",
    "hidden_state_prm_5seed.csv",
    "hidden_state_prm_ensemble_5seed.csv",
    "humaneval_hs_prm_codeexec.csv",
    "layer_ablation.csv",
    "layer_ablation_multiseed.csv",
    "layer_ablation_multiseed_summary.json",
    "matched_difficulty_pareto.csv",
    "matched_difficulty_pareto_hidden_state.csv",
    "math_shepherd_baseline_summary.json",
    "multi_seed_neural_prm_summary.json",
    "processbench_summary.json",
    "threshold_sweep_ensemble_v2.csv",
]

# Tokens that must NOT appear in any included text file. Matched case-insensitively.
FORBIDDEN = [
    "fahad",
    "faisal",
    "mehfooz",
    "menudata",
    "fahiii",
    "faimeh",
    "@meta.com",
    "thankfulground-739a0387",
]

# Hardcoded absolute path to rewrite in shell scripts.
HARDCODED_REPO_PATH = "/Users/fahadmehfooz/Desktop/JudgeRM"
PORTABLE_CD = '"$(cd "$(dirname "$0")/.." && pwd)"'

TEXT_EXTS = {".md", ".py", ".txt", ".cff", ".toml", ".sh", ".tex",
             ".yaml", ".yml", ".cfg", ".ini", ".json", ".csv"}


SUPPLEMENTARY_README = """# JudgeRM — NeurIPS 2026 Supplementary Material

This bundle accompanies the JudgeRM submission and contains the code,
experiment artifacts, trained PRM checkpoints, and raw data needed to
reproduce every paper-table-locked number.

## Contents

```
judgerm-supplementary/
├── README.md                 ← anonymized project README
├── SUPPLEMENTARY_README.md   ← this file
├── requirements.txt          ← pip dependencies
├── pyproject.toml            ← package metadata (anonymous)
├── RESULTS.md                ← annotated source-of-truth for every paper number
├── judgerm/                  ← main package (PRM head, judges, controller, ...)
├── scripts/                  ← runnable entry points
├── tests/                    ← pytest suite (106 tests)
├── experiments/              ← per-run CSVs and JSONs used by the paper
├── checkpoints/
│   ├── hidden_state_prm/          ← K9 (MC-supervised), 5 seeds
│   └── hidden_state_prm_ensemble/ ← K17 (ensemble-supervised), 5 seeds
└── data/raw/                 ← trajectories, judge ratings, hidden-state index parquets
```

The full hidden-state `.npy` matrices (≈320 MB total) are excluded to
respect the 100 MB supplementary cap. The `*_index.parquet` files index
into them; they can be regenerated locally from the trajectories via
`scripts/extract_hs_mistral_for_reciprocal.py` and friends, or shared
separately on request.

## Reproducing the headline numbers

```bash
# 1. Set up
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Print every paper-locked number from disk
python scripts/print_paper_numbers.py

# 3. Run the test suite
PYTHONPATH=. pytest tests/ -q
```

`print_paper_numbers.py` reads from `experiments/` and `data/raw/` and
prints the headline AUC table, calibration ECE, controller cost-Pareto,
cross-reasoner generalisation, HumanEval cross-domain numbers, and
every Day-4 ablation summary. Every number printed corresponds to a
table or claim in the paper.

## Re-training (optional, ~30 min on Apple-MPS or 1× T4)

The 5-seed K9 and K17 PRM heads can be retrained from the bundled
hidden-state index parquets and trajectory parquets:

```bash
bash scripts/train_hidden_state_prm.sh           # K9 (MC supervision)
bash scripts/train_hidden_state_prm_ensemble.sh  # K17 (ensemble supervision)
```

This requires the full hidden-state `.npy` files (not bundled — see
above).

## Notes for reviewers

- All randomness is seed-controlled (seeds 42–46 for the 5-seed runs).
- Train/val splits are deterministic and trajectory-disjoint (no
  step-level leakage).
- Bootstrap CIs are 500-resample, 95% percentile.
- No paid APIs were used — every reasoner / judge ran on either Azure
  free-tier T4 or Groq free-tier.
- Author identity, affiliation, and the project's canonical repo URL
  have been removed from this bundle to preserve double-blind anonymity.
"""


def stage_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def stage_scripts(src_dir: Path, dst_dir: Path) -> None:
    """Copy flat script files, rewriting hardcoded user paths to portable form."""
    dst_dir.mkdir()
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name == "build_supplementary.py":
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            shutil.copy2(p, dst_dir / p.name)
            continue
        text = text.replace(HARDCODED_REPO_PATH, PORTABLE_CD)
        (dst_dir / p.name).write_text(text)
        (dst_dir / p.name).chmod(p.stat().st_mode)


def anonymization_scan(root: Path) -> list[tuple[Path, str]]:
    problems: list[tuple[Path, str]] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        try:
            txt = p.read_text(errors="ignore").lower()
        except Exception:
            continue
        for kw in FORBIDDEN:
            if kw.lower() in txt:
                problems.append((p.relative_to(root), kw))
    return problems


def main() -> int:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    PKG.mkdir(parents=True)

    print("→ judgerm/ + tests/")
    stage_tree(ROOT / "judgerm", PKG / "judgerm")
    stage_tree(ROOT / "tests", PKG / "tests")

    print("→ scripts/ (rewriting hardcoded paths)")
    stage_scripts(ROOT / "scripts", PKG / "scripts")

    print(f"→ experiments/ ({len(EXPERIMENTS_KEEP)} files)")
    pkg_exp = PKG / "experiments"
    pkg_exp.mkdir()
    missing = []
    for fn in EXPERIMENTS_KEEP:
        src = ROOT / "experiments" / fn
        if src.exists():
            shutil.copy2(src, pkg_exp / fn)
        else:
            missing.append(fn)
    if missing:
        print(f"  WARN: missing {len(missing)} experiment files: {missing}")

    print("→ checkpoints/hidden_state_prm{,_ensemble}/seed_*.pt")
    for sub in ("hidden_state_prm", "hidden_state_prm_ensemble"):
        src = ROOT / "checkpoints" / sub
        dst = PKG / "checkpoints" / sub
        dst.mkdir(parents=True)
        n = 0
        for p in sorted(src.glob("seed_*.pt")):
            shutil.copy2(p, dst / p.name)
            n += 1
        print(f"  {sub}: {n} checkpoints")

    print("→ data/raw/ (parquet only, no .npy, no subdirs)")
    pkg_data = PKG / "data" / "raw"
    pkg_data.mkdir(parents=True)
    n_pq = 0
    for p in sorted((ROOT / "data" / "raw").glob("*.parquet")):
        shutil.copy2(p, pkg_data / p.name)
        n_pq += 1
    print(f"  {n_pq} parquet files")

    print("→ top-level (requirements, pyproject, RESULTS.md, README.md)")
    for fn in ("requirements.txt", "pyproject.toml", "RESULTS.md", "README.md"):
        shutil.copy2(ROOT / fn, PKG / fn)

    (PKG / "SUPPLEMENTARY_README.md").write_text(SUPPLEMENTARY_README)

    print("\n→ anonymization scan")
    problems = anonymization_scan(PKG)
    if problems:
        print(f"\n❌ ANONYMIZATION FAILED ({len(problems)} hits):")
        for path, kw in problems:
            print(f"   {path}: '{kw}'")
        return 1
    print("  ✓ clean")

    zip_path = STAGING / "judgerm-supplementary.zip"
    print(f"\n→ writing {zip_path.name}")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PKG.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(STAGING))
    size_mb = zip_path.stat().st_size / 1e6
    n_files = sum(1 for _ in PKG.rglob("*") if _.is_file())
    print(f"  ✓ {zip_path.name}: {size_mb:.1f} MB, {n_files} files")
    if size_mb > 100:
        print("  ⚠️  EXCEEDS NeurIPS 100 MB supplementary limit")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
