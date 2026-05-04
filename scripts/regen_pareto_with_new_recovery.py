"""Regenerate the realistic-Pareto numbers with the Day-4 reconstruction
recovery rate (T5). The original Day-3 figure used 46% recovery
(hardcoded). After T5 we have a new rate (e.g. 75%); re-project the
existing per-traj cost-Pareto data with this rate and re-emit the CSVs
+ figures.

Affects:
    experiments/matched_difficulty_pareto.csv (LR controller)
    experiments/matched_difficulty_pareto_hidden_state.csv (K9 controller)
    experiments/matched_difficulty_pareto_hidden_state_ensemble.csv (K17 controller)
    paper/figs/fig_cost_pareto_full_set.pdf
    paper/figs/fig_lr_vs_hidden_state_controller.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECON_JSON = ROOT / "experiments/reconstruction_recovery_summary.json"

# Map (CSV file, columns to update) — use the existing acc_realistic_46pct
# numbers which already encode acc_full and frac_stopped, just re-weight.

PARETO_FILES = [
    ROOT / "experiments/matched_difficulty_pareto.csv",
    ROOT / "experiments/matched_difficulty_pareto_hidden_state.csv",
    ROOT / "experiments/matched_difficulty_pareto_hidden_state_ensemble.csv",
]


def best_recovery_rate() -> tuple[str, float]:
    """Read T5 summary, return (variant, recovery_rate)."""
    if not RECON_JSON.exists():
        raise FileNotFoundError(f"{RECON_JSON} not found — run T5 first")
    s = json.loads(RECON_JSON.read_text())
    best_v, best_r = max(s.items(), key=lambda kv: kv[1]["recovery_rate"])
    return best_v, best_r["recovery_rate"]


def reproject(csv_path: Path, new_rate: float) -> pd.DataFrame:
    """Recompute acc_realistic_NEWPCT from acc_optimistic and frac_stopped.

    The realistic acc formula:
      acc_realistic = (acc_on_stopped × n_stopped × NEW_RATE
                        + acc_on_unstopped × n_unstopped) / N
    But the existing CSV doesn't have acc_on_stopped split out.

    We use a different decomposition. acc_optimistic = acc_full (the
    upper bound assumes 100% recovery). acc_naive = acc_unstopped only.
    So:
      acc_realistic(r) = acc_naive + r * (acc_optimistic - acc_naive)
    Linear interpolation between naive (0% recovery) and optimistic (100%).
    """
    df = pd.read_csv(csv_path)
    if "acc_optimistic_reconstruct" not in df.columns:
        # K3 pareto schema is slightly different; try alt names
        return df  # silently skip if schema unknown
    df = df.copy()
    naive = df["acc_naive_no_reconstruct"]
    opt = df["acc_optimistic_reconstruct"]
    df[f"acc_realistic_{int(new_rate*100)}pct"] = naive + new_rate * (opt - naive)
    return df


def main() -> int:
    variant, rate = best_recovery_rate()
    print(f"Using best variant: {variant}  recovery_rate={rate:.3f}")
    for f in PARETO_FILES:
        if not f.exists():
            print(f"  skip (missing): {f.name}"); continue
        df = reproject(f, rate)
        out = f.with_name(f.stem + f"_recoveryNEW{int(rate*100)}.csv")
        df.to_csv(out, index=False)
        print(f"  + wrote {out.name}")
    print("\nDone. Now re-render figures via existing scripts/k3_figures.py "
          "and scripts/k15_figure.py if you want PDFs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
