"""K16: apply the R1-1.5B-trained hidden-state PRM head to OTHER reasoners'
trajectories (Qwen3-32B, GPT-OSS-120B) using R1-1.5B's hidden states as the
evaluator. Tests "small open evaluator on big reasoner" generalization.

Usage:
    python scripts/eval_prm_on_other_reasoner.py \\
        --traj data/raw/gsm8k_qwen3_32b.parquet \\
        --hs-npy data/raw/hidden_states_qwen3_32b_via_r1_1.5b.npy \\
        --hs-index data/raw/hidden_states_qwen3_32b_via_r1_1.5b_index.parquet \\
        --reasoner-name "Qwen3-32B (evaluated by R1-1.5B-PRM)" \\
        --output experiments/cross_reasoner_hs_prm.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
STABILITY_WINDOW = 2
LIVE_RECONSTRUCTION_RATE = 0.46


def load_prm():
    import torch
    import torch.nn as nn
    obj = torch.load(CKPT, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"])
    net.eval()
    def score(hs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(net(torch.from_numpy(hs_np.astype(np.float32))).squeeze(-1)).numpy()
    return score


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--traj", required=True)
    p.add_argument("--hs-npy", required=True)
    p.add_argument("--hs-index", required=True)
    p.add_argument("--reasoner-name", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    print(f"Loading {args.traj}...")
    traj_df = pd.read_parquet(args.traj)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )
    print(f"  {len(traj_df)} traj, {100 * traj_df['correct'].mean():.1f}% pass@1")

    print(f"Loading hidden states from {args.hs_npy}...")
    hs_all = np.load(args.hs_npy)
    idx_df = pd.read_parquet(args.hs_index)
    print(f"  {len(idx_df)} step rows, hidden_dim={hs_all.shape[1]}")

    by_traj: dict = {}
    for r in idx_df.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj:
        by_traj[k].sort()

    score_fn = load_prm()

    print("Running per-traj decisions...")
    rows = []
    skipped = 0
    for _, t in traj_df.iterrows():
        pid = str(t["problem_id"])
        tid = int(t["trajectory_id"])
        steps = list(t["steps"])
        if not steps:
            continue
        key = (pid, tid)
        if key not in by_traj:
            skipped += 1
            continue
        n_steps = len(steps)
        hs_for_traj = np.zeros((n_steps, hs_all.shape[1]), dtype=np.float16)
        present_mask = np.zeros(n_steps, dtype=bool)
        for sid, ridx in by_traj[key]:
            if 0 <= sid < n_steps:
                hs_for_traj[sid] = hs_all[ridx]
                present_mask[sid] = True
        for i in range(n_steps):
            if not present_mask[i]:
                left = i - 1
                while left >= 0 and not present_mask[left]: left -= 1
                right = i + 1
                while right < n_steps and not present_mask[right]: right += 1
                if left >= 0:
                    hs_for_traj[i] = hs_for_traj[left]
                elif right < n_steps:
                    hs_for_traj[i] = hs_for_traj[right]

        probs = score_fn(hs_for_traj)
        cum = np.cumsum([len(s) for s in steps]).astype(int)
        total = int(cum[-1])

        for tau in THRESHOLDS:
            stop_idx = n_steps
            for i in range(n_steps):
                w = probs[i:i + STABILITY_WINDOW]
                if len(w) < STABILITY_WINDOW:
                    continue
                if (w >= tau).all():
                    stop_idx = i + STABILITY_WINDOW
                    break
            stop_idx = min(stop_idx, n_steps)
            tokens_before = int(cum[stop_idx - 1]) if stop_idx > 0 else 0
            stopped = stop_idx < n_steps
            rows.append({
                "problem_id": pid, "trajectory_id": tid, "tau": tau,
                "n_steps": n_steps, "total_chars": total,
                "tokens_charged": tokens_before if stopped else total,
                "stopped": stopped, "correct": bool(t["correct"]),
            })

    if skipped:
        print(f"  (skipped {skipped} traj — no hidden states extracted)")
    df = pd.DataFrame(rows)

    summary = []
    for tau, grp in df.groupby("tau"):
        n = len(grp)
        n_stop = int(grp["stopped"].sum())
        stopped = grp[grp["stopped"]]
        unstopped = grp[~grp["stopped"]]
        summary.append({
            "reasoner": args.reasoner_name,
            "tau": tau,
            "n_traj": n,
            "n_stopped": n_stop,
            "frac_stopped": n_stop / max(n, 1),
            "tokens_used_frac": float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "acc_full": float(grp["correct"].mean()),
            "acc_on_stopped": float(stopped["correct"].mean()) if len(stopped) else float("nan"),
            "acc_on_unstopped": float(unstopped["correct"].mean()) if len(unstopped) else float("nan"),
        })
    out = pd.DataFrame(summary)
    out.to_csv(args.output, index=False)

    print()
    print(f"=== {args.reasoner_name} (R1-1.5B PRM controller) ===")
    print(f"  τ      n_stop  tokens_used  acc_full  acc_stop  acc_unstop")
    for _, r in out.iterrows():
        print(f"  {r['tau']:.2f}  {int(r['n_stopped']):>5}  {100*r['tokens_used_frac']:5.1f}%      "
              f"{100*r['acc_full']:5.1f}%   {100*r['acc_on_stopped']:5.1f}%   {100*r['acc_on_unstopped']:5.1f}%")
    print(f"\n✅ Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
