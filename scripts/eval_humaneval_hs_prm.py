"""HumanEval controller eval with hidden-state PRM, joined to real
code-exec results for true pass@1 lift.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/humaneval_r1.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_humaneval_via_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_humaneval_via_r1_1.5b_index.parquet"
CKPT = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"
CODEEXEC = ROOT / "experiments/humaneval_codeexec.csv"
OUT = ROOT / "experiments/humaneval_hs_prm_codeexec.csv"

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
STABILITY_WINDOW = 2


def main() -> int:
    import torch
    import torch.nn as nn

    print("Loading HumanEval traj + code-exec results...")
    traj = pd.read_parquet(TRAJ)
    code = pd.read_csv(CODEEXEC)
    code["correct"] = code["passed"].astype(bool).astype(int)

    traj = traj.merge(
        code[["problem_id", "trajectory_id", "correct"]],
        on=["problem_id", "trajectory_id"], how="left"
    )
    traj["correct"] = traj["correct"].fillna(0).astype(int)
    print(f"  {len(traj)} traj, {100 * traj['correct'].mean():.1f}% pass@1 baseline")

    print("Loading PRM head + hidden states...")
    obj = torch.load(CKPT, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"]); net.eval()

    hs_all = np.load(HS_NPY)
    idx_df = pd.read_parquet(HS_IDX)
    by_traj: dict = {}
    for r in idx_df.itertuples():
        by_traj.setdefault((str(r.problem_id), int(r.trajectory_id)), []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj: by_traj[k].sort()

    rows = []
    skipped = 0
    for _, t in traj.iterrows():
        pid, tid = str(t["problem_id"]), int(t["trajectory_id"])
        steps = list(t["steps"])
        if not steps: continue
        if (pid, tid) not in by_traj:
            skipped += 1; continue
        n = len(steps)
        hs = np.zeros((n, hs_all.shape[1]), dtype=np.float16)
        present = np.zeros(n, dtype=bool)
        for sid, ridx in by_traj[(pid, tid)]:
            if 0 <= sid < n:
                hs[sid] = hs_all[ridx]; present[sid] = True
        for i in range(n):
            if not present[i]:
                left = i - 1
                while left >= 0 and not present[left]: left -= 1
                if left >= 0: hs[i] = hs[left]
                else:
                    right = i + 1
                    while right < n and not present[right]: right += 1
                    if right < n: hs[i] = hs[right]
        with torch.no_grad():
            probs = torch.sigmoid(net(torch.from_numpy(hs.astype(np.float32))).squeeze(-1)).numpy()
        cum = np.cumsum([len(s) for s in steps]).astype(int)
        total = int(cum[-1])
        for tau in THRESHOLDS:
            stop = n
            for i in range(n):
                w = probs[i:i+STABILITY_WINDOW]
                if len(w) < STABILITY_WINDOW: continue
                if (w >= tau).all():
                    stop = i + STABILITY_WINDOW; break
            stop = min(stop, n)
            tokens_before = int(cum[stop-1]) if stop > 0 else 0
            stopped = stop < n
            rows.append({
                "problem_id": pid, "trajectory_id": tid, "tau": tau,
                "stopped": stopped, "tokens_charged": tokens_before if stopped else total,
                "total_chars": total, "correct": int(t["correct"]),
            })
    if skipped: print(f"  (skipped {skipped} traj — no HS)")
    df = pd.DataFrame(rows)

    summary = []
    for tau, grp in df.groupby("tau"):
        n = len(grp); n_stop = int(grp["stopped"].sum())
        stopped = grp[grp["stopped"]]; unstopped = grp[~grp["stopped"]]
        summary.append({
            "tau": tau,
            "n_traj": n,
            "n_stopped": n_stop,
            "frac_stopped": n_stop / max(n, 1),
            "tokens_used_frac": float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "tokens_saved_overall": 1 - float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "pass_full_set": float(grp["correct"].mean()),
            "pass_on_stopped": float(stopped["correct"].mean()) if len(stopped) else float("nan"),
            "pass_on_unstopped": float(unstopped["correct"].mean()) if len(unstopped) else float("nan"),
            "lift_on_stopped_vs_baseline": float(stopped["correct"].mean()) - float(grp["correct"].mean()) if len(stopped) else float("nan"),
        })
    out = pd.DataFrame(summary)
    out.to_csv(OUT, index=False)

    print()
    print("=" * 95)
    print("HumanEval — HS-PRM controller × real code-exec pass@1")
    print("=" * 95)
    print("τ      n_stop  tokens_used  baseline_pass  pass_stopped  pass_unstopped  lift")
    for _, r in out.iterrows():
        print(f"  {r['tau']:.2f}  {int(r['n_stopped']):>4}    "
              f"{100*r['tokens_used_frac']:5.1f}%       "
              f"{100*r['pass_full_set']:5.1f}%        "
              f"{100*r['pass_on_stopped']:5.1f}%       "
              f"{100*r['pass_on_unstopped']:5.1f}%      "
              f"{100*r['lift_on_stopped_vs_baseline']:+5.1f}pp")
    print(f"\n✅ {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
