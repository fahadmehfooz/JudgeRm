"""Threshold sweep + cost-Pareto with the hidden-state PRM (K9 winner).

Mirrors `experiments/threshold_sweep_d1.csv` and
`experiments/matched_difficulty_pareto.csv` but uses the trained
HiddenStatePRMHead (5-seed best, seed=42 → AUC 0.7724) instead of the
weaker LR calibrator. Tests the claim: "the +12pp PRM AUC translates
into a better controller cost-Pareto."

Inputs:
    data/raw/gsm8k_r1_10k.parquet                    (4,597 traj)
    data/raw/hidden_states_r1_1.5b.npy               (81,695 × 1536)
    data/raw/hidden_states_r1_1.5b_index.parquet
    checkpoints/hidden_state_prm_ensemble/seed_45.pt          (best AUC 0.7724)

Outputs:
    experiments/threshold_sweep_hidden_state_ensemble.csv
    experiments/matched_difficulty_pareto_hidden_state_ensemble.csv
    Printed comparison vs LR-controller numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
CKPT = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"
OUT_DIR = ROOT / "experiments"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
STABILITY_WINDOW = 2
LIVE_RECONSTRUCTION_RATE = 0.46  # from R9


def load_prm():
    """Load the seed-42 hidden-state PRM head and return a callable
    `score_fn(hidden_states_np)` → P(correct) ndarray.
    """
    import torch
    import torch.nn as nn

    obj = torch.load(CKPT, map_location="cpu", weights_only=True)
    hidden_dim = obj["hidden_dim"]
    mlp_dim = obj["mlp_dim"]
    net = nn.Sequential(
        nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(mlp_dim, 1),
    )
    net.load_state_dict(obj["state_dict"])
    net.eval()
    print(f"  loaded {CKPT.name}  hidden_dim={hidden_dim}  mlp_dim={mlp_dim}")

    def score(hs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.from_numpy(hs_np.astype(np.float32))
            return torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
    return score


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)

    print(f"Loading {TRAJ.name}...")
    traj_df = pd.read_parquet(TRAJ)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )
    print(f"  {len(traj_df)} traj")

    print(f"Loading hidden states from {HS_NPY.name}...")
    hs_all = np.load(HS_NPY)  # (N, 1536) float16
    idx_df = pd.read_parquet(HS_IDX)
    print(f"  {len(idx_df)} step rows, hidden_dim={hs_all.shape[1]}")

    # Build (pid, tid) -> list of (step_id, row_idx in hs_all) sorted by step_id
    print("Indexing hidden states by trajectory...")
    by_traj: dict = {}
    for r in idx_df.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj:
        by_traj[k].sort()

    print(f"Loading PRM head from {CKPT.name}...")
    score_fn = load_prm()

    # --- Per-traj decisions at each tau ---
    print("Running per-traj controller decisions...")
    rows = []
    skipped = 0
    for _, t in traj_df.iterrows():
        pid = str(t["problem_id"])
        tid = int(t["trajectory_id"])
        steps = list(t["steps"])
        n_steps = len(steps)
        if n_steps == 0:
            continue
        key = (pid, tid)
        if key not in by_traj:
            skipped += 1
            continue
        step_rows = by_traj[key]
        # Need step_id 0..n_steps-1 ideally; use what we have
        # Build hs vectors aligned with steps
        hs_for_traj = np.zeros((n_steps, hs_all.shape[1]), dtype=np.float16)
        present_mask = np.zeros(n_steps, dtype=bool)
        for sid, ridx in step_rows:
            if 0 <= sid < n_steps:
                hs_for_traj[sid] = hs_all[ridx]
                present_mask[sid] = True
        # If any step missing (rare; truncated extraction), fall back to
        # neighbor's vector
        for i in range(n_steps):
            if not present_mask[i]:
                # nearest filled neighbor
                left = i - 1
                while left >= 0 and not present_mask[left]:
                    left -= 1
                right = i + 1
                while right < n_steps and not present_mask[right]:
                    right += 1
                if left >= 0:
                    hs_for_traj[i] = hs_for_traj[left]
                elif right < n_steps:
                    hs_for_traj[i] = hs_for_traj[right]

        probs = score_fn(hs_for_traj)
        cum_chars = np.cumsum([len(s) for s in steps]).astype(int)
        total_chars = int(cum_chars[-1])

        for tau in THRESHOLDS:
            stop_idx = n_steps
            for i in range(n_steps):
                window = probs[i:i + STABILITY_WINDOW]
                if len(window) < STABILITY_WINDOW:
                    continue
                if (window >= tau).all():
                    stop_idx = i + STABILITY_WINDOW
                    break
            stop_idx = min(stop_idx, n_steps)
            tokens_before = int(cum_chars[stop_idx - 1]) if stop_idx > 0 else 0
            stopped = stop_idx < n_steps
            rows.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "tau": tau,
                "n_steps": n_steps,
                "total_chars": total_chars,
                "stop_idx": stop_idx,
                "tokens_charged": tokens_before if stopped else total_chars,
                "stopped": stopped,
                "conf_at_stop": float(probs[stop_idx - 1]) if stop_idx > 0 else 0.0,
                "correct": bool(t["correct"]),
            })

    if skipped:
        print(f"  (skipped {skipped} traj — no hidden states extracted)")
    decisions = pd.DataFrame(rows)

    # --- threshold sweep summary (matching threshold_sweep_d1.csv schema) ---
    print("Computing per-tau summary...")
    sweep_rows = []
    for tau, grp in decisions.groupby("tau"):
        n = len(grp)
        n_stopped = int(grp["stopped"].sum())
        unstopped = grp[~grp["stopped"]]
        stopped = grp[grp["stopped"]]
        full_acc = float(grp["correct"].mean())
        # tokens-saved on stopped subset
        if len(stopped):
            tokens_saved_on_stopped = float(
                1 - stopped["tokens_charged"].sum() / max(stopped["total_chars"].sum(), 1)
            )
            full_acc_on_stopped = float(stopped["correct"].mean())
        else:
            tokens_saved_on_stopped = 0.0
            full_acc_on_stopped = 0.0
        # tokens-saved overall
        mean_tokens_charged = float(grp["tokens_charged"].mean())
        mean_tokens_full = float(grp["total_chars"].mean())
        frac_tokens_used = mean_tokens_charged / max(mean_tokens_full, 1)

        # honest pareto framings
        correct_unstopped = int(grp.loc[~grp["stopped"], "correct"].sum())
        acc_naive = correct_unstopped / n
        acc_optimistic = full_acc
        acc_realistic = (
            grp.loc[grp["stopped"], "correct"].sum() * LIVE_RECONSTRUCTION_RATE
            + correct_unstopped
        ) / n

        sweep_rows.append({
            "n": n,
            "n_early_stopped": n_stopped,
            "n_ran_to_end": n - n_stopped,
            "full_accuracy": full_acc,
            "full_accuracy_on_stopped": full_acc_on_stopped,
            "mean_tokens_saved_on_stopped": tokens_saved_on_stopped,
            "frac_tokens_used_vs_full": frac_tokens_used,
            "mean_tokens_saved_overall": 1 - frac_tokens_used,
            "acc_optimistic_reconstruct": acc_optimistic,
            "acc_realistic_reconstruct_@46pct": acc_realistic,
            "acc_naive_no_reconstruct": acc_naive,
            "threshold": tau,
        })
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_DIR / "threshold_sweep_hidden_state_ensemble.csv", index=False)
    pareto_df = sweep_df[[
        "threshold", "n_early_stopped", "frac_tokens_used_vs_full",
        "mean_tokens_saved_overall", "acc_optimistic_reconstruct",
        "acc_realistic_reconstruct_@46pct", "acc_naive_no_reconstruct",
    ]].rename(columns={"threshold": "tau", "n_early_stopped": "n_stopped"})
    pareto_df.insert(2, "frac_stopped", pareto_df["n_stopped"] / sweep_df["n"])
    pareto_df.to_csv(OUT_DIR / "matched_difficulty_pareto_hidden_state_ensemble.csv", index=False)

    # --- Print comparison ---
    print()
    print("=" * 88)
    print("HIDDEN-STATE PRM CONTROLLER (K9 winner) — threshold sweep")
    print("=" * 88)
    print("τ      n_stop    tokens_used  acc_full  acc_stop   tokens_saved_overall  acc_real(46%)")
    for _, r in sweep_df.iterrows():
        print(
            f"  {r['threshold']:.2f}  {int(r['n_early_stopped']):>4}    "
            f"{100*r['frac_tokens_used_vs_full']:5.1f}%      "
            f"{100*r['full_accuracy']:5.1f}%   {100*r['full_accuracy_on_stopped']:5.1f}%      "
            f"{100*r['mean_tokens_saved_overall']:5.1f}%               "
            f"{100*r['acc_realistic_reconstruct_@46pct']:5.1f}%"
        )

    # --- Compare vs LR controller (existing) ---
    lr_path = OUT_DIR / "threshold_sweep_d1.csv"
    if lr_path.exists():
        lr = pd.read_csv(lr_path)
        print()
        print("=" * 88)
        print("LR CONTROLLER (existing, R5) — for comparison")
        print("=" * 88)
        print("τ      n_stop    full_acc  acc_stop   tokens_saved_overall")
        for _, r in lr.iterrows():
            saved = 1 - (r['mean_tokens_saved_all'] if 'mean_tokens_saved_all' in r else 0)
            print(
                f"  {r['threshold']:.2f}  {int(r['n_early_stopped']):>4}    "
                f"{100*r['full_accuracy']:5.1f}%   {100*r['full_accuracy_on_stopped']:5.1f}%      "
                f"{100*r.get('mean_tokens_saved_all', 0):5.1f}%"
            )

    print()
    print(f"✅ Wrote:")
    print(f"   {OUT_DIR/'threshold_sweep_hidden_state_ensemble.csv'}")
    print(f"   {OUT_DIR/'matched_difficulty_pareto_hidden_state_ensemble.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
