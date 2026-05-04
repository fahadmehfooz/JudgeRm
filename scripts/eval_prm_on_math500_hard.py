"""T7: Harder R16 subset — re-run cross-reasoner controller on MATH-500
R1-Distill-Qwen-1.5B trajectories (300 traj, 48% pass@1) instead of the
saturated GSM8K+Qwen3-32B (96.5% pass@1). The HS-PRM was trained on
GSM8K R1-1.5B trajectories — this is cross-domain (math-competition vs
grade-school) at the same reasoner.

The PRM head is the K9 hidden-state PRM (seed=42). The controller stops
when 2 consecutive steps have probs >= τ.

Output:
    experiments/cross_reasoner_math500_hard.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/math_r1.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_math500_via_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_math500_via_r1_1.5b_index.parquet"
CKPT = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"      # MC supervised
CKPT_ENS = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"  # ensemble supervised
OUT_CSV = ROOT / "experiments/cross_reasoner_math500_hard.csv"

THRESHOLDS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
STABILITY = 2


def load_head(ckpt: Path):
    import torch, torch.nn as nn
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"]); net.eval()
    def score(x):
        with torch.no_grad():
            return torch.sigmoid(net(torch.from_numpy(x.astype(np.float32))).squeeze(-1)).cpu().numpy()
    return score


def gold_match(pred: str, gold: str) -> bool:
    """Use the same fuzzy match as step_labels_mc.answers_match."""
    from judgerm.step_labels_mc import answers_match
    return answers_match(pred, gold)


def main() -> int:
    if not HS_NPY.exists():
        print(f"ERROR: {HS_NPY} not yet present; run extract first.")
        return 1
    print("Loading data...")
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = traj.apply(
        lambda r: gold_match(str(r.get("final_answer","")).strip(),
                             str(r["gold_answer"]).strip()), axis=1
    ).astype(int)
    print(f"  {len(traj)} traj, baseline pass@1 = {traj['correct'].mean():.3f}")

    hs = np.load(HS_NPY)
    idx = pd.read_parquet(HS_IDX)
    print(f"  {len(idx)} step rows, hidden_dim={hs.shape[1]}")

    by_traj = {}
    for r in idx.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj: by_traj[k].sort()

    head_mc = load_head(CKPT)
    head_ens = load_head(CKPT_ENS) if CKPT_ENS.exists() else None

    def evaluate(score_fn, head_label: str):
        rows = []
        for _, t in traj.iterrows():
            steps = list(t["steps"]); n = len(steps)
            if n == 0: continue
            pid, tid = str(t["problem_id"]), int(t["trajectory_id"])
            if (pid, tid) not in by_traj: continue
            ps = np.zeros(n); present = np.zeros(n, bool)
            hs_traj = np.zeros((n, hs.shape[1]), dtype=np.float16)
            for sid, ridx in by_traj[(pid, tid)]:
                if 0 <= sid < n:
                    hs_traj[sid] = hs[ridx]; present[sid] = True
            for i in range(n):
                if not present[i]:
                    left = i - 1
                    while left >= 0 and not present[left]: left -= 1
                    if left >= 0: hs_traj[i] = hs_traj[left]
            ps = score_fn(hs_traj)
            cum = np.cumsum([len(s) for s in steps]).astype(int)
            total = int(cum[-1])
            for tau in THRESHOLDS:
                stop = n
                for i in range(n):
                    w = ps[i:i + STABILITY]
                    if len(w) < STABILITY: continue
                    if (w >= tau).all():
                        stop = i + STABILITY; break
                stop = min(stop, n)
                tokens_before = int(cum[stop - 1]) if stop > 0 else 0
                stopped = stop < n
                rows.append({
                    "head": head_label,
                    "problem_id": pid, "trajectory_id": tid,
                    "tau": tau, "stopped": stopped,
                    "tokens_charged": tokens_before if stopped else total,
                    "total_chars": total,
                    "correct": int(t["correct"]),
                })
        return pd.DataFrame(rows)

    df_mc = evaluate(head_mc, "k9_mc")
    df_ens = evaluate(head_ens, "k17_ensemble") if head_ens else pd.DataFrame()
    df = pd.concat([df_mc, df_ens], ignore_index=True) if len(df_ens) else df_mc

    summary = []
    for (head, tau), grp in df.groupby(["head", "tau"]):
        n = len(grp); n_stop = int(grp["stopped"].sum())
        stopped = grp[grp["stopped"]]; unstopped = grp[~grp["stopped"]]
        full_acc = float(grp["correct"].mean())
        c_unstop = int(unstopped["correct"].sum())
        c_stop = int(stopped["correct"].sum())
        acc_real = (c_stop * 0.46 + c_unstop) / n
        summary.append({
            "head": head, "tau": tau, "n": n,
            "n_stopped": n_stop, "frac_stopped": n_stop / n,
            "tokens_used_frac": float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "tokens_saved_overall": 1 - float(grp["tokens_charged"].mean() / max(grp["total_chars"].mean(), 1)),
            "acc_full": full_acc,
            "acc_on_stopped": float(stopped["correct"].mean()) if len(stopped) else float("nan"),
            "acc_on_unstopped": float(unstopped["correct"].mean()) if len(unstopped) else float("nan"),
            "acc_realistic_46pct": acc_real,
        })
    out = pd.DataFrame(summary)
    out.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}")
    print()
    print("=" * 90)
    print("MATH-500 (HARDER POOL, R1-1.5B baseline pass@1 = 48%)")
    print("=" * 90)
    for head, sub in out.groupby("head"):
        print(f"\n  HEAD: {head}")
        print("  τ      n_stop   tokens_saved   acc_stop   acc_unstop   acc_real(46%)")
        for _, r in sub.iterrows():
            ast = f"{100 * r['acc_on_stopped']:5.1f}%" if not np.isnan(r['acc_on_stopped']) else "  n/a"
            aus = f"{100 * r['acc_on_unstopped']:5.1f}%" if not np.isnan(r['acc_on_unstopped']) else "  n/a"
            print(f"    {r['tau']:.2f}  {int(r['n_stopped']):>3}      "
                  f"{100 * r['tokens_saved_overall']:5.1f}%        "
                  f"{ast}     {aus}      "
                  f"{100 * r['acc_realistic_46pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
