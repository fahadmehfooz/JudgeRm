"""P1.7b: Multi-seed CI on R23 (MATH-500 cross-application).

R23 used a single seed of K9 (seed_42) and K17 (seed_45). The headline
claim is "+15.0pp acc lift on stopped subset at τ=0.95 over 48% baseline."
Reviewers will demand a CI on the lift.

This script:
  1. Loads MATH-500 trajectories + already-extracted R1-1.5B hidden states
  2. Scores them with all 5 K9 seeds and all 5 K17 seeds
  3. Bootstraps n=300 over the 150 trajectories at the headline τ=0.95
     and at τ=0.90 to put a CI on (n_stop, acc_on_stopped, lift_vs_baseline).

Outputs:
    experiments/cross_reasoner_math500_multiseed.csv (per-seed, per-tau)
    experiments/cross_reasoner_math500_bootstrap.csv (bootstrap rows)
    experiments/cross_reasoner_math500_multiseed_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/math_r1.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_math500_via_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_math500_via_r1_1.5b_index.parquet"
K9_DIR = ROOT / "checkpoints/hidden_state_prm"
K17_DIR = ROOT / "checkpoints/hidden_state_prm_ensemble"
OUT_CSV = ROOT / "experiments/cross_reasoner_math500_multiseed.csv"
OUT_BOOT_CSV = ROOT / "experiments/cross_reasoner_math500_bootstrap.csv"
OUT_JSON = ROOT / "experiments/cross_reasoner_math500_multiseed_summary.json"

THRESHOLDS = [0.85, 0.90, 0.95]
STABILITY = 2
SEEDS = [42, 43, 44, 45, 46]
N_BOOT = 300
BOOT_SEED = 17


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
    from judgerm.step_labels_mc import answers_match
    return answers_match(pred, gold)


def compute_traj_outcomes(traj, by_traj, hs, score_fn):
    """Return per-trajectory dict: tau -> (stopped, correct) for each traj."""
    out = []
    for _, t in traj.iterrows():
        steps = list(t["steps"]); n = len(steps)
        if n == 0: continue
        pid, tid = str(t["problem_id"]), int(t["trajectory_id"])
        if (pid, tid) not in by_traj: continue
        present = np.zeros(n, bool)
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
        per_tau = {}
        for tau in THRESHOLDS:
            stop = n
            for i in range(n):
                w = ps[i:i + STABILITY]
                if len(w) < STABILITY: continue
                if (w >= tau).all():
                    stop = i + STABILITY; break
            stop = min(stop, n)
            stopped = stop < n
            tokens_before = int(cum[stop - 1]) if stop > 0 else 0
            per_tau[tau] = {
                "stopped": stopped,
                "tokens_charged": tokens_before if stopped else total,
                "total_chars": total,
            }
        out.append({
            "problem_id": pid, "trajectory_id": tid,
            "correct": int(t["correct"]),
            "per_tau": per_tau,
        })
    return out


def summarize(outcomes, head_label, seed) -> list[dict]:
    """Aggregate per-(seed, tau) summary rows."""
    rows = []
    n = len(outcomes)
    if n == 0: return rows
    baseline_acc = sum(o["correct"] for o in outcomes) / n
    for tau in THRESHOLDS:
        n_stop = 0; n_correct_stop = 0; n_correct_unstop = 0
        tokens_charged = 0; total_chars = 0
        for o in outcomes:
            r = o["per_tau"][tau]
            tokens_charged += r["tokens_charged"]
            total_chars += r["total_chars"]
            if r["stopped"]:
                n_stop += 1
                if o["correct"]: n_correct_stop += 1
            else:
                if o["correct"]: n_correct_unstop += 1
        n_unstop = n - n_stop
        acc_stop = n_correct_stop / n_stop if n_stop else float("nan")
        acc_unstop = n_correct_unstop / n_unstop if n_unstop else float("nan")
        rows.append({
            "head": head_label, "seed": seed, "tau": tau, "n": n,
            "n_stopped": n_stop,
            "frac_stopped": n_stop / n,
            "tokens_saved_overall": 1 - tokens_charged / max(total_chars, 1),
            "acc_full": baseline_acc,
            "acc_on_stopped": acc_stop,
            "acc_on_unstopped": acc_unstop,
            "lift_on_stopped": (acc_stop - baseline_acc) if not np.isnan(acc_stop) else float("nan"),
        })
    return rows


def main() -> int:
    print("Loading data...", flush=True)
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = traj.apply(
        lambda r: gold_match(str(r.get("final_answer","")).strip(),
                             str(r["gold_answer"]).strip()), axis=1
    ).astype(int)
    print(f"  {len(traj)} traj, baseline pass@1 = {traj['correct'].mean():.3f}",
          flush=True)

    hs = np.load(HS_NPY)
    idx = pd.read_parquet(HS_IDX)
    print(f"  {len(idx)} step rows, hidden_dim={hs.shape[1]}", flush=True)

    by_traj = {}
    for r in idx.itertuples():
        key = (str(r.problem_id), int(r.trajectory_id))
        by_traj.setdefault(key, []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj: by_traj[k].sort()

    rows = []
    all_outcomes_by_seed: dict[tuple[str, int], list] = {}
    for head_label, ckpt_dir in [("k9_mc", K9_DIR), ("k17_ensemble", K17_DIR)]:
        for seed in SEEDS:
            ckpt = ckpt_dir / f"seed_{seed}.pt"
            if not ckpt.exists():
                print(f"  SKIP {head_label} seed {seed} — no checkpoint", flush=True)
                continue
            print(f"\n=== {head_label} seed {seed} ===", flush=True)
            score_fn = load_head(ckpt)
            outs = compute_traj_outcomes(traj, by_traj, hs, score_fn)
            rows.extend(summarize(outs, head_label, seed))
            all_outcomes_by_seed[(head_label, seed)] = outs

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)

    # Multi-seed mean ± std
    summary = {}
    for (head, tau), grp in df.groupby(["head", "tau"]):
        v_stop = grp["frac_stopped"].values
        v_acc = grp["acc_on_stopped"].dropna().values
        v_lift = grp["lift_on_stopped"].dropna().values
        v_tokens = grp["tokens_saved_overall"].values
        summary[f"{head}_tau_{tau:.2f}"] = {
            "n_seeds": int(len(grp)),
            "frac_stopped_mean": float(v_stop.mean()),
            "frac_stopped_std": float(v_stop.std()),
            "acc_on_stopped_mean": float(v_acc.mean()) if len(v_acc) else float("nan"),
            "acc_on_stopped_std": float(v_acc.std()) if len(v_acc) else float("nan"),
            "lift_on_stopped_mean": float(v_lift.mean()) if len(v_lift) else float("nan"),
            "lift_on_stopped_std": float(v_lift.std()) if len(v_lift) else float("nan"),
            "tokens_saved_mean": float(v_tokens.mean()),
            "tokens_saved_std": float(v_tokens.std()),
        }

    # Bootstrap CI on the headline τ=0.95 K9 + τ=0.90 K17 numbers using the
    # mean-of-seeds prediction. Resample trajectories with replacement.
    rng = np.random.default_rng(BOOT_SEED)
    boot_rows = []
    for (head, tau) in [("k9_mc", 0.95), ("k9_mc", 0.90),
                        ("k17_ensemble", 0.95), ("k17_ensemble", 0.90)]:
        seed_outs = [all_outcomes_by_seed[(head, s)]
                     for s in SEEDS if (head, s) in all_outcomes_by_seed]
        if not seed_outs: continue
        n_traj = len(seed_outs[0])
        for b in range(N_BOOT):
            idxs = rng.integers(0, n_traj, size=n_traj)
            stop_acc_seeds = []
            stop_frac_seeds = []
            for outs in seed_outs:
                n_stop = 0; n_correct_stop = 0
                for i in idxs:
                    o = outs[i]
                    if o["per_tau"][tau]["stopped"]:
                        n_stop += 1
                        if o["correct"]: n_correct_stop += 1
                if n_stop:
                    stop_acc_seeds.append(n_correct_stop / n_stop)
                stop_frac_seeds.append(n_stop / len(idxs))
            boot_rows.append({
                "head": head, "tau": tau, "boot": b,
                "frac_stopped_mean_seeds": float(np.mean(stop_frac_seeds)),
                "acc_on_stopped_mean_seeds": float(np.mean(stop_acc_seeds))
                    if stop_acc_seeds else float("nan"),
            })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_BOOT_CSV, index=False)
    for (head, tau), grp in boot_df.groupby(["head", "tau"]):
        a = grp["acc_on_stopped_mean_seeds"].dropna().values
        f = grp["frac_stopped_mean_seeds"].dropna().values
        key = f"{head}_tau_{tau:.2f}_bootstrap"
        if len(a):
            summary[key] = {
                "n_boot": len(a),
                "acc_on_stopped_ci95": [float(np.percentile(a, 2.5)),
                                        float(np.percentile(a, 97.5))],
                "frac_stopped_ci95": [float(np.percentile(f, 2.5)),
                                      float(np.percentile(f, 97.5))],
            }

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)

    print()
    print("=" * 90)
    print("MATH-500 (harder pool, baseline 48%) — multi-seed CI")
    print("=" * 90)
    for (head, tau), grp in df.groupby(["head", "tau"]):
        accs = grp["acc_on_stopped"].dropna().values
        lifts = grp["lift_on_stopped"].dropna().values
        fracs = grp["frac_stopped"].values
        if not len(accs): continue
        print(f"  {head} τ={tau}: stop={fracs.mean()*100:.1f}±{fracs.std()*100:.1f}%, "
              f"acc_stop={accs.mean()*100:.1f}±{accs.std()*100:.1f}%, "
              f"lift={lifts.mean()*100:+.1f}±{lifts.std()*100:.1f}pp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
