"""K1 cross-reasoner analysis: how does the method generalize from R1-1.5B to
stronger open reasoners (Qwen3-32B, GPT-OSS-120B)?

Three sub-questions:

  1. **Trajectory accuracy across reasoners**: how well does each open model
     do on GSM8K out-of-the-box? (sanity check)
  2. **Single-judge ↔ frontier-judge correlation on Qwen3-32B traj**:
     Llama-3.1-8B-Instant vs Llama-3.3-70B (the same R3 question, but
     across reasoning models — does the correlation hold for stronger
     reasoners?)
  3. **Calibrator transfer**: take the LR calibrator trained on 1.5B traj
     + Qwen-7B judge, apply it to Qwen3-32B traj + Llama-3.1-8B judge.
     Compare controller behaviour (frac stopped, tokens saved).

Inputs (all available now):
    data/raw/gsm8k_qwen3_32b.parquet          (260 traj)
    data/raw/gsm8k_qwen3_32b_llama8b_judgments.parquet
    data/raw/gsm8k_qwen3_32b_llama70b_judgments.parquet
    data/raw/gsm8k_gptoss120b.parquet         (380 traj)
    data/raw/gsm8k_gptoss120b_llama4scout_judgments.parquet
    checkpoints/calibrator_d1.joblib          (R1-1.5B + Qwen-7B trained)

Outputs:
    experiments/cross_reasoner_summary.csv
    experiments/cross_reasoner_correlation.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judgerm.calibration import Calibrator
from judgerm.features import trajectory_to_features


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
CAL_PATH = ROOT / "checkpoints/calibrator_d1.joblib"

REASONERS = {
    "R1-Distill-Qwen-1.5B (in-dist)": {
        "traj": "data/raw/gsm8k_r1_10k.parquet",
        "judges": {"qwen-7b-awq": "data/raw/gsm8k_r1_10k_qwen_judgments.parquet"},
    },
    "Qwen3-32B": {
        "traj": "data/raw/gsm8k_qwen3_32b.parquet",
        "judges": {
            "llama-3.1-8b-instant": "data/raw/gsm8k_qwen3_32b_llama8b_judgments.parquet",
            "llama-3.3-70b-versatile": "data/raw/gsm8k_qwen3_32b_llama70b_judgments.parquet",
        },
    },
    "GPT-OSS-120B": {
        "traj": "data/raw/gsm8k_gptoss120b.parquet",
        "judges": {
            "meta-llama/llama-4-scout-17b-16e-instruct":
                "data/raw/gsm8k_gptoss120b_llama4scout_judgments.parquet",
        },
    },
}


def _accuracy(traj_path: Path) -> tuple[int, float, float, int]:
    """Load trajectory parquet; return (n, pass@1, mean_chars, mean_steps)."""
    if not traj_path.exists():
        return (0, 0.0, 0.0, 0)
    df = pd.read_parquet(traj_path)
    if len(df) == 0:
        return (0, 0.0, 0.0, 0)
    correct = (df["final_answer"].astype(str).str.strip()
               == df["gold_answer"].astype(str).str.strip()).mean()
    chars = df["steps"].apply(lambda s: sum(len(x) for x in s)).mean()
    steps = df["steps"].apply(len).mean()
    return (len(df), float(correct), float(chars), int(steps))


def _join_ratings(judge_dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer-join all judge dataframes on (problem_id, trajectory_id, step_id),
    one column per judge_name suffixed by `_<short>`.
    """
    out = None
    for name, df in judge_dfs.items():
        sub = df[["problem_id", "trajectory_id", "step_id", "rating"]].copy()
        sub.rename(columns={"rating": f"rating_{name}"}, inplace=True)
        out = sub if out is None else out.merge(
            sub, on=["problem_id", "trajectory_id", "step_id"], how="outer"
        )
    return out


def main() -> int:
    EXP.mkdir(exist_ok=True)

    # ----- 1. Per-reasoner accuracy + trajectory stats -----
    print("=" * 70)
    print("Cross-reasoner trajectory stats")
    print("=" * 70)
    rows = []
    for name, cfg in REASONERS.items():
        n, acc, chars, steps = _accuracy(ROOT / cfg["traj"])
        rows.append({"reasoner": name, "n_traj": n, "pass@1": acc,
                     "mean_chars": chars, "mean_steps": steps})
        print(f"  {name}: n={n}  pass@1={100*acc:.1f}%  "
              f"mean_chars={int(chars)}  mean_steps={steps}")
    pd.DataFrame(rows).to_csv(EXP / "cross_reasoner_summary.csv", index=False)

    # ----- 2. Single-judge ↔ frontier-judge correlation on Qwen3-32B -----
    print()
    print("=" * 70)
    print("Single-judge ↔ frontier-judge correlation on stronger reasoners")
    print("=" * 70)
    corr_rows = []
    for reasoner_name, cfg in REASONERS.items():
        if len(cfg["judges"]) < 2:
            continue
        judge_dfs = {n: pd.read_parquet(ROOT / p) for n, p in cfg["judges"].items()}
        joined = _join_ratings(judge_dfs)
        # Drop rows with NaN in any judge
        cols = [c for c in joined.columns if c.startswith("rating_")]
        clean = joined.dropna(subset=cols).copy()
        for c in cols:
            clean[c] = clean[c].astype(float)
        if len(clean) < 20:
            print(f"  {reasoner_name}: only {len(clean)} co-rated steps, skipping")
            continue

        names = [c.replace("rating_", "") for c in cols]
        from itertools import combinations
        for a, b in combinations(range(len(cols)), 2):
            ca, cb = cols[a], cols[b]
            na, nb = names[a], names[b]
            x = clean[ca].values
            y = clean[cb].values
            if x.std() < 1e-6 or y.std() < 1e-6:
                pearson = float("nan")
            else:
                pearson = float(np.corrcoef(x, y)[0, 1])
            try:
                from scipy.stats import spearmanr
                spearman = float(spearmanr(x, y).correlation)
            except Exception:
                spearman = float("nan")
            print(f"  {reasoner_name}: {na} vs {nb}  n={len(clean)}  "
                  f"Pearson={pearson:.3f}  Spearman={spearman:.3f}")
            corr_rows.append({
                "reasoner": reasoner_name, "judge_a": na, "judge_b": nb,
                "n_steps": len(clean), "pearson": pearson, "spearman": spearman,
            })
    pd.DataFrame(corr_rows).to_csv(EXP / "cross_reasoner_correlation.csv", index=False)

    # ----- 3. Calibrator transfer: R1-1.5B-trained calibrator on stronger reasoners -----
    print()
    print("=" * 70)
    print("Calibrator transfer: R1-1.5B+Qwen-7B-trained calibrator → new reasoners")
    print("=" * 70)
    cal = Calibrator.load(CAL_PATH)
    transfer_rows = []

    for reasoner_name, cfg in REASONERS.items():
        if "in-dist" in reasoner_name:
            continue  # skip in-distribution

        traj_df = pd.read_parquet(ROOT / cfg["traj"])
        traj_df["correct"] = (
            traj_df["final_answer"].astype(str).str.strip()
            == traj_df["gold_answer"].astype(str).str.strip()
        )
        # Use the first judge available
        judge_name, judge_path = next(iter(cfg["judges"].items()))
        judge_df = pd.read_parquet(ROOT / judge_path)
        judge_df = judge_df.dropna(subset=["rating"]) if "rating" in judge_df.columns else judge_df

        # Build (pid, tid) -> ratings list
        rmap: dict = {}
        for r in judge_df.itertuples():
            key = (r.problem_id, int(r.trajectory_id))
            rmap.setdefault(key, []).append((int(r.step_id), float(r.rating)))
        for k in rmap:
            rmap[k].sort()
            rmap[k] = [v for _, v in rmap[k]]

        # Per-traj controller decision at τ=0.85
        for tau in [0.70, 0.80, 0.85, 0.90]:
            stopped, total_chars_charged, total_chars_full = 0, 0, 0
            stopped_correct, unstopped_correct = 0, 0
            stopped_n, unstopped_n = 0, 0
            n_eval = 0
            for _, t in traj_df.iterrows():
                pid, tid = t["problem_id"], int(t["trajectory_id"])
                steps = list(t["steps"])
                if not steps:
                    continue
                ratings = rmap.get((pid, tid), [3.0] * len(steps))
                # pad/truncate
                if len(ratings) < len(steps):
                    ratings += [3.0] * (len(steps) - len(ratings))
                else:
                    ratings = ratings[:len(steps)]
                feats = trajectory_to_features(steps, ratings)
                probs = cal.predict_proba(feats)
                cum_chars = np.cumsum([len(s) for s in steps]).astype(int)
                total_chars = int(cum_chars[-1])

                stop_idx = len(steps)
                for i in range(len(steps)):
                    win = probs[i:i+2]
                    if len(win) < 2:
                        continue
                    if (win >= tau).all():
                        stop_idx = i + 2
                        break
                stop_idx = min(stop_idx, len(steps))
                tokens_before = int(cum_chars[stop_idx - 1]) if stop_idx > 0 else 0
                was_stopped = stop_idx < len(steps)

                total_chars_full += total_chars
                total_chars_charged += tokens_before if was_stopped else total_chars
                if was_stopped:
                    stopped += 1
                    stopped_n += 1
                    stopped_correct += int(t["correct"])
                else:
                    unstopped_n += 1
                    unstopped_correct += int(t["correct"])
                n_eval += 1

            if n_eval == 0:
                continue
            transfer_rows.append({
                "reasoner": reasoner_name,
                "judge": judge_name,
                "tau": tau,
                "n_traj": n_eval,
                "frac_stopped": stopped / n_eval,
                "tokens_used_frac": total_chars_charged / max(total_chars_full, 1),
                "acc_full": (stopped_correct + unstopped_correct) / n_eval,
                "acc_on_stopped": stopped_correct / max(stopped_n, 1),
                "acc_on_unstopped": unstopped_correct / max(unstopped_n, 1),
            })
            print(f"  {reasoner_name} (judge {judge_name}) τ={tau:.2f}  "
                  f"n={n_eval}  stopped={100*stopped/n_eval:.1f}%  "
                  f"tokens_used={100*total_chars_charged/max(total_chars_full,1):.1f}%  "
                  f"acc_stop={100*stopped_correct/max(stopped_n,1):.1f}%  "
                  f"acc_unstop={100*unstopped_correct/max(unstopped_n,1):.1f}%")

    pd.DataFrame(transfer_rows).to_csv(EXP / "cross_reasoner_transfer.csv", index=False)

    print()
    print("=" * 70)
    print("✅ Wrote:")
    print(f"   {EXP/'cross_reasoner_summary.csv'}")
    print(f"   {EXP/'cross_reasoner_correlation.csv'}")
    print(f"   {EXP/'cross_reasoner_transfer.csv'}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
