"""K3 — Matched-difficulty, oracle-gap, and cost-Pareto analysis.

Destroys the "+Xpp on stopped subset" selection-bias framing by computing
honest comparisons:

  1. **Cost-Pareto on FULL set** (not stopped subset). At each τ, what
     accuracy does the *deployed* controller achieve at what mean token cost?
     Three variants:
        - optimistic: stopped traj get their full-run answer (upper bound)
        - naïve: stopped traj get the partial-text answer (lower bound)
        - realistic: stopped traj get full-run answer at the measured
          reconstruction recovery rate from the live streaming experiment
  2. **Oracle-gap**: at each τ, if we picked the top-n_stopped trajectories
     by calibrator confidence, what accuracy would we get? If that's close
     to the controller's stopped-subset accuracy, the controller is a
     near-optimal selector (its "lift" is real selection, not noise).
  3. **Difficulty stratification**: bucket problems by length. Does the
     controller preferentially stop easy ones?

Inputs (all existing, no Azure):
    - data/raw/gsm8k_r1_10k.parquet (4597 traj from R1-Distill-Qwen-1.5B)
    - data/raw/gsm8k_r1_10k_qwen_judgments.parquet (82K Qwen judgments)
    - checkpoints/calibrator_d1.joblib

Outputs:
    - experiments/matched_difficulty_pareto.csv
    - experiments/matched_difficulty_strata.csv
    - experiments/oracle_gap.csv
    - Printed summary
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
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
JUDGMENTS = ROOT / "data/raw/gsm8k_r1_10k_qwen_judgments.parquet"
CAL = ROOT / "checkpoints/calibrator_d1.joblib"
OUT_DIR = ROOT / "experiments"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
STABILITY_WINDOW = 2

# Measured from live streaming Qwen-7B-AWQ run (RESULTS.md R9):
# of 63% of trajectories stopped, reconstructed answer correct at 46%
# (vs 92% unstopped). That 46% is the "realistic reconstruction rate" —
# the probability that the budget-extension prompt recovers the full-run
# answer from a stopped partial trajectory. Used as a scalar in between
# optimistic (100%) and naïve (depends on stop depth).
LIVE_RECONSTRUCTION_RATE = 0.46

# s1-style fixed-budget comparison from experiments/budgetforcing_300traj.csv
# (subset but on same R1-Distill-Qwen-1.5B trajectories).
# {budget_tokens: accuracy}
FIXED_BUDGET_BASELINE = {
    512: 0.707,
    1024: 0.770,
    2048: 0.803,
    4096: 0.830,
}


def load_data():
    """Load trajectories + judgments, join per-step ratings."""
    print(f"Loading {TRAJ.name}...")
    traj_df = pd.read_parquet(TRAJ)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    )
    print(f"  {len(traj_df)} trajectories; {100 * traj_df['correct'].mean():.1f}% correct")

    print(f"Loading {JUDGMENTS.name}...")
    judge_df = pd.read_parquet(JUDGMENTS)
    print(f"  {len(judge_df)} judgments")

    # Build per-(pid,tid) rating list aligned to step order. Missing or
    # NaN ratings (judge failed to parse that step) get the neutral 3.0.
    ratings_map: dict = {}
    for row in judge_df.itertuples():
        key = (row.problem_id, int(row.trajectory_id))
        r = row.rating
        if r is None or (isinstance(r, float) and np.isnan(r)):
            r = 3.0
        ratings_map.setdefault(key, []).append((int(row.step_id), float(r)))
    ratings_by_traj: dict = {}
    for key, lst in ratings_map.items():
        lst.sort()
        ratings_by_traj[key] = [r for _, r in lst]

    return traj_df, ratings_by_traj


def decide_per_traj(cal: Calibrator, traj_df: pd.DataFrame, ratings_by_traj: dict) -> pd.DataFrame:
    """For each (pid, tid), run the calibrator on features and find the
    *earliest* step where K=STABILITY_WINDOW consecutive step probs >= each τ.
    Returns one row per (traj, τ) with cost/accuracy summary fields.
    """
    rows = []
    missing = 0
    for _, t in traj_df.iterrows():
        pid = t["problem_id"]
        tid = int(t["trajectory_id"])
        steps = list(t["steps"])
        n_steps = len(steps)
        if n_steps == 0:
            continue

        ratings = ratings_by_traj.get((pid, tid))
        if ratings is None:
            missing += 1
            ratings = [3.0] * n_steps
        else:
            # pad / truncate to align with steps length (rare edge case)
            if len(ratings) < n_steps:
                ratings = ratings + [3.0] * (n_steps - len(ratings))
            elif len(ratings) > n_steps:
                ratings = ratings[:n_steps]

        feats = trajectory_to_features(steps, ratings)
        probs = cal.predict_proba(feats)
        cum_chars = np.cumsum([len(s) for s in steps]).astype(int)
        total_chars = int(cum_chars[-1])

        for tau in THRESHOLDS:
            stop_idx = n_steps  # default: run to end
            for i in range(n_steps):
                window = probs[i : i + STABILITY_WINDOW]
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
                "tokens_before_stop": tokens_before,
                "tokens_charged": tokens_before if stopped else total_chars,
                "stopped": stopped,
                "conf_at_stop": float(probs[stop_idx - 1]) if stop_idx > 0 else 0.0,
                "correct": bool(t["correct"]),
            })

    if missing:
        print(f"  (warn) {missing} traj had no judgments — used neutral rating 3.0")
    return pd.DataFrame(rows)


def cost_pareto(decisions: pd.DataFrame) -> pd.DataFrame:
    """For each τ, compute the three-variant cost-Pareto row on the FULL set."""
    rows = []
    for tau, grp in decisions.groupby("tau"):
        n = len(grp)
        n_stopped = int(grp["stopped"].sum())
        n_unstopped = n - n_stopped

        mean_chars_charged = float(grp["tokens_charged"].mean())
        mean_chars_full = float(grp["total_chars"].mean())
        frac_tokens_used = mean_chars_charged / mean_chars_full if mean_chars_full > 0 else 1.0

        # OPTIMISTIC: stopped traj magically deliver their full-run answer
        # (i.e. reconstruction 100% reliable). This is the upper bound; in
        # reality the budget-extension reconstruction recovers <100% of
        # full answers.
        acc_optimistic = float(grp["correct"].mean())

        # NAÏVE: stopped traj lose the answer and score 0; unstopped deliver
        # their full-run answer. Lower bound — the "what happens if we just
        # stop generating" scenario. Matches the `early_accuracy_all` column
        # in threshold_sweep_d1.csv.
        correct_unstopped = int(grp.loc[~grp["stopped"], "correct"].sum())
        acc_naive = correct_unstopped / n

        # REALISTIC: stopped traj deliver their full-run answer at
        # LIVE_RECONSTRUCTION_RATE probability, else 0. Unstopped traj
        # deliver full-run answer unconditionally.
        correct_stopped_recovered = (
            grp.loc[grp["stopped"], "correct"].sum() * LIVE_RECONSTRUCTION_RATE
        )
        acc_realistic = (correct_stopped_recovered + correct_unstopped) / n

        rows.append({
            "tau": tau,
            "n_stopped": n_stopped,
            "frac_stopped": n_stopped / n,
            "mean_chars_charged": mean_chars_charged,
            "frac_tokens_used_vs_full": frac_tokens_used,
            "mean_tokens_saved_overall": 1 - frac_tokens_used,
            "acc_optimistic_reconstruct": acc_optimistic,
            "acc_realistic_reconstruct_@46pct": acc_realistic,
            "acc_naive_no_reconstruct": acc_naive,
        })
    return pd.DataFrame(rows)


def oracle_gap(decisions: pd.DataFrame) -> pd.DataFrame:
    """For each τ, compare the controller's stopped-subset accuracy to
    the accuracy of the top-N trajectories by conf_at_stop (where N equals
    the controller's n_stopped at that τ). If they're close, the controller
    is a near-optimal selector given its own signal.
    """
    rows = []
    for tau, grp in decisions.groupby("tau"):
        n_stopped = int(grp["stopped"].sum())
        if n_stopped == 0:
            rows.append({"tau": tau, "n_stopped": 0,
                         "controller_stopped_acc": float("nan"),
                         "oracle_topn_by_conf_acc": float("nan"),
                         "controller_minus_oracle": float("nan"),
                         "random_selection_acc_exp": float("nan")})
            continue

        stopped_subset = grp[grp["stopped"]]
        controller_acc = float(stopped_subset["correct"].mean())

        # Oracle top-N by calibrator's own confidence-at-stop signal (only
        # *among stopped* is not interesting since those are already the
        # ones it picked — compare to top-N across ALL traj, including
        # unstopped).
        all_conf = grp.sort_values("conf_at_stop", ascending=False)
        oracle_topn = all_conf.head(n_stopped)
        oracle_acc = float(oracle_topn["correct"].mean())

        random_exp = float(grp["correct"].mean())

        rows.append({
            "tau": tau,
            "n_stopped": n_stopped,
            "controller_stopped_acc": controller_acc,
            "oracle_topn_by_conf_acc": oracle_acc,
            "controller_minus_oracle": controller_acc - oracle_acc,
            "random_selection_acc_exp": random_exp,
        })
    return pd.DataFrame(rows)


def difficulty_strata(decisions: pd.DataFrame, traj_df: pd.DataFrame) -> pd.DataFrame:
    """Bucket problems by problem-text length (rough difficulty proxy).
    At τ=0.85, show stop-rate and accuracy within each bucket.
    """
    problem_len = traj_df[["problem_id", "problem_text"]].drop_duplicates().set_index("problem_id")
    problem_len["prob_chars"] = problem_len["problem_text"].str.len()

    tau_focus = 0.85
    d = decisions[decisions["tau"] == tau_focus].copy()
    d = d.merge(problem_len[["prob_chars"]], left_on="problem_id", right_index=True)

    # Tertile buckets by prob_chars
    q33, q66 = d["prob_chars"].quantile([0.33, 0.66])
    def bucket(x):
        return "short" if x <= q33 else ("medium" if x <= q66 else "long")
    d["bucket"] = d["prob_chars"].apply(bucket)

    rows = []
    for b in ["short", "medium", "long"]:
        g = d[d["bucket"] == b]
        if len(g) == 0:
            continue
        n = len(g)
        n_stopped = int(g["stopped"].sum())
        rows.append({
            "bucket": b,
            "n_traj": n,
            "mean_prob_chars": float(g["prob_chars"].mean()),
            "frac_stopped_@0.85": n_stopped / n,
            "mean_tokens_saved_overall": 1 - float(g["tokens_charged"].mean()) / float(g["total_chars"].mean()),
            "acc_full": float(g["correct"].mean()),
            "acc_on_stopped": float(g.loc[g["stopped"], "correct"].mean()) if n_stopped else float("nan"),
            "acc_on_unstopped": float(g.loc[~g["stopped"], "correct"].mean()) if n - n_stopped else float("nan"),
        })
    return pd.DataFrame(rows)


def render_summary(pareto: pd.DataFrame, oracle: pd.DataFrame, strata: pd.DataFrame):
    print("\n" + "=" * 78)
    print("K3 — MATCHED-DIFFICULTY / COST-PARETO / ORACLE-GAP ANALYSIS")
    print("=" * 78)

    print("\n[1] Cost-Pareto on FULL set (the honest Pareto curve)")
    print("    Three accuracy variants per τ: optimistic / realistic (46% recovery) / naïve")
    print("    Below each τ you see: (tokens_used%, accuracy_optimistic, accuracy_realistic, accuracy_naive)")
    print("-" * 78)
    for _, r in pareto.iterrows():
        print(
            f"  τ={r['tau']:.2f} | n_stop={int(r['n_stopped']):>4} "
            f"| tokens_used={100 * r['frac_tokens_used_vs_full']:5.1f}% "
            f"| acc_opt={100 * r['acc_optimistic_reconstruct']:5.1f}% "
            f"| acc_real={100 * r['acc_realistic_reconstruct_@46pct']:5.1f}% "
            f"| acc_naive={100 * r['acc_naive_no_reconstruct']:5.1f}%"
        )
    print()
    print("    Fixed-budget baseline (s1 style, from budgetforcing_300traj.csv):")
    for tok, acc in FIXED_BUDGET_BASELINE.items():
        print(f"      budget={tok:>4} tokens: acc={100 * acc:.1f}%")

    print("\n[2] Oracle-gap — is controller's stopped-subset accuracy close to")
    print("    picking top-N by the calibrator's own confidence signal?")
    print("-" * 78)
    for _, r in oracle.iterrows():
        if np.isnan(r.get("controller_stopped_acc", np.nan)):
            continue
        print(
            f"  τ={r['tau']:.2f} | n_stop={int(r['n_stopped']):>4} "
            f"| ctrl_stop_acc={100 * r['controller_stopped_acc']:5.1f}% "
            f"| oracle_topN_acc={100 * r['oracle_topn_by_conf_acc']:5.1f}% "
            f"| Δ={100 * r['controller_minus_oracle']:+5.1f}pp "
            f"| rand_expect={100 * r['random_selection_acc_exp']:5.1f}%"
        )
    print("\n    If Δ is small, the controller IS a near-optimal selector given")
    print("    its own signal; the 'lift' isn't noise. Gap to random baseline")
    print("    tells you the size of the real selection effect.")

    print("\n[3] Difficulty stratification at τ=0.85 (bucketed by problem_text length)")
    print("-" * 78)
    for _, r in strata.iterrows():
        print(
            f"  {r['bucket']:<7} | n={int(r['n_traj']):>5} | "
            f"prob_chars≈{int(r['mean_prob_chars']):>4} | "
            f"stop={100 * r['frac_stopped_@0.85']:5.1f}% | "
            f"saved={100 * r['mean_tokens_saved_overall']:5.1f}% | "
            f"acc_full={100 * r['acc_full']:5.1f}% | "
            f"acc_stop={100 * (r['acc_on_stopped'] if not np.isnan(r['acc_on_stopped']) else 0):5.1f}%"
        )
    print("\n    If controller preferentially stops 'short' traj at higher rate,")
    print("    then the lift is partly difficulty-selection. Report this honestly.")


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)

    if not TRAJ.exists() or not JUDGMENTS.exists() or not CAL.exists():
        print(f"ERROR: missing inputs. Need {TRAJ}, {JUDGMENTS}, {CAL}", file=sys.stderr)
        return 2

    cal = Calibrator.load(CAL)
    traj_df, ratings_by_traj = load_data()

    print("\nRunning per-trajectory controller decisions at each τ...")
    decisions = decide_per_traj(cal, traj_df, ratings_by_traj)
    print(f"  {len(decisions)} (traj, τ) rows")

    print("Computing cost-Pareto...")
    pareto = cost_pareto(decisions)
    pareto.to_csv(OUT_DIR / "matched_difficulty_pareto.csv", index=False)

    print("Computing oracle gap...")
    oracle = oracle_gap(decisions)
    oracle.to_csv(OUT_DIR / "oracle_gap.csv", index=False)

    print("Computing difficulty strata...")
    strata = difficulty_strata(decisions, traj_df)
    strata.to_csv(OUT_DIR / "matched_difficulty_strata.csv", index=False)

    render_summary(pareto, oracle, strata)

    print("\n" + "=" * 78)
    print("✅ Wrote:")
    print(f"   {OUT_DIR / 'matched_difficulty_pareto.csv'}")
    print(f"   {OUT_DIR / 'oracle_gap.csv'}")
    print(f"   {OUT_DIR / 'matched_difficulty_strata.csv'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
