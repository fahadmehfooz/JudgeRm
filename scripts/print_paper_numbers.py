"""Print every paper-table-locked number from RESULTS.md in one shot.

Pulls from the actual CSVs, JSONs, and parquets in `experiments/` and
`data/raw/`. Use this as a single sanity-check before pasting numbers
into the LaTeX draft.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data/raw"


def hr(title: str, char: str = "=") -> None:
    print()
    print(char * 78)
    print(title)
    print(char * 78)


def fmt_num(x, fmt=".4f"):
    return f"{x:{fmt}}" if x is not None and not (isinstance(x, float) and np.isnan(x)) else "—"


def main() -> int:
    hr("JudgeRM — paper numbers digest (regenerated from disk)")

    # --- PRM AUC table ---
    hr("PRM AUC comparison (5-seed val AUC mean ± std)")
    rows = [("Method", "AUC mean ± std", "Path")]
    # LR
    ms = json.loads((EXP / "multi_seed_neural_prm_summary.json").read_text())
    rows.append(("LR + isotonic",
                 f"{ms['lr_auc_mean']:.4f} ± {ms['lr_auc_std']:.4f}",
                 "multi_seed_neural_prm_summary.json"))
    rows.append(("MiniLM (frozen) + MLP",
                 f"{ms['neural_auc_mean']:.4f} ± {ms['neural_auc_std']:.4f}",
                 "multi_seed_neural_prm_summary.json"))
    # MC-supervised
    mc = pd.read_csv(EXP / "hidden_state_prm_5seed.csv")
    mc_a = pd.to_numeric(mc["best_val_auc"], errors="coerce").dropna()
    rows.append(("Hidden-state PRM (MC supervision)",
                 f"{mc_a.mean():.4f} ± {mc_a.std():.4f}",
                 "hidden_state_prm_5seed.csv"))
    # Ensemble-supervised
    ens = pd.read_csv(EXP / "hidden_state_prm_ensemble_5seed.csv")
    en_a = pd.to_numeric(ens["best_val_auc"], errors="coerce").dropna()
    rows.append(("Hidden-state PRM (ensemble supervision)",
                 f"{en_a.mean():.4f} ± {en_a.std():.4f}",
                 "hidden_state_prm_ensemble_5seed.csv"))
    for r in rows:
        print(f"  {r[0]:<40s}  {r[1]:<20s}  {r[2]}")

    # --- Calibration ---
    if (EXP / "calibration_ece.csv").exists():
        hr("Calibration (val ECE, n≈16,500 step rows)")
        cal = pd.read_csv(EXP / "calibration_ece.csv")
        for _, r in cal.iterrows():
            print(f"  {r['variant']:<40s}  ECE = {r['ECE']:.4f}  (n={int(r['n'])})")

    # --- Controller threshold sweep (LR + HS PRM) ---
    hr("Controller cost-Pareto (full GSM8K 4,597 — optimistic accuracy)")
    lr_sweep = pd.read_csv(EXP / "matched_difficulty_pareto.csv")
    hs_sweep = pd.read_csv(EXP / "matched_difficulty_pareto_hidden_state.csv")
    print("  τ      LR: stop / tokens_used / acc_opt          HS-PRM: stop / tokens_used / acc_opt")
    for tau in [0.70, 0.80, 0.85, 0.90, 0.95]:
        lr_r = lr_sweep[lr_sweep["tau"] == tau].iloc[0] if (lr_sweep["tau"] == tau).any() else None
        hs_r = hs_sweep[hs_sweep["tau"] == tau].iloc[0] if (hs_sweep["tau"] == tau).any() else None
        lr_str = f"{int(lr_r['n_stopped']):>4} / {100*lr_r['frac_tokens_used_vs_full']:5.1f}% / {100*lr_r['acc_optimistic_reconstruct']:5.1f}%" if lr_r is not None else "—"
        hs_str = f"{int(hs_r['n_stopped']):>4} / {100*hs_r['frac_tokens_used_vs_full']:5.1f}% / {100*hs_r['acc_optimistic_reconstruct']:5.1f}%" if hs_r is not None else "—"
        print(f"  {tau:.2f}   {lr_str:<40s}  {hs_str}")

    # --- Bootstrap CIs ---
    if (EXP / "controller_bootstrap_ci.csv").exists():
        hr("Bootstrap 95% CI: HS-PRM − LR controller deltas (n=500 resamples)")
        bs = pd.read_csv(EXP / "controller_bootstrap_ci.csv")
        for _, r in bs.iterrows():
            print(f"  τ={r['tau']:.2f}  Δacc_real={100*r['delta_acc_real_mean']:+5.1f}pp [{100*r['delta_acc_real_ci_lo']:+.1f}, {100*r['delta_acc_real_ci_hi']:+.1f}]   "
                  f"Δtokens_saved={100*r['delta_tokens_saved_mean']:+5.1f}pp   Δfrac_stop={100*r['delta_frac_stopped_mean']:+5.1f}pp")

    # --- Cross-reasoner: K16 ---
    hr("K16 cross-reasoner: R1-1.5B PRM applied to bigger reasoners")
    for name, path in [("Qwen3-32B (n=580 final)", "cross_reasoner_hs_prm_v3.csv"),
                       ("GPT-OSS-120B (n=380)", "cross_reasoner_hs_prm_gptoss.csv")]:
        p = EXP / path
        if not p.exists(): continue
        df = pd.read_csv(p)
        print(f"  {name}:")
        for tau in [0.80, 0.85, 0.90, 0.95]:
            r = df[df["tau"] == tau]
            if len(r) == 0: continue
            r = r.iloc[0]
            print(f"    τ={tau:.2f}  stop {int(r['n_stopped'])}/{int(r['n_traj'])} "
                  f"({100*r['frac_stopped']:5.1f}%)  acc_stopped {100*r['acc_on_stopped']:5.1f}%  "
                  f"tokens_used {100*r['tokens_used_frac']:5.1f}%")

    # --- HumanEval cross-domain ---
    hr("R18 HumanEval cross-domain (HS-PRM × code-exec)")
    if (EXP / "humaneval_hs_prm_codeexec.csv").exists():
        he = pd.read_csv(EXP / "humaneval_hs_prm_codeexec.csv")
        for _, r in he.iterrows():
            print(f"  τ={r['tau']:.2f}  stop {int(r['n_stopped'])}/164  "
                  f"pass_stopped {100*r['pass_on_stopped']:5.1f}%  pass_unstopped {100*r['pass_on_unstopped']:5.1f}%  "
                  f"baseline {100*r['pass_full_set']:5.1f}%  lift {100*r['lift_on_stopped_vs_baseline']:+5.1f}pp")

    # --- Day-4 additions ---
    hr("Day-4 R17b ensemble PRM controller (post-recalibration)")
    if (EXP / "threshold_sweep_ensemble_v2.csv").exists():
        v2 = pd.read_csv(EXP / "threshold_sweep_ensemble_v2.csv")
        for label, sub in v2.groupby("label"):
            print(f"  variant={label}")
            for _, r in sub.iterrows():
                print(f"    τ={r['tau']:.2f}  stop {int(r['n_stopped']):>4}  "
                      f"saved {100*r['tokens_saved_overall']:5.1f}%  "
                      f"acc_stopped {100*r['acc_on_stopped']:5.1f}%  "
                      f"acc_real46 {100*r['acc_realistic_46pct']:5.1f}%")

    hr("Day-4 R21 ensemble-size ablation")
    if (EXP / "ensemble_size_ablation_summary.csv").exists():
        es = pd.read_csv(EXP / "ensemble_size_ablation_summary.csv")
        for _, r in es.iterrows():
            print(f"  {r['label']:>22}  n_judges={int(r['n_judges'])}  "
                  f"AUC = {r['auc_mean']:.4f} ± {r['auc_std']:.4f}")

    hr("Day-4 R23 cross-reasoner on harder MATH-500 pool")
    if (EXP / "cross_reasoner_math500_hard.csv").exists():
        m5 = pd.read_csv(EXP / "cross_reasoner_math500_hard.csv")
        for head, sub in m5.groupby("head"):
            print(f"  head={head}")
            for _, r in sub.iterrows():
                ast = f"{100*r['acc_on_stopped']:5.1f}%" if not np.isnan(r['acc_on_stopped']) else "  n/a"
                print(f"    τ={r['tau']:.2f}  stop {int(r['n_stopped']):>3}/150  "
                      f"saved {100*r['tokens_saved_overall']:5.1f}%  "
                      f"acc_stopped {ast}  acc_real46 {100*r['acc_realistic_46pct']:5.1f}%")

    hr("Day-4 R19 Math-Shepherd baseline (T1)")
    if (EXP / "math_shepherd_baseline_summary.json").exists():
        ms = json.loads((EXP / "math_shepherd_baseline_summary.json").read_text())
        print(f"  Math-Shepherd-Mistral-7B AUC: {ms['auc_vs_traj_correct']:.4f}")
        print(f"  Brier: {ms['brier_vs_traj_correct']:.4f}")
        print(f"  n step rows: {ms['n_step_rows']}, n traj: {ms['n_val_traj']}")

    hr("Day-4 R20 ProcessBench (T3)")
    if (EXP / "processbench_summary.json").exists():
        pb = json.loads((EXP / "processbench_summary.json").read_text())
        for head_name, s in pb.items():
            print(f"  HEAD: {head_name}  avg F1 = {s['avg_f1_best_per_split']:.4f}")
            for split, v in s["per_split_best_tau"].items():
                print(f"    {split:>15}  τ={v['best_tau']:.2f}  F1={v['f1']:.3f}")

    hr("Day-4 R22 layer ablation (T6)")
    if (EXP / "layer_ablation.csv").exists():
        la = pd.read_csv(EXP / "layer_ablation.csv").sort_values("layer")
        for _, r in la.iterrows():
            print(f"  layer {int(r['layer']):>2}  AUC = {r['val_auc']:.4f}")

    hr("Day-4 R24 reconstruction recovery (T5)")
    if (EXP / "reconstruction_recovery_summary.json").exists():
        rr = json.loads((EXP / "reconstruction_recovery_summary.json").read_text())
        for v, s in rr.items():
            print(f"  {v}: recovery {100*s['recovery_rate']:5.1f}%  "
                  f"answered {100*s['answered_rate']:5.1f}%  "
                  f"tokens {s['mean_tokens']:.0f}")

    # --- Trajectory data inventory ---
    hr("Trajectory data on disk")
    for fn in sorted(DATA.glob("gsm8k_*.parquet")):
        try:
            df = pd.read_parquet(fn)
            n = len(df)
            print(f"  {fn.name:<55s}  {n:>6} rows")
        except Exception as e:
            print(f"  {fn.name}: <error: {e}>")

    hr("END", "-")
    return 0


if __name__ == "__main__":
    sys.exit(main())
