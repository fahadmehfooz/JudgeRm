"""F3: Bootstrap CIs on cross-reasoner + HumanEval headline numbers.

Re-scores Qwen3-32B (n=580), GPT-OSS-120B (n=380), and HumanEval (n=164)
trajectories with the K9 head to recover per-trajectory rows, then
bootstrap-resamples 500 times for 95% CIs at each tau.

Outputs:
    experiments/bootstrap_cross_reasoner_humaneval_pertraj.csv
    experiments/bootstrap_cross_reasoner_humaneval.csv     (per-boot rows)
    experiments/bootstrap_cross_reasoner_humaneval.json    (CI summary)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"

DATASETS = [
    {
        "name": "Qwen3-32B",
        "traj":  ROOT / "data/raw/gsm8k_qwen3_32b.parquet",
        "hs":    ROOT / "data/raw/hidden_states_qwen3_32b_via_r1_1.5b.npy",
        "idx":   ROOT / "data/raw/hidden_states_qwen3_32b_via_r1_1.5b_index.parquet",
        "correct_via": "answer_match",
        "taus":  [0.80, 0.85, 0.90, 0.95],
    },
    {
        "name": "GPT-OSS-120B",
        "traj":  ROOT / "data/raw/gsm8k_gptoss120b.parquet",
        "hs":    ROOT / "data/raw/hidden_states_gptoss120b_via_r1_1.5b.npy",
        "idx":   ROOT / "data/raw/hidden_states_gptoss120b_via_r1_1.5b_index.parquet",
        "correct_via": "answer_match",
        "taus":  [0.70, 0.75, 0.80, 0.85],
    },
    {
        "name": "HumanEval",
        "traj":  ROOT / "data/raw/humaneval_r1.parquet",
        "hs":    ROOT / "data/raw/hidden_states_humaneval_via_r1_1.5b.npy",
        "idx":   ROOT / "data/raw/hidden_states_humaneval_via_r1_1.5b_index.parquet",
        "correct_via": "humaneval_codeexec",
        "taus":  [0.70, 0.75, 0.80, 0.85],
    },
]
STABILITY = 2
N_BOOT = 500
SEED = 42

OUT_PER_TRAJ = ROOT / "experiments/bootstrap_cross_reasoner_humaneval_pertraj.csv"
OUT_BOOT = ROOT / "experiments/bootstrap_cross_reasoner_humaneval.csv"
OUT_JSON = ROOT / "experiments/bootstrap_cross_reasoner_humaneval.json"
HUMANEVAL_CODEEXEC_CSV = ROOT / "experiments/humaneval_codeexec.csv"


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
            return torch.sigmoid(net(torch.from_numpy(x.astype(np.float32))).squeeze(-1)).numpy()
    return score


def gold_match(pred, gold) -> bool:
    from judgerm.step_labels_mc import answers_match
    return answers_match(str(pred).strip(), str(gold).strip())


def humaneval_correct_map() -> dict:
    """Returns {(problem_id, traj_id): pass_bool} from R10's code-exec CSV."""
    df = pd.read_csv(HUMANEVAL_CODEEXEC_CSV)
    print(f"  HumanEval codeexec csv shape: {df.shape}, cols: {df.columns.tolist()}", flush=True)
    print(df.head(2).to_string(), flush=True)
    if "passed" in df.columns and "problem_id" in df.columns:
        out = {}
        for _, r in df.iterrows():
            tid = int(r.get("trajectory_id", 0))
            out[(str(r["problem_id"]), tid)] = bool(r["passed"])
        return out
    return {}


def per_traj_rows(ds: dict, score_fn) -> pd.DataFrame:
    print(f"\n=== {ds['name']} ===", flush=True)
    traj = pd.read_parquet(ds["traj"])
    if ds["correct_via"] == "humaneval_codeexec":
        cm = humaneval_correct_map()
        traj["correct"] = traj.apply(
            lambda r: int(cm.get((str(r["problem_id"]), int(r["trajectory_id"])), False)), axis=1
        )
        baseline = traj["correct"].mean()
    else:
        traj["correct"] = traj.apply(
            lambda r: int(gold_match(r.get("final_answer", ""), r["gold_answer"])), axis=1
        )
        baseline = traj["correct"].mean()
    print(f"  {len(traj)} traj, baseline pass@1 = {100*baseline:.1f}%", flush=True)

    hs = np.load(ds["hs"])
    idx = pd.read_parquet(ds["idx"])
    print(f"  {len(idx)} step rows, hidden_dim={hs.shape[1]}", flush=True)

    by_traj = {}
    for r in idx.itertuples():
        by_traj.setdefault((str(r.problem_id), int(r.trajectory_id)),
                           []).append((int(r.step_id), int(r.row_idx)))
    for k in by_traj: by_traj[k].sort()

    rows = []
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
        for tau in ds["taus"]:
            stop = n
            for i in range(n):
                w = ps[i:i + STABILITY]
                if len(w) < STABILITY: continue
                if (w >= tau).all():
                    stop = i + STABILITY; break
            stop = min(stop, n)
            stopped = stop < n
            tokens_before = int(cum[stop - 1]) if stop > 0 else 0
            rows.append({
                "dataset": ds["name"],
                "problem_id": pid, "trajectory_id": tid,
                "tau": tau, "n_steps": n,
                "total_chars": total,
                "tokens_charged": tokens_before if stopped else total,
                "stopped": stopped, "correct": int(t["correct"]),
            })
    return pd.DataFrame(rows)


def bootstrap(df: pd.DataFrame, name: str, taus: list[float]) -> tuple[list[dict], dict]:
    """Bootstrap (frac_stopped, acc_on_stopped, lift) at each tau."""
    rng = np.random.default_rng(SEED)
    rows = []
    summary = {}
    sub_all = df[df["dataset"] == name]
    keys_df = sub_all[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    n_traj = len(keys_df)
    print(f"\n  Bootstrapping {name} ({n_traj} traj, {N_BOOT} resamples)...", flush=True)
    for tau in taus:
        sub = sub_all[sub_all["tau"] == tau]
        rec = {(str(r["problem_id"]), int(r["trajectory_id"])): (bool(r["stopped"]), int(r["correct"]))
               for _, r in sub.iterrows()}
        baseline = sub["correct"].mean()
        accs = []; fracs = []; lifts = []
        for b in range(N_BOOT):
            idxs = rng.integers(0, n_traj, size=n_traj)
            n_stop = 0; n_correct_stop = 0
            for i in idxs:
                key = (str(keys_df.iloc[i]["problem_id"]), int(keys_df.iloc[i]["trajectory_id"]))
                if key in rec:
                    s, c = rec[key]
                    if s:
                        n_stop += 1
                        if c: n_correct_stop += 1
            acc_stop = n_correct_stop / n_stop if n_stop else float("nan")
            fracs.append(n_stop / n_traj)
            accs.append(acc_stop)
            if not np.isnan(acc_stop):
                lifts.append(acc_stop - baseline)
            rows.append({
                "dataset": name, "tau": tau, "boot": b,
                "frac_stopped": n_stop / n_traj,
                "acc_on_stopped": acc_stop,
                "lift_on_stopped": (acc_stop - baseline) if not np.isnan(acc_stop) else float("nan"),
            })
        summary[f"{name}_tau_{tau:.2f}"] = {
            "n_traj": n_traj,
            "baseline_acc": float(baseline),
            "frac_stopped_mean": float(np.mean(fracs)),
            "frac_stopped_ci95": [float(np.percentile(fracs, 2.5)), float(np.percentile(fracs, 97.5))],
            "acc_on_stopped_mean": float(np.nanmean(accs)),
            "acc_on_stopped_ci95": [float(np.nanpercentile(accs, 2.5)), float(np.nanpercentile(accs, 97.5))],
            "lift_on_stopped_mean": float(np.mean(lifts)) if lifts else float("nan"),
            "lift_on_stopped_ci95": [float(np.percentile(lifts, 2.5)), float(np.percentile(lifts, 97.5))] if lifts else [float("nan"), float("nan")],
        }
    return rows, summary


def main() -> int:
    score_fn = load_head(CKPT)
    all_per_traj = []
    for ds in DATASETS:
        try:
            df = per_traj_rows(ds, score_fn)
            all_per_traj.append(df)
        except Exception as e:
            print(f"  ERROR on {ds['name']}: {e}", flush=True)
    df_per_traj = pd.concat(all_per_traj, ignore_index=True)
    df_per_traj.to_csv(OUT_PER_TRAJ, index=False)
    print(f"\n✅ wrote {OUT_PER_TRAJ.name}", flush=True)

    all_boot = []
    summary = {}
    for ds in DATASETS:
        rows, s = bootstrap(df_per_traj, ds["name"], ds["taus"])
        all_boot.extend(rows)
        summary.update(s)
    pd.DataFrame(all_boot).to_csv(OUT_BOOT, index=False)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_BOOT.name}", flush=True)
    print(f"✅ wrote {OUT_JSON.name}", flush=True)

    print()
    print("=" * 90)
    print("BOOTSTRAP CIs SUMMARY")
    print("=" * 90)
    for key, v in summary.items():
        print(f"\n  {key}: baseline={100*v['baseline_acc']:.1f}%")
        print(f"    frac_stopped:  {100*v['frac_stopped_mean']:5.1f}%  "
              f"[{100*v['frac_stopped_ci95'][0]:5.1f}, {100*v['frac_stopped_ci95'][1]:5.1f}]")
        print(f"    acc_on_stopped:{100*v['acc_on_stopped_mean']:5.1f}%  "
              f"[{100*v['acc_on_stopped_ci95'][0]:5.1f}, {100*v['acc_on_stopped_ci95'][1]:5.1f}]")
        print(f"    lift_on_stopped:{100*v['lift_on_stopped_mean']:+5.1f}pp  "
              f"[{100*v['lift_on_stopped_ci95'][0]:+5.1f}, {100*v['lift_on_stopped_ci95'][1]:+5.1f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
