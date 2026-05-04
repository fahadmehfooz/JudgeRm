"""F1 step 2: After hidden states are extracted on Mistral trajectories,
score K9 + Math-Shepherd on the 500 Mistral val subset and compare AUCs.

Prerequisite: scripts/extract_hs_mistral_for_reciprocal.py must have been run.
Also requires the existing Math-Shepherd checkpoint at /private/tmp/math_shepherd_prm.

Outputs:
    experiments/reciprocal_math_shepherd_baseline.csv     (per-step rows)
    experiments/reciprocal_math_shepherd_summary.json     (point + bootstrap CI)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/d4k_mistral_reasoning.parquet"
HS_NPY = ROOT / "data/raw/hidden_states_mistral_via_r1_1.5b.npy"
HS_IDX = ROOT / "data/raw/hidden_states_mistral_via_r1_1.5b_index.parquet"
K9_DIR = ROOT / "checkpoints/hidden_state_prm"
MS_PATH = "/private/tmp/math_shepherd_prm"
OUT_CSV = ROOT / "experiments/reciprocal_math_shepherd_baseline.csv"
OUT_JSON = ROOT / "experiments/reciprocal_math_shepherd_summary.json"

N_BOOT = 500
SEED = 42


def auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2: return float("nan")
    return float(roc_auc_score(y_true, y_score))


def gold_match(pred, gold) -> bool:
    from judgerm.step_labels_mc import answers_match
    return answers_match(str(pred).strip(), str(gold).strip())


def score_k9_on_mistral(traj: pd.DataFrame) -> pd.DataFrame:
    """Score K9 head (5 seeds, mean) on Mistral trajectories."""
    import torch, torch.nn as nn

    print("Loading Mistral hidden states...", flush=True)
    hs = np.load(HS_NPY)
    idx = pd.read_parquet(HS_IDX)
    print(f"  hs shape: {hs.shape}", flush=True)

    seeds = [42, 43, 44, 45, 46]
    preds_per_seed = {}
    for seed in seeds:
        ckpt = K9_DIR / f"seed_{seed}.pt"
        if not ckpt.exists():
            print(f"  SKIP seed {seed}", flush=True)
            continue
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = nn.Sequential(
            nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(obj["mlp_dim"], 1),
        )
        net.load_state_dict(obj["state_dict"]); net.eval()
        with torch.no_grad():
            x = torch.from_numpy(hs.astype(np.float32))
            preds_per_seed[seed] = torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
        print(f"  K9 seed {seed} mean(p)={preds_per_seed[seed].mean():.3f}", flush=True)

    out = idx.copy()
    for s, p in preds_per_seed.items():
        out[f"k9_p_correct_seed_{s}"] = p
    if preds_per_seed:
        out["k9_p_correct_mean"] = np.mean(list(preds_per_seed.values()), axis=0)
    return out


def score_math_shepherd_on_mistral(traj: pd.DataFrame) -> pd.DataFrame:
    """Run Math-Shepherd on Mistral trajectories using its tagged-token recipe."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading Math-Shepherd from", MS_PATH, "...", flush=True)
    tok = AutoTokenizer.from_pretrained(MS_PATH)
    DTYPE = torch.float16
    model = AutoModelForCausalLM.from_pretrained(MS_PATH, torch_dtype=DTYPE).to("mps")
    model.eval()
    PLUS_ID = tok.encode("+", add_special_tokens=False)[-1]
    MINUS_ID = tok.encode("-", add_special_tokens=False)[-1]
    STEP_TAG = "ки"
    rows = []
    print(f"Scoring {len(traj)} Mistral trajectories...", flush=True)
    for ti, t in traj.iterrows():
        steps = list(t["steps"]); problem = str(t["problem_text"])
        if not steps: continue
        text = f"{problem}\n"
        step_ends = []
        for s in steps:
            text += f"Step {len(step_ends)+1}: {str(s).strip()} {STEP_TAG}\n"
            step_ends.append(len(text))
        enc = tok(text, return_tensors="pt", truncation=True, max_length=4096).to("mps")
        with torch.no_grad():
            out = model(**enc)
        logits = out.logits[0]  # (seq, vocab)
        ids = enc["input_ids"][0].cpu().numpy()
        # find every position where the token is the step-tag
        step_tag_ids = tok.encode(STEP_TAG, add_special_tokens=False)
        last_tag_id = step_tag_ids[-1]
        for i, tid in enumerate(ids):
            if tid == last_tag_id:
                # softmax over plus/minus at this position
                pl = float(logits[i - 1, PLUS_ID])
                mi = float(logits[i - 1, MINUS_ID])
                p_plus = 1.0 / (1.0 + np.exp(mi - pl))
                # find which step boundary this corresponds to (by char position)
                # Hard: just record probabilities in order; assume tags appear in step order.
                rows.append({
                    "problem_id": str(t["problem_id"]),
                    "trajectory_id": int(t["trajectory_id"]),
                    "ms_p_plus": p_plus,
                })
        # incremental save not needed; this is already on-the-fly
        if (ti + 1) % 25 == 0:
            print(f"  MS {ti+1}/{len(traj)} done", flush=True)

    df = pd.DataFrame(rows)
    # Now we need to map MS scores back to step_ids. Since tags appear in
    # step order, group by (pid, tid) and assign step_id = 0..n-1.
    df["step_id"] = df.groupby(["problem_id", "trajectory_id"]).cumcount()
    return df


def main() -> int:
    if not HS_NPY.exists():
        print(f"ERROR: {HS_NPY} missing. Run extract_hs_mistral_for_reciprocal.py first.",
              flush=True)
        return 1

    print("Loading Mistral trajectories...", flush=True)
    traj = pd.read_parquet(TRAJ)
    traj["correct"] = traj.apply(
        lambda r: int(gold_match(r.get("final_answer", ""), r["gold_answer"])), axis=1
    )
    print(f"  {len(traj)} traj, baseline pass@1 = {100*traj['correct'].mean():.1f}%",
          flush=True)
    traj_corr = {
        (str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
        for _, r in traj.iterrows()
    }

    # K9 scoring (uses already-saved hidden states)
    k9_df = score_k9_on_mistral(traj)
    # MS scoring
    ms_df = score_math_shepherd_on_mistral(traj)
    print(f"  MS rows: {len(ms_df)}", flush=True)

    # Merge
    merged = k9_df.merge(ms_df, on=["problem_id", "trajectory_id", "step_id"],
                         how="inner")
    merged["traj_correct"] = merged.apply(
        lambda r: traj_corr.get((str(r["problem_id"]), int(r["trajectory_id"])), 0),
        axis=1
    )
    merged.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}, shape={merged.shape}", flush=True)

    y = merged["traj_correct"].values
    point = {
        "k9_mean": auc(y, merged["k9_p_correct_mean"].values),
        "math_shepherd": auc(y, merged["ms_p_plus"].values),
    }
    print("\n=== POINT-ESTIMATE step-level AUC vs traj_correct (Mistral val) ===",
          flush=True)
    for k, a in point.items():
        print(f"  {k:>20}: {a:.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    n = len(merged)
    boot = []
    for b in range(N_BOOT):
        idxs = rng.integers(0, n, size=n)
        yb = y[idxs]
        boot.append({
            "boot": b,
            "auc_k9": auc(yb, merged["k9_p_correct_mean"].values[idxs]),
            "auc_ms": auc(yb, merged["ms_p_plus"].values[idxs]),
        })
    bdf = pd.DataFrame(boot)
    summary = {
        "n_step_rows": int(n),
        "n_boot": N_BOOT,
        "point": point,
        "bootstrap": {
            "k9": {
                "mean": float(bdf["auc_k9"].mean()),
                "ci95_lo": float(np.percentile(bdf["auc_k9"], 2.5)),
                "ci95_hi": float(np.percentile(bdf["auc_k9"], 97.5)),
            },
            "ms": {
                "mean": float(bdf["auc_ms"].mean()),
                "ci95_lo": float(np.percentile(bdf["auc_ms"], 2.5)),
                "ci95_hi": float(np.percentile(bdf["auc_ms"], 97.5)),
            },
            "delta_k9_minus_ms": {
                "mean": float((bdf["auc_k9"] - bdf["auc_ms"]).mean()),
                "ci95_lo": float(np.percentile(bdf["auc_k9"] - bdf["auc_ms"], 2.5)),
                "ci95_hi": float(np.percentile(bdf["auc_k9"] - bdf["auc_ms"], 97.5)),
            },
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n✅ wrote {OUT_JSON.name}", flush=True)

    print("\n" + "=" * 80)
    print("RECIPROCAL MATH-SHEPHERD ON MISTRAL VAL (n_step_rows=", n, ")")
    print("=" * 80)
    s = summary["bootstrap"]
    print(f"  K9 (R1-1.5B head, 5-seed mean): {s['k9']['mean']:.4f} "
          f"[{s['k9']['ci95_lo']:.4f}, {s['k9']['ci95_hi']:.4f}]")
    print(f"  Math-Shepherd-Mistral-7B:        {s['ms']['mean']:.4f} "
          f"[{s['ms']['ci95_lo']:.4f}, {s['ms']['ci95_hi']:.4f}]")
    print(f"  Δ (K9 - MS):                     {s['delta_k9_minus_ms']['mean']:+.4f} "
          f"[{s['delta_k9_minus_ms']['ci95_lo']:+.4f}, "
          f"{s['delta_k9_minus_ms']['ci95_hi']:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
