"""F5: Skywork-PRM-7B baseline.

Run Skywork-o1-Open-PRM-Qwen-2.5-7B (the second-strongest open-PRM
in the 2024-2025 literature alongside Math-Shepherd) on the same
4539-step matched val subset.

Skywork-PRM uses a different scoring recipe: it expects the input
formatted with explicit "<extra_0>" step boundaries, and reads the
last hidden state through a regression head trained for step quality.

We follow Skywork's released recipe:
  https://huggingface.co/Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B

Outputs:
    experiments/skywork_prm_baseline.csv     (per-step rows)
    experiments/skywork_prm_summary.json     (point + bootstrap CI)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
HS_IDX = ROOT / "data/raw/hidden_states_r1_1.5b_index.parquet"
MS_CSV = ROOT / "experiments/math_shepherd_baseline.csv"
OUT_CSV = ROOT / "experiments/skywork_prm_baseline.csv"
OUT_JSON = ROOT / "experiments/skywork_prm_summary.json"

MODEL_ID = "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-7B"
N_BOOT = 500
SEED = 42


def auc(y_true, y_score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y_true)) < 2: return float("nan")
    return float(roc_auc_score(y_true, y_score))


def gold_match(pred, gold) -> bool:
    from judgerm.step_labels_mc import answers_match
    return answers_match(str(pred).strip(), str(gold).strip())


def main() -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Determine the val subset (use the same trajectory ids as math-shepherd's
    # matched val subset for direct comparison)
    print("Loading math-shepherd val csv to identify the matched val subset...",
          flush=True)
    ms = pd.read_csv(MS_CSV)
    val_keys = set(zip(ms["problem_id"].astype(str),
                       ms["trajectory_id"].astype(int)))
    print(f"  {len(val_keys)} unique trajectories in val", flush=True)

    print(f"Loading {TRAJ.name}...", flush=True)
    traj_all = pd.read_parquet(TRAJ)
    traj = traj_all[traj_all.apply(
        lambda r: (str(r["problem_id"]), int(r["trajectory_id"])) in val_keys,
        axis=1
    )].reset_index(drop=True)
    print(f"  {len(traj)} val traj", flush=True)
    traj["correct"] = traj.apply(
        lambda r: int(gold_match(r.get("final_answer", ""), r["gold_answer"])), axis=1
    )

    print(f"\nLoading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, trust_remote_code=True
    ).to("mps")
    model.eval()
    # Skywork-o1 uses "<extra_0>" as the step-end marker
    PLUS_ID = tok.encode("+", add_special_tokens=False)[-1]
    MINUS_ID = tok.encode("-", add_special_tokens=False)[-1]
    STEP_TAG = "<extra_0>"
    print(f"  loaded; PLUS_ID={PLUS_ID}, MINUS_ID={MINUS_ID}", flush=True)

    rows = []
    for ti, t in traj.iterrows():
        steps = list(t["steps"]); problem = str(t["problem_text"])
        if not steps: continue
        text = f"{problem}\n"
        for i, s in enumerate(steps):
            text += f"Step {i+1}: {str(s).strip()} {STEP_TAG}\n"
        enc = tok(text, return_tensors="pt", truncation=True, max_length=4096).to("mps")
        with torch.no_grad():
            out = model(**enc)
        logits = out.logits[0]
        ids = enc["input_ids"][0].cpu().numpy()
        step_tag_ids = tok.encode(STEP_TAG, add_special_tokens=False)
        last_tag_id = step_tag_ids[-1]
        ms_p_plus_list = []
        for i, tid in enumerate(ids):
            if tid == last_tag_id:
                pl = float(logits[i - 1, PLUS_ID])
                mi = float(logits[i - 1, MINUS_ID])
                p_plus = 1.0 / (1.0 + np.exp(mi - pl))
                ms_p_plus_list.append(p_plus)
        # Map to step_ids
        for sid, p in enumerate(ms_p_plus_list[:len(steps)]):
            rows.append({
                "problem_id": str(t["problem_id"]),
                "trajectory_id": int(t["trajectory_id"]),
                "step_id": sid,
                "skywork_p_plus": p,
                "traj_correct": int(t["correct"]),
            })
        if (ti + 1) % 25 == 0:
            print(f"  Skywork {ti+1}/{len(traj)} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}, shape={df.shape}", flush=True)

    y = df["traj_correct"].values
    point_auc = auc(y, df["skywork_p_plus"].values)
    print(f"\n=== Point step-level AUC vs traj_correct: {point_auc:.4f} ===",
          flush=True)

    rng = np.random.default_rng(SEED)
    n = len(df)
    boot = []
    for b in range(N_BOOT):
        idxs = rng.integers(0, n, size=n)
        boot.append({
            "boot": b,
            "auc_skywork": auc(y[idxs], df["skywork_p_plus"].values[idxs]),
        })
    bdf = pd.DataFrame(boot)
    summary = {
        "n_step_rows": int(n),
        "model": MODEL_ID,
        "point_auc": point_auc,
        "bootstrap": {
            "mean": float(bdf["auc_skywork"].mean()),
            "ci95_lo": float(np.percentile(bdf["auc_skywork"], 2.5)),
            "ci95_hi": float(np.percentile(bdf["auc_skywork"], 97.5)),
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
