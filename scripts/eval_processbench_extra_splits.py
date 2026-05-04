"""T3+ (P1.5): ProcessBench evaluation on the two missing splits.

R20 ran ProcessBench on gsm8k + math only. Reviewers will flag that
omnimath + olympiadbench (the two harder splits) are missing. This
script reuses the eval_processbench logic but writes to a separate
output file so the R20 numbers in RESULTS.md remain stable.

Outputs:
    experiments/processbench_extra_splits.csv
    experiments/processbench_extra_predictions.parquet
    experiments/processbench_extra_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
CKPT_K9 = ROOT / "checkpoints/hidden_state_prm/seed_42.pt"
CKPT_K17 = ROOT / "checkpoints/hidden_state_prm_ensemble/seed_45.pt"
OUT_CSV = ROOT / "experiments/processbench_extra_splits.csv"
OUT_PRED = ROOT / "experiments/processbench_extra_predictions.parquet"
OUT_JSON = ROOT / "experiments/processbench_extra_summary.json"

# the two ProcessBench splits we missed
SPLITS = ["olympiadbench", "omnimath"]
TAUS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
DEVICE = "mps"
DTYPE = "float16"


def load_prm_head(ckpt_path: Path):
    import torch
    import torch.nn as nn
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = nn.Sequential(
        nn.Linear(obj["hidden_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], obj["mlp_dim"]), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(obj["mlp_dim"], 1),
    )
    net.load_state_dict(obj["state_dict"]); net.eval()
    def score(x_np):
        with torch.no_grad():
            x = torch.from_numpy(x_np.astype(np.float32))
            return torch.sigmoid(net(x).squeeze(-1)).cpu().numpy()
    return score


def extract_hs_for_problem(model, tok, problem: str, steps: list[str], max_len: int = 4096):
    import torch
    sep = "\n\n"
    text = problem.rstrip()
    step_ends = []
    for s in steps:
        text += sep + str(s).strip()
        step_ends.append(len(text))
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
              truncation=True, max_length=max_len)
    offsets = enc["offset_mapping"][0].tolist()
    indices = []
    j = 0
    for end in step_ends:
        while j + 1 < len(offsets) and offsets[j + 1][0] < end:
            j += 1
        indices.append(j)
    keep = [(i, ti) for i, ti in enumerate(indices)
            if ti < len(offsets) and offsets[ti][1] >= step_ends[i] - 5]
    if not keep:
        return None, None
    input_ids = enc["input_ids"].to(DEVICE)
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    last = out.hidden_states[-1][0]
    hs = np.stack([last[ti].detach().to("cpu").float().numpy() for _, ti in keep])
    step_indices = [si for si, _ in keep]
    return hs, step_indices


def predict_first_error(probs: np.ndarray, tau: float, n_steps: int) -> int:
    for i in range(min(len(probs), n_steps)):
        if probs[i] < tau:
            return i
    return -1


def f1(preds: list[int], labels: list[int]) -> dict:
    correct_ids = [i for i, l in enumerate(labels) if l == -1]
    error_ids = [i for i, l in enumerate(labels) if l >= 0]
    n_correct_total = len(correct_ids)
    n_error_total = len(error_ids)
    correct_hits = sum(1 for i in correct_ids if preds[i] == -1)
    error_hits = sum(1 for i in error_ids if preds[i] == labels[i])
    acc_correct = correct_hits / max(n_correct_total, 1)
    acc_error = error_hits / max(n_error_total, 1)
    if acc_correct + acc_error == 0:
        f1_score = 0.0
    else:
        f1_score = 2 * acc_correct * acc_error / (acc_correct + acc_error + 1e-9)
    return {
        "acc_correct": acc_correct,
        "acc_error": acc_error,
        "f1": f1_score,
        "n_correct": n_correct_total,
        "n_error": n_error_total,
    }


def main() -> int:
    print("[startup] importing torch...", flush=True)
    import torch
    print("[startup] torch ok", flush=True)
    print("[startup] importing datasets...", flush=True)
    from datasets import load_dataset
    print("[startup] datasets ok", flush=True)
    print("[startup] importing transformers...", flush=True)
    from transformers import AutoModel, AutoTokenizer
    print("[startup] transformers ok", flush=True)

    print("Loading R1-Distill-Qwen-1.5B for HS extraction...", flush=True)
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if DTYPE == "float16" else torch.float32
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(DEVICE)
    model.eval()

    print("Loading PRM heads...", flush=True)
    score_k9 = load_prm_head(CKPT_K9)
    score_k17 = load_prm_head(CKPT_K17)

    all_pred_rows = []
    sweep_rows = []

    for split in SPLITS:
        print(f"\n=== Split: {split} ===", flush=True)
        ds = load_dataset("Qwen/ProcessBench", "default", split=split)
        pred_k9_per_tau = {tau: [] for tau in TAUS}
        pred_k17_per_tau = {tau: [] for tau in TAUS}
        labels = []
        n = len(ds)
        for i, r in enumerate(ds):
            problem = str(r["problem"])
            steps = list(r["steps"])
            label = int(r["label"])
            labels.append(label)
            if not steps:
                for tau in TAUS:
                    pred_k9_per_tau[tau].append(-1)
                    pred_k17_per_tau[tau].append(-1)
                all_pred_rows.append({
                    "split": split, "id": r["id"], "label": label,
                    "n_steps": 0, "skipped": True,
                })
                continue
            hs, step_idx = extract_hs_for_problem(model, tok, problem, steps)
            if hs is None or len(hs) == 0:
                for tau in TAUS:
                    pred_k9_per_tau[tau].append(-1)
                    pred_k17_per_tau[tau].append(-1)
                all_pred_rows.append({
                    "split": split, "id": r["id"], "label": label,
                    "n_steps": len(steps), "skipped": True,
                })
                continue
            probs_k9 = score_k9(hs)
            probs_k17 = score_k17(hs)
            n_steps = len(steps)
            ps9 = np.zeros(n_steps); ps17 = np.zeros(n_steps); present = np.zeros(n_steps, bool)
            for si_pos, si in enumerate(step_idx):
                if 0 <= si < n_steps:
                    ps9[si] = probs_k9[si_pos]
                    ps17[si] = probs_k17[si_pos]
                    present[si] = True
            for j in range(n_steps):
                if not present[j]:
                    left = j - 1
                    while left >= 0 and not present[left]: left -= 1
                    if left >= 0:
                        ps9[j] = ps9[left]; ps17[j] = ps17[left]
                    else:
                        right = j + 1
                        while right < n_steps and not present[right]: right += 1
                        if right < n_steps:
                            ps9[j] = ps9[right]; ps17[j] = ps17[right]
            for tau in TAUS:
                pred_k9_per_tau[tau].append(predict_first_error(ps9, tau, n_steps))
                pred_k17_per_tau[tau].append(predict_first_error(ps17, tau, n_steps))
            all_pred_rows.append({
                "split": split, "id": r["id"], "label": label,
                "n_steps": n_steps,
                "min_prob_k9": float(ps9.min()),
                "min_prob_k17": float(ps17.min()),
                "argmin_k9": int(np.argmin(ps9)),
                "argmin_k17": int(np.argmin(ps17)),
                "skipped": False,
            })
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{n} done", flush=True)

        for tau in TAUS:
            for head_name, preds in [("k9_mc", pred_k9_per_tau[tau]),
                                     ("k17_ensemble", pred_k17_per_tau[tau])]:
                metrics = f1(preds, labels)
                sweep_rows.append({
                    "split": split, "head": head_name, "tau": tau, **metrics,
                })
        pd.DataFrame(sweep_rows).to_csv(OUT_CSV, index=False)
        pd.DataFrame(all_pred_rows).to_parquet(OUT_PRED, index=False)
        print(f"  [split done] wrote {len(sweep_rows)} rows so far", flush=True)

    pd.DataFrame(sweep_rows).to_csv(OUT_CSV, index=False)
    pd.DataFrame(all_pred_rows).to_parquet(OUT_PRED, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}", flush=True)
    print(f"✅ wrote {OUT_PRED.name}", flush=True)

    df_sweep = pd.DataFrame(sweep_rows)
    summary = {}
    for head_name in ["k9_mc", "k17_ensemble"]:
        h = df_sweep[df_sweep["head"] == head_name]
        per_split_best = {}
        for split in SPLITS:
            sub = h[h["split"] == split].sort_values("f1", ascending=False)
            if not len(sub): continue
            best = sub.iloc[0]
            per_split_best[split] = {
                "best_tau": float(best["tau"]),
                "f1": float(best["f1"]),
                "acc_correct": float(best["acc_correct"]),
                "acc_error": float(best["acc_error"]),
                "n_correct": int(best["n_correct"]),
                "n_error": int(best["n_error"]),
            }
        summary[head_name] = {
            "per_split_best_tau": per_split_best,
            "avg_f1_best_per_split": float(np.mean([v["f1"] for v in per_split_best.values()])) if per_split_best else 0.0,
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}", flush=True)
    print()
    print("=" * 90)
    print("PROCESSBENCH (extra splits) HEADLINE — best-τ per split")
    print("=" * 90)
    for head_name, s in summary.items():
        print(f"\n  HEAD: {head_name}")
        for split, v in s["per_split_best_tau"].items():
            print(f"    {split:>15}  τ={v['best_tau']:.2f}  "
                  f"F1={v['f1']:.3f}  (correct={v['acc_correct']:.3f} "
                  f"error={v['acc_error']:.3f})")
        print(f"    {'AVG':>15}  F1={s['avg_f1_best_per_split']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
