"""T6: Layer ablation for hidden-state PRM.

R1-Distill-Qwen-1.5B has 28 transformer layers. Extract last-token-of-step
hidden states from layers {6, 12, 18, 24, 28} on a 1000-traj subset of
GSM8K (saves ~80% time vs full 4597). Train an MLP head on each layer
(seed=42, 15 epochs). Plot AUC vs layer index.

Hypothesis: AUC monotonically increases with layer depth, peaking at the
last layer. If not, the deviation is itself a finding.

Outputs:
    data/raw/_t6_layers/hs_layer_{6,12,18,24,28}.npy
    data/raw/_t6_layers/hs_layer_index.parquet  (shared across layers)
    experiments/layer_ablation.csv
    paper/figs/fig_layer_ablation.pdf
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
OUT_DIR = ROOT / "data/raw/_t6_layers"
OUT_DIR.mkdir(exist_ok=True, parents=True)
CKPT_DIR = ROOT / "checkpoints/_t6_layers"
CKPT_DIR.mkdir(exist_ok=True, parents=True)
OUT_CSV = ROOT / "experiments/layer_ablation.csv"

LAYERS = [6, 12, 18, 24, 28]
N_TRAJ = 300
DEVICE = "mps"
DTYPE = "float16"
SEED = 42


def extract_multi_layer(traj_df: pd.DataFrame):
    """Run R1-1.5B once per traj, save per-layer hidden states."""
    print("  importing torch / transformers...", flush=True)
    import torch
    from transformers import AutoModel, AutoTokenizer
    from judgerm.hidden_state_prm import _build_full_text, _token_indices_for_steps
    print(f"  loading R1-1.5B tokenizer...", flush=True)
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    print(f"  loading R1-1.5B model on {DEVICE}...", flush=True)
    dtype = torch.float16 if DTYPE == "float16" else torch.float32
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(DEVICE)
    model.eval()
    n_layers_total = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    print(f"  model has {n_layers_total} layers, hidden_dim={hidden_dim}", flush=True)

    per_layer_buf = {l: [] for l in LAYERS}
    index_rows = []
    t0 = time.time()

    for ti, t in traj_df.iterrows():
        steps = list(t["steps"])
        if not steps: continue
        problem = str(t["problem_text"])
        full_text, step_ends = _build_full_text(problem, steps)
        enc = tok(full_text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=4096)
        offsets = enc["offset_mapping"][0].tolist()
        step_idx_tokens = _token_indices_for_steps(offsets, step_ends)
        keep = [(i, ti2) for i, ti2 in enumerate(step_idx_tokens)
                if ti2 < len(offsets) and offsets[ti2][1] >= step_ends[i] - 5]
        if not keep: continue
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            out = model(input_ids, output_hidden_states=True, use_cache=False)
        # out.hidden_states is tuple of (n_layers+1) tensors; index 0 is embedding,
        # index L is output of layer L (1-indexed). So layer L → out.hidden_states[L].
        for L in LAYERS:
            layer_h = out.hidden_states[L][0]  # (seq, hidden_dim)
            for sid, ti_tok in keep:
                vec = layer_h[ti_tok].detach().to("cpu").float().numpy()
                per_layer_buf[L].append(vec.astype(np.float16))
        for sid, ti_tok in keep:
            index_rows.append({
                "problem_id": str(t["problem_id"]),
                "trajectory_id": int(t["trajectory_id"]),
                "step_id": int(sid),
                "row_idx": len(index_rows),
            })
        if (ti + 1) % 10 == 0:
            rate = (ti + 1) / (time.time() - t0) * 60
            print(f"  extract {ti+1}/{len(traj_df)} ({rate:.0f}/min)", flush=True)

    # Save
    idx_df = pd.DataFrame(index_rows)
    idx_df.to_parquet(OUT_DIR / "hs_layer_index.parquet", index=False)
    for L, buf in per_layer_buf.items():
        arr = np.stack(buf)
        np.save(OUT_DIR / f"hs_layer_{L}.npy", arr)
        print(f"  saved hs_layer_{L}.npy: {arr.shape}")
    return idx_df


def train_one_layer(layer: int, idx_df: pd.DataFrame) -> float:
    """Train HS-PRM head on one layer's features. Returns val AUC (best epoch)."""
    from judgerm.hidden_state_prm import train_hidden_state_prm
    ckpt = CKPT_DIR / f"layer_{layer}.pt"
    metrics = train_hidden_state_prm(
        hs_npy=OUT_DIR / f"hs_layer_{layer}.npy",
        index_parquet=OUT_DIR / "hs_layer_index.parquet",
        traj_parquet=ROOT / "data/raw/gsm8k_r1_10k.parquet",
        mc_labels_parquet=None,
        out_ckpt=ckpt,
        epochs=15,
        batch_size=256,
        lr=1e-4,
        mlp_dim=256,
        seed=SEED,
        ensemble_parquet=ENS,
    )
    return metrics["best_val_auc"]


def main() -> int:
    print(f"Loading {TRAJ.name}...")
    traj = pd.read_parquet(TRAJ)
    if len(traj) > N_TRAJ:
        rng = np.random.default_rng(SEED)
        traj = traj.iloc[rng.choice(len(traj), N_TRAJ, replace=False)].reset_index(drop=True)
    print(f"  using {len(traj)} traj")

    idx_path = OUT_DIR / "hs_layer_index.parquet"
    if idx_path.exists() and all((OUT_DIR / f"hs_layer_{L}.npy").exists() for L in LAYERS):
        print("  layer .npy files already exist — skip extraction")
        idx_df = pd.read_parquet(idx_path)
    else:
        print("Extracting multi-layer hidden states...")
        idx_df = extract_multi_layer(traj)

    rows = []
    for L in LAYERS:
        print(f"\n=== Training PRM head on layer {L} ===")
        auc = train_one_layer(L, idx_df)
        rows.append({"layer": L, "val_auc": auc})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}")
    print()
    print("=" * 50)
    print("LAYER ABLATION (1000-traj GSM8K subset, ensemble supervision)")
    print("=" * 50)
    print("layer    val AUC")
    for _, r in df.iterrows():
        print(f"  {int(r['layer']):>2}      {r['val_auc']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
