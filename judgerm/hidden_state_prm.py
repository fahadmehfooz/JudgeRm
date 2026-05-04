"""Hidden-state PRM — the real architecture.

Extracts last-layer hidden states from the *reasoning model itself* at each
step boundary, trains an MLP head on those features. This is what every
published PRM (PRM800K, Math-Shepherd, OmegaPRM, Skywork-Reward) does, and
is what reviewers expect to see.

Contrast with `judgerm/neural_prm.py` which uses a frozen MiniLM sentence
encoder — that's a re-ranker on sentence embeddings, not a PRM. We keep
the MiniLM version as a "lightweight deployment variant" in the appendix.

Two separate concerns:

  1. **Extraction** (`extract_hidden_states`) — run the reasoning model over
     each trajectory's (problem + reasoning steps) concatenation, grab the
     last-token hidden state at each step-boundary character offset.
     One forward pass per trajectory; batched on MPS or CUDA.
     Output: (N_total_steps, hidden_dim) float16 .npy + an index parquet.

  2. **Training** (`HiddenStatePRM` + `train_hidden_state_prm`) — MLP on top
     of those hidden states, BCE vs MC-rollout soft labels (fall back to
     trajectory-level correctness where MC labels are unavailable).
     Mirrors `neural_prm.py`'s training loop; only the input features
     differ.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------


@dataclass
class ExtractionConfig:
    model_id: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    dtype: str = "float16"   # float16 on MPS/CUDA, bfloat16 on CUDA-Ampere+
    device: str = "mps"      # "mps" | "cuda" | "cpu"
    max_tokens: int = 7168   # room for problem + 18 steps avg on R1-1.5B
    save_every: int = 200    # flush every N trajectories
    batch_size: int = 1      # MPS/CPU don't batch well; CUDA can go higher


def _resolve_device(cfg: ExtractionConfig):
    import torch
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("  (warn) CUDA requested but not available, falling back to MPS")
        cfg.device = "mps" if torch.backends.mps.is_available() else "cpu"
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        print("  (warn) MPS requested but not available, falling back to CPU")
        cfg.device = "cpu"
    return torch.device(cfg.device)


def _build_full_text(problem: str, steps: list[str]) -> tuple[str, list[int]]:
    """Concatenate problem + steps; return the assembled text and the
    character end-offset of each step.
    """
    parts = [problem.rstrip()]
    text = parts[0]
    step_end_chars = []
    sep = "\n\n"
    for s in steps:
        text += sep + s
        step_end_chars.append(len(text))
    return text, step_end_chars


def _token_indices_for_steps(
    offsets: list[tuple[int, int]],
    step_end_chars: list[int],
) -> list[int]:
    """For each step-end character offset, find the LAST token whose
    start < step_end_char. That's the final token that falls inside or
    exactly at the step boundary — its hidden state summarizes the step.
    """
    indices: list[int] = []
    j = 0
    for end in step_end_chars:
        # Advance j forward while the next token's end <= end_char
        while j + 1 < len(offsets) and offsets[j + 1][0] < end:
            j += 1
        indices.append(j)
    return indices


def extract_hidden_states(
    traj_df: pd.DataFrame,
    out_npy: Path,
    out_index: Path,
    cfg: ExtractionConfig,
) -> None:
    """Run `cfg.model_id` over each trajectory in `traj_df`, write one
    float16 vector per (problem, trajectory, step) into `out_npy`, write
    the corresponding index rows into `out_index`.

    Resumable: if `out_index` exists, skip already-done (pid, tid) pairs.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = _resolve_device(cfg)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[cfg.dtype]

    print(f"Loading {cfg.model_id} on {device} ({cfg.dtype})...")
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModel.from_pretrained(cfg.model_id, torch_dtype=dtype).to(device)
    model.eval()
    hidden_dim = model.config.hidden_size
    print(f"  hidden_dim = {hidden_dim}")

    # Load or init index + hidden-state matrix
    if out_index.exists() and out_npy.exists():
        index_df = pd.read_parquet(out_index)
        hs_all = np.load(out_npy, mmap_mode="r").copy()  # load into RAM to append
        done_keys = set(zip(index_df["problem_id"].astype(str),
                             index_df["trajectory_id"].astype(int)))
        print(f"Resuming: {len(index_df)} rows already on disk for "
              f"{len(done_keys)} traj")
        next_row = len(index_df)
    else:
        index_df = pd.DataFrame(columns=["problem_id", "trajectory_id", "step_id",
                                         "row_idx", "n_steps", "chars_to_step_end"])
        # Pre-allocate generously; we'll trim at save time.
        hs_all = None
        done_keys = set()
        next_row = 0

    buf_rows: list[dict] = []
    buf_hs: list[np.ndarray] = []
    stats = {"traj_done": 0, "t0": time.time()}

    def _flush():
        nonlocal hs_all, next_row, index_df, buf_rows, buf_hs
        if not buf_hs:
            return
        new_hs = np.concatenate(buf_hs, axis=0).astype(np.float16)
        if hs_all is None:
            hs_all = new_hs
        else:
            hs_all = np.concatenate([hs_all, new_hs], axis=0)
        np.save(out_npy, hs_all)
        new_index = pd.DataFrame(buf_rows)
        index_df = pd.concat([index_df, new_index], ignore_index=True)
        index_df.to_parquet(out_index, index=False)
        next_row += len(buf_rows)
        elapsed = time.time() - stats["t0"]
        rate = stats["traj_done"] / elapsed * 60 if elapsed > 0 else 0
        print(f"  [flush] traj_done={stats['traj_done']}  rows={next_row}  "
              f"rate={rate:.1f} traj/min  → {out_npy.name}")
        buf_rows = []
        buf_hs = []

    for _, t in traj_df.iterrows():
        pid = str(t["problem_id"])
        tid = int(t["trajectory_id"])
        if (pid, tid) in done_keys:
            continue

        steps = list(t["steps"])
        if len(steps) == 0:
            continue
        problem = str(t["problem_text"])

        full_text, step_ends = _build_full_text(problem, steps)

        enc = tok(full_text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=cfg.max_tokens)
        offsets = enc["offset_mapping"][0].tolist()
        # Keep only the valid step-boundary indices (some may be truncated)
        step_idx_tokens = _token_indices_for_steps(offsets, step_ends)
        # Truncation may clip later steps; drop those.
        keep = [(i, tok_idx) for i, tok_idx in enumerate(step_idx_tokens)
                if tok_idx < len(offsets) and offsets[tok_idx][1] >= step_ends[i] - 5]
        if not keep:
            continue

        input_ids = enc["input_ids"].to(device)
        with __import__("torch").no_grad():
            out = model(input_ids, output_hidden_states=True, use_cache=False)
        last_layer = out.hidden_states[-1][0]  # (seq_len, hidden_dim)

        for step_i, tok_i in keep:
            hs_vec = last_layer[tok_i].detach().to("cpu").float().numpy()
            buf_hs.append(hs_vec.reshape(1, -1).astype(np.float16))
            buf_rows.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "step_id": step_i,
                "row_idx": next_row + len(buf_rows),
                "n_steps": len(steps),
                "chars_to_step_end": step_ends[step_i],
            })

        stats["traj_done"] += 1
        if stats["traj_done"] % cfg.save_every == 0:
            _flush()

    _flush()
    print(f"\n✅ Done. Total rows: {next_row + len(buf_rows)}")
    print(f"   HS: {out_npy}  ({hs_all.nbytes / 1e6:.1f} MB)")
    print(f"   Idx: {out_index}")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def _maybe_torch():
    import torch
    import torch.nn as nn
    return torch, nn


class HiddenStatePRMHead:
    """MLP head. Instantiated lazily so this module doesn't hard-require
    torch at import time.
    """
    def __init__(self, hidden_dim: int, mlp_dim: int = 256, dropout: float = 0.1):
        torch, nn = _maybe_torch()
        self.torch = torch
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )

    def predict_proba(self, hidden_states: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(hidden_states.astype(np.float32))
            logits = self.net(x).squeeze(-1)
            return torch.sigmoid(logits).cpu().numpy()


def train_hidden_state_prm(
    hs_npy: Path,
    index_parquet: Path,
    traj_parquet: Path,
    mc_labels_parquet: Optional[Path],
    out_ckpt: Path,
    holdout_frac: float = 0.2,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-4,
    mlp_dim: int = 256,
    seed: int = 42,
    ensemble_parquet: Optional[Path] = None,
) -> dict:
    """Train the hidden-state PRM head. Returns metrics dict."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import mean_squared_error, roc_auc_score

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    print(f"Loading {hs_npy.name}...")
    hs_all = np.load(hs_npy)  # (N, hidden_dim) float16
    index_df = pd.read_parquet(index_parquet)
    hidden_dim = hs_all.shape[1]
    print(f"  {len(index_df)} rows, hidden_dim={hidden_dim}")

    print(f"Loading {traj_parquet.name}...")
    traj_df = pd.read_parquet(traj_parquet)
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    ).astype(int)
    traj_correct = {
        (str(r["problem_id"]), int(r["trajectory_id"])): int(r["correct"])
        for _, r in traj_df.iterrows()
    }

    # Label priority: MC-rollout > ensemble mean_score > trajectory-level.
    labels = np.zeros(len(index_df), dtype=np.float32)
    mc_coverage = 0
    ens_coverage = 0
    mc_map: dict = {}
    if mc_labels_parquet is not None and mc_labels_parquet.exists():
        mc_df = pd.read_parquet(mc_labels_parquet)
        if "mc_label" in mc_df.columns:
            mc_map = {
                (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])): float(r["mc_label"])
                for _, r in mc_df.iterrows()
            }
    ens_map: dict = {}
    if ensemble_parquet is not None and ensemble_parquet.exists():
        ens_df = pd.read_parquet(ensemble_parquet)
        ens_col = "mean_score" if "mean_score" in ens_df.columns else None
        if ens_col is None and "mean_rating" in ens_df.columns:
            # fall back to mean_rating in [1,5] → normalize to [0,1]
            ens_df["_norm"] = (ens_df["mean_rating"] - 1) / 4
            ens_col = "_norm"
        if ens_col:
            # Drop NaN rows — happens where one of the 3 judges didn't rate
            # this step (subset coverage). Keeps only rows with full ensemble.
            ens_df_clean = ens_df.dropna(subset=[ens_col])
            ens_map = {
                (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"])): float(r[ens_col])
                for _, r in ens_df_clean.iterrows()
            }

    for i, r in index_df.iterrows():
        key = (str(r["problem_id"]), int(r["trajectory_id"]), int(r["step_id"]))
        if key in mc_map:
            labels[i] = mc_map[key]
            mc_coverage += 1
        elif key in ens_map:
            labels[i] = ens_map[key]
            ens_coverage += 1
        else:
            labels[i] = traj_correct.get((str(r["problem_id"]), int(r["trajectory_id"])), 0)
    print(f"  Label coverage: MC={mc_coverage} ({100 * mc_coverage / max(len(index_df), 1):.1f}%), "
          f"ensemble={ens_coverage} ({100 * ens_coverage / max(len(index_df), 1):.1f}%), "
          f"traj-fallback={len(index_df) - mc_coverage - ens_coverage}")

    # Trajectory-disjoint split
    unique_traj = index_df[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
    idx = np.arange(len(unique_traj))
    rng.shuffle(idx)
    cut = int(len(idx) * (1 - holdout_frac))
    train_keys = set(
        (str(unique_traj.iloc[i]["problem_id"]), int(unique_traj.iloc[i]["trajectory_id"]))
        for i in idx[:cut]
    )
    train_mask = np.array([
        (str(r["problem_id"]), int(r["trajectory_id"])) in train_keys
        for _, r in index_df.iterrows()
    ])
    val_mask = ~train_mask
    print(f"  train rows: {train_mask.sum()}, val rows: {val_mask.sum()}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    X = torch.from_numpy(hs_all.astype(np.float32)).to(device)
    y = torch.from_numpy(labels).to(device)

    X_tr, y_tr = X[train_mask], y[train_mask]
    X_va, y_va = X[val_mask], y[val_mask]

    net = nn.Sequential(
        nn.Linear(hidden_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(mlp_dim, mlp_dim), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(mlp_dim, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X_tr))
        losses = []
        for i in range(0, len(X_tr), batch_size):
            sel = perm[i:i + batch_size]
            xb, yb = X_tr[sel], y_tr[sel]
            logits = net(xb).squeeze(-1)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        net.eval()
        with torch.no_grad():
            val_logits = net(X_va).squeeze(-1)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        y_va_np = y_va.cpu().numpy()
        # Dichotomize soft labels for AUC
        y_bin = (y_va_np >= 0.5).astype(int)
        if len(np.unique(y_bin)) < 2:
            auc = float("nan")
        else:
            auc = roc_auc_score(y_bin, val_probs)
        # Use MSE on continuous labels (Brier requires binary in newer sklearn).
        brier = float(mean_squared_error(y_va_np, val_probs))
        print(f"  ep {ep+1:02d} | train_loss={np.mean(losses):.4f} | "
              f"val_auc={auc:.4f} | val_brier={brier:.4f}")
        if not np.isnan(auc) and auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        torch.save({"state_dict": best_state, "hidden_dim": hidden_dim,
                    "mlp_dim": mlp_dim}, out_ckpt)
        print(f"\n✅ Saved best checkpoint → {out_ckpt} (val AUC {best_auc:.4f})")
    return {"best_val_auc": best_auc}


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="Extract hidden states from a reasoning model")
    pe.add_argument("--trajectories", required=True)
    pe.add_argument("--out-npy", required=True)
    pe.add_argument("--out-index", required=True)
    pe.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    pe.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    pe.add_argument("--dtype", default="float16",
                    choices=["float16", "bfloat16", "float32"])
    pe.add_argument("--max-tokens", type=int, default=7168)
    pe.add_argument("--save-every", type=int, default=200)
    pe.add_argument("--limit", type=int, default=None,
                    help="Optional: only process first N trajectories")

    pt = sub.add_parser("train", help="Train hidden-state PRM head")
    pt.add_argument("--hs-npy", required=True)
    pt.add_argument("--index", required=True)
    pt.add_argument("--trajectories", required=True)
    pt.add_argument("--mc-labels", default=None)
    pt.add_argument("--ensemble-parquet", default=None,
                    help="Optional ensemble.parquet with per-step mean_score "
                         "in [0,1]; used as soft target if MC labels absent")
    pt.add_argument("--out-ckpt", required=True)
    pt.add_argument("--epochs", type=int, default=20)
    pt.add_argument("--batch-size", type=int, default=256)
    pt.add_argument("--lr", type=float, default=1e-4)
    pt.add_argument("--mlp-dim", type=int, default=256)
    pt.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.cmd == "extract":
        cfg = ExtractionConfig(
            model_id=args.model, device=args.device, dtype=args.dtype,
            max_tokens=args.max_tokens, save_every=args.save_every,
        )
        traj_df = pd.read_parquet(args.trajectories)
        if args.limit:
            traj_df = traj_df.head(args.limit)
        extract_hidden_states(
            traj_df,
            Path(args.out_npy),
            Path(args.out_index),
            cfg,
        )
        return 0

    if args.cmd == "train":
        metrics = train_hidden_state_prm(
            hs_npy=Path(args.hs_npy),
            index_parquet=Path(args.index),
            traj_parquet=Path(args.trajectories),
            mc_labels_parquet=Path(args.mc_labels) if args.mc_labels else None,
            out_ckpt=Path(args.out_ckpt),
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            mlp_dim=args.mlp_dim, seed=args.seed,
            ensemble_parquet=Path(args.ensemble_parquet) if args.ensemble_parquet else None,
        )
        print(f"Metrics: {metrics}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
