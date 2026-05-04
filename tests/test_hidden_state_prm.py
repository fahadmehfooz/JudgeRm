"""Tests for judgerm/hidden_state_prm.py.

Avoids loading the actual reasoning model — tests only the pure-Python
helpers and the training loop on synthetic data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from judgerm.hidden_state_prm import (
    _build_full_text,
    _token_indices_for_steps,
    train_hidden_state_prm,
)


def test_build_full_text_basic():
    text, ends = _build_full_text("Problem: 2+2", ["Step A", "Step B says 4."])
    # text should be problem + sep + steps
    assert text.startswith("Problem: 2+2")
    assert "Step A" in text and "Step B says 4." in text
    # Two step end positions
    assert len(ends) == 2
    # Each end position should be inside the assembled text
    assert ends[0] <= len(text)
    assert ends[1] == len(text)
    # End offsets should be monotonically increasing
    assert ends[0] < ends[1]


def test_build_full_text_strips_problem_trailing_whitespace():
    text, ends = _build_full_text("Problem  ", ["S1"])
    # Problem trailing whitespace stripped
    assert text.startswith("Problem\n\n") or text.startswith("Problem\n\n")
    assert ends[0] == len(text)


def test_token_indices_basic():
    # Simulate offsets: each token covers one char range
    offsets = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)]
    # Step ends at chars 6 and 12 → tokens at indices ~1 (covers 3-6) and ~3 (covers 9-12)
    indices = _token_indices_for_steps(offsets, [6, 12])
    assert len(indices) == 2
    assert 0 <= indices[0] <= 2
    assert indices[1] >= indices[0]


def test_token_indices_monotonic():
    offsets = [(i, i + 2) for i in range(0, 20, 2)]
    step_ends = [4, 8, 16]
    indices = _token_indices_for_steps(offsets, step_ends)
    assert len(indices) == 3
    assert indices == sorted(indices), "step→token indices must be monotonic"


def test_train_hidden_state_prm_runs_on_synthetic(tmp_path: Path):
    """Integration smoke: tiny synthetic data, train 2 epochs, expect AUC > 0.5."""
    rng = np.random.default_rng(0)
    n_traj = 20
    steps_per_traj = 4
    hidden_dim = 16

    rows = []
    hs_rows = []
    traj_rows = []
    row_idx = 0
    for tid in range(n_traj):
        # Half correct, half incorrect
        correct = int(tid < n_traj // 2)
        traj_rows.append({
            "problem_id": f"p{tid}",
            "trajectory_id": 0,
            "problem_text": "what",
            "gold_answer": "yes",
            "final_answer": "yes" if correct else "no",
            "steps": [f"step {i}" for i in range(steps_per_traj)],
        })
        # HS pattern: correct traj have positive bias, incorrect have negative bias
        bias = 2.0 if correct else -2.0
        for sid in range(steps_per_traj):
            hs = bias + rng.normal(0, 0.5, hidden_dim).astype(np.float16)
            hs_rows.append(hs)
            rows.append({
                "problem_id": f"p{tid}", "trajectory_id": 0, "step_id": sid,
                "row_idx": row_idx, "n_steps": steps_per_traj,
                "chars_to_step_end": (sid + 1) * 10,
            })
            row_idx += 1

    hs_npy = tmp_path / "hs.npy"
    np.save(hs_npy, np.stack(hs_rows))
    idx_path = tmp_path / "idx.parquet"
    pd.DataFrame(rows).to_parquet(idx_path, index=False)
    traj_path = tmp_path / "traj.parquet"
    pd.DataFrame(traj_rows).to_parquet(traj_path, index=False)
    ckpt = tmp_path / "head.pt"

    metrics = train_hidden_state_prm(
        hs_npy=hs_npy, index_parquet=idx_path,
        traj_parquet=traj_path, mc_labels_parquet=None,
        out_ckpt=ckpt, holdout_frac=0.5, epochs=3,
        batch_size=8, lr=1e-2, mlp_dim=8, seed=0,
    )
    assert ckpt.exists()
    auc = metrics["best_val_auc"]
    # With strong signal-to-noise, should be well above chance
    assert not np.isnan(auc), "AUC should not be NaN"
    assert auc > 0.6, f"AUC too low: {auc}"


def test_train_hidden_state_prm_ensemble_supervision(tmp_path: Path):
    """Ensure ensemble parquet labels override trajectory-level fallback."""
    rng = np.random.default_rng(1)
    n_traj = 12
    steps = 3
    hidden_dim = 8

    hs = []
    idx_rows = []
    traj_rows = []
    ens_rows = []
    row_idx = 0
    for tid in range(n_traj):
        # Trajectory-level "correct" is RANDOM (no signal)
        trajectory_correct = int(tid % 2)  # arbitrary, no link to features
        traj_rows.append({
            "problem_id": f"p{tid}", "trajectory_id": 0,
            "problem_text": "x", "gold_answer": "yes",
            "final_answer": "yes" if trajectory_correct else "no",
            "steps": [f"s{i}" for i in range(steps)],
        })
        # HS encodes the ensemble label structure directly
        for sid in range(steps):
            ens_label = 0.9 if (tid + sid) % 2 == 0 else 0.1
            hs.append((ens_label * 4 - 2 + rng.normal(0, 0.2, hidden_dim)).astype(np.float16))
            idx_rows.append({
                "problem_id": f"p{tid}", "trajectory_id": 0, "step_id": sid,
                "row_idx": row_idx, "n_steps": steps, "chars_to_step_end": (sid + 1) * 5,
            })
            ens_rows.append({
                "problem_id": f"p{tid}", "trajectory_id": 0, "step_id": sid,
                "mean_score": ens_label,
            })
            row_idx += 1

    hs_npy = tmp_path / "hs.npy"; np.save(hs_npy, np.stack(hs))
    idx_path = tmp_path / "idx.parquet"; pd.DataFrame(idx_rows).to_parquet(idx_path, index=False)
    traj_path = tmp_path / "traj.parquet"; pd.DataFrame(traj_rows).to_parquet(traj_path, index=False)
    ens_path = tmp_path / "ens.parquet"; pd.DataFrame(ens_rows).to_parquet(ens_path, index=False)
    ckpt = tmp_path / "head.pt"

    metrics = train_hidden_state_prm(
        hs_npy=hs_npy, index_parquet=idx_path,
        traj_parquet=traj_path, mc_labels_parquet=None,
        ensemble_parquet=ens_path,
        out_ckpt=ckpt, holdout_frac=0.5, epochs=5,
        batch_size=8, lr=1e-2, mlp_dim=8, seed=0,
    )
    # Ensemble labels track HS structure → should learn (AUC > chance)
    auc = metrics["best_val_auc"]
    assert not np.isnan(auc)
    assert auc > 0.55, f"Ensemble-trained PRM should learn the HS pattern (AUC={auc})"
