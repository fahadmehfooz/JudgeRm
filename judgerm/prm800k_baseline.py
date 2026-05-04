"""PRM800K "frontier supervision ceiling" baseline.

The MVP PRM in JudgeRM is trained on either:
  * trajectory-level correctness (weak), or
  * Monte-Carlo rollout soft labels (strong, Math-Shepherd style).

A reasonable reviewer asks: "what would your PRM look like if you'd had access
to the human step-level annotations from PRM800K (Lightman et al. 2023, "Let's
Verify Step by Step")?" PRM800K is the gold-standard frontier supervision —
~800K human (-1, 0, 1) step labels on MATH problems. This module trains a PRM
on PRM800K labels using the SAME calibrator + neural head we use elsewhere,
then evaluates on our held-out MATH trajectories. The delta between
"PRM800K-trained" and "JudgeRM-MC-trained" PRMs on the same eval set tells us
how much we lose by replacing humans with our open-judge ensemble + MC labels.

Pipeline
--------
1. `download_prm800k`          — pull dataset (HF first, GitHub fallback) → cache
2. `load_prm800k_labels`       — tidy frame with [problem_text, step_text,
                                  prior_steps_text, step_label, problem_id, step_id]
3. `train_prm800k_calibrator`  — LR + isotonic on hand features, PRM800K labels
4. `train_prm800k_neural`      — MiniLM + MLP head on PRM800K labels
5. `evaluate_on_judgerm`       — score a trained PRM on JudgeRM held-out steps

Label mapping
-------------
PRM800K rating ∈ {-1, 0, +1} → step_label ∈ {0.0, 0.5, 1.0}
(BAD, NEUTRAL, GOOD). Null/missing ratings are dropped (about 5% of rows).

Apples-to-apples constraints
----------------------------
- The hand features are the SAME 8-dim `judgerm.features.step_features` we use
  in the LR calibrator everywhere else. We don't have a per-step judge rating
  for PRM800K rows (no judge has scored PRM800K steps), so we substitute a
  neutral 3.0 ("middle of the 1..5 scale") for the `judge_rating` feature
  during PRM800K training. At eval time on JudgeRM, the real judge_rating is
  used. This means the PRM800K-trained model has *less* signal during training
  than ours does — that's a fair handicap for a "ceiling" comparison: it tests
  if the LABEL quality alone makes up for the missing judge signal.
- The neural-head config matches `judgerm.neural_prm.NeuralPRMConfig` defaults
  except for `max_epochs` (we cap shorter for laptop-runnable training).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from judgerm.calibration import Calibrator, CalibrationMetrics, _auc, _brier, _expected_calibration_error
from judgerm.features import FEATURE_NAMES, step_features
from judgerm.neural_prm import (
    Embedder,
    HashEmbedder,
    NeuralPRM,
    NeuralPRMConfig,
)


# Bump when the label mapping, feature defaults, or download recipe changes —
# downstream artifacts are not comparable across versions.
PRM800K_BASELINE_VERSION = "v1"

# Dataset sources, tried in order.
HF_DATASET_NAME = "Birchlabs/openai-prm800k-stepwise-critic"
HF_DATASET_REVISION = "main"
GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/openai/prm800k/main/prm800k/data/"
)
GITHUB_FILES = ("phase1_train.jsonl", "phase1_test.jsonl",
                "phase2_train.jsonl", "phase2_test.jsonl")

# Default neutral judge_rating to use when assembling features for PRM800K rows
# (no actual judge has scored these). 3.0 is the middle of the 1..5 scale our
# features assume.
NEUTRAL_JUDGE_RATING = 3.0


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


@dataclass
class DownloadStatus:
    """Returned by `download_prm800k`. Tells the caller what happened so the
    runner script can decide between training, stubbing, or aborting."""

    path: Path
    source: str         # "huggingface" | "github" | "cache" | "stub"
    n_rows: int
    error: Optional[str] = None


def download_prm800k(out_dir: Path, force: bool = False) -> DownloadStatus:
    """Download PRM800K to `out_dir/prm800k.parquet`. Idempotent — returns
    cached version unless `force=True`.

    Tries:
      1. HuggingFace `Birchlabs/openai-prm800k-stepwise-critic` (preferred —
         already-tidied, parquet, 1.08M rows)
      2. GitHub mirror `openai/prm800k` raw JSONL files (slower, larger,
         needs reshaping)

    On total failure, returns DownloadStatus(source="stub", n_rows=0) and the
    runner script should skip training. We never raise — the caller decides.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "prm800k.parquet"

    if cache_path.exists() and not force:
        try:
            n = len(pd.read_parquet(cache_path, columns=["rating"]))
            return DownloadStatus(path=cache_path, source="cache", n_rows=n)
        except Exception:
            # Corrupt cache; fall through to re-download.
            cache_path.unlink(missing_ok=True)

    # Attempt 1: HuggingFace.
    try:
        from datasets import load_dataset
        ds = load_dataset(HF_DATASET_NAME, revision=HF_DATASET_REVISION)
        # Concatenate splits — we don't need their split for *our* eval set,
        # which is JudgeRM's MATH trajectories.
        frames = []
        for split_name in ds.keys():
            df = ds[split_name].to_pandas()
            df["_split"] = split_name
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        combined.to_parquet(cache_path, index=False)
        return DownloadStatus(path=cache_path, source="huggingface",
                              n_rows=len(combined))
    except Exception as e_hf:
        hf_err = f"HF download failed: {type(e_hf).__name__}: {e_hf}"

    # Attempt 2: GitHub raw JSONL files. PRM800K's phase1+phase2 jsonl is the
    # original release (Lightman et al. 2023). We reshape into the same
    # {instruction, responses, next_response, rating} schema as the HF mirror
    # so downstream code is unified.
    try:
        import urllib.request
        rows: list[dict] = []
        for fname in GITHUB_FILES:
            url = GITHUB_RAW_BASE + fname
            tmp = out_dir / fname
            urllib.request.urlretrieve(url, tmp)
            with open(tmp) as f:
                for line in f:
                    obj = json.loads(line)
                    rows.extend(_github_jsonl_to_rows(obj, source_split=fname))
            tmp.unlink(missing_ok=True)
        if not rows:
            raise RuntimeError("GitHub mirror yielded zero rows")
        combined = pd.DataFrame(rows)
        combined.to_parquet(cache_path, index=False)
        return DownloadStatus(path=cache_path, source="github",
                              n_rows=len(combined))
    except Exception as e_gh:
        gh_err = f"GitHub fallback failed: {type(e_gh).__name__}: {e_gh}"

    return DownloadStatus(
        path=cache_path,
        source="stub",
        n_rows=0,
        error=f"{hf_err} | {gh_err}",
    )


def _github_jsonl_to_rows(obj: dict, source_split: str) -> list[dict]:
    """Reshape one PRM800K phase{1,2} JSONL record into per-step rows
    matching the HF mirror's tidy schema.

    The original release stores a record per (problem, sampled solution).
    Each solution has a list of steps, and each step has `chosen_completion`
    plus a list of `completions` with human ratings ∈ {-1, 0, 1}.

    We emit one row per (step, rated completion) keeping ratings of -1/0/+1
    intact. Other ratings or null are skipped.
    """
    rows: list[dict] = []
    question = obj.get("question", {}).get("problem")
    if not question:
        return rows
    label = obj.get("label", {}) or {}
    steps = label.get("steps", []) or []
    prior: list[str] = []
    for step_idx, step in enumerate(steps):
        completions = step.get("completions", []) or []
        for c in completions:
            text = (c or {}).get("text") or ""
            rating = (c or {}).get("rating")
            if text and rating in (-1, 0, 1):
                rows.append({
                    "instruction": question,
                    "responses": list(prior),
                    "next_response": text,
                    "answer": obj.get("question", {}).get("ground_truth_answer"),
                    "is_human_response": (c or {}).get("source") == "human",
                    "is_solution": False,
                    "is_preferred_response": False,
                    "rating": int(rating),
                    "_split": source_split,
                })
        # Advance prior steps by the chosen completion text (if any).
        chosen_idx = step.get("chosen_completion")
        if chosen_idx is not None and 0 <= chosen_idx < len(completions):
            picked = (completions[chosen_idx] or {}).get("text") or ""
            if picked:
                prior.append(picked)
    return rows


# ---------------------------------------------------------------------------
# Tidy loader
# ---------------------------------------------------------------------------


def _rating_to_label(rating) -> Optional[float]:
    """Map PRM800K rating ∈ {-1, 0, +1} to step_label ∈ {0.0, 0.5, 1.0}.
    Returns None for null / out-of-range ratings (caller drops these rows)."""
    if rating is None:
        return None
    try:
        r = int(rating)
    except (TypeError, ValueError):
        return None
    if r == -1:
        return 0.0
    if r == 0:
        return 0.5
    if r == 1:
        return 1.0
    return None


def load_prm800k_labels(path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load PRM800K parquet → tidy frame.

    Output columns:
      problem_text       (str)
      prior_steps_text   (str)   double-newline-joined prior steps
      step_text          (str)
      step_label         (float in {0.0, 0.5, 1.0})
      problem_id         (str)   stable hash of problem_text
      step_id            (int)   index of this step within (problem_id, sample)

    `max_rows`: optional cap, applied AFTER label filtering; useful for tests
    or fast end-to-end smoke runs.
    """
    df = pd.read_parquet(path)
    if "rating" not in df.columns:
        raise KeyError(
            f"Expected 'rating' column in PRM800K parquet at {path}; "
            f"found {list(df.columns)}"
        )

    df = df[~df["rating"].isna()].copy()
    df["step_label"] = df["rating"].apply(_rating_to_label)
    df = df[~df["step_label"].isna()].copy()
    df["step_label"] = df["step_label"].astype(float)

    # Compute deterministic problem_id from problem text (no source IDs in
    # the public mirror). Hash collision risk on 10^6 problems is negligible.
    import hashlib

    def _pid(text: str) -> str:
        h = hashlib.md5(str(text).encode("utf-8")).hexdigest()[:12]
        return f"prm800k-{h}"

    df["problem_id"] = df["instruction"].apply(_pid)

    # `responses` is a list of prior steps (HF mirror) or already a list
    # (GitHub fallback).
    def _join(prior) -> str:
        if prior is None:
            return ""
        if isinstance(prior, str):
            return prior
        try:
            return "\n\n".join(str(s) for s in prior)
        except TypeError:
            return ""

    def _step_id(prior) -> int:
        if prior is None:
            return 0
        if isinstance(prior, str):
            # Fallback: count double-newline separators.
            return 0 if not prior else prior.count("\n\n") + 1
        try:
            return len(prior)
        except TypeError:
            return 0

    df["prior_steps_text"] = df["responses"].apply(_join)
    df["step_id"] = df["responses"].apply(_step_id).astype(int)

    out = df[[
        "problem_id",
        "step_id",
        "instruction",
        "prior_steps_text",
        "next_response",
        "step_label",
    ]].rename(columns={
        "instruction": "problem_text",
        "next_response": "step_text",
    }).reset_index(drop=True)

    out["step_text"] = out["step_text"].astype(str)
    out["problem_text"] = out["problem_text"].astype(str)
    out["prior_steps_text"] = out["prior_steps_text"].astype(str)

    if max_rows is not None and len(out) > max_rows:
        # Stratified sample by step_label to preserve label distribution.
        rng = np.random.default_rng(0)
        groups = []
        for lbl, group in out.groupby("step_label"):
            n_take = max(1, int(len(group) * (max_rows / len(out))))
            idx = rng.permutation(len(group))[:n_take]
            groups.append(group.iloc[idx])
        out = pd.concat(groups, ignore_index=True).sample(frac=1.0, random_state=0).reset_index(drop=True)

    return out


# ---------------------------------------------------------------------------
# Frame builders (PRM800K → calibrator/neural-head training schemas)
# ---------------------------------------------------------------------------


def _hand_feats_for_prm800k_row(row: pd.Series) -> np.ndarray:
    """Compute the 8-dim hand features for one PRM800K row.

    Differences vs trajectory features:
    * `judge_rating` defaults to NEUTRAL_JUDGE_RATING (no judge has scored these).
    * `total_steps_hint` is unknown — use step_id+1 (guarantees position_fraction
      = 1.0 at training time). At eval time on JudgeRM, the real total_steps is
      used. This is a small distribution mismatch we accept for the ceiling
      experiment; documented in the paper's limitations section.
    """
    return step_features(
        step_text=row["step_text"],
        step_idx=int(row["step_id"]),
        judge_rating=NEUTRAL_JUDGE_RATING,
        total_steps_hint=int(row["step_id"]) + 1,
    )


def build_prm800k_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt the tidy PRM800K frame to the schema NeuralPRM.fit / Calibrator.fit
    expect: columns = step_text, hand_features, judge_score, label,
    plus problem_id/trajectory_id for trajectory-disjoint splitting.

    We synthesize a `trajectory_id=0` per problem because PRM800K doesn't
    re-sample multiple solutions of the same problem in a way we use here.
    """
    rows: list[dict] = []
    for _, r in df.iterrows():
        hf = _hand_feats_for_prm800k_row(r)
        rows.append({
            "problem_id": r["problem_id"],
            "trajectory_id": 0,
            "step_id": int(r["step_id"]),
            "step_text": str(r["step_text"]),
            "judge_score": NEUTRAL_JUDGE_RATING / 5.0,  # 0.6 in [0,1], placeholder
            "hand_features": hf,
            "label": float(r["step_label"]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Trainers
# ---------------------------------------------------------------------------


def train_prm800k_calibrator(df: pd.DataFrame) -> Calibrator:
    """Train the LR+isotonic Calibrator on PRM800K hand-features only.

    Targets are hard-thresholded: step_label > 0.5 → 1, else 0. (Calibrator
    expects binary y; we map NEUTRAL → 0 to be conservative — only GOOD steps
    are positives. The threshold is documented and matches the LR baseline
    used elsewhere in the repo.)
    """
    train = build_prm800k_training_frame(df)
    X = np.stack(train["hand_features"].tolist()).astype(np.float32)
    y = (train["label"].values > 0.5).astype(np.int32)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError(
            f"PRM800K training frame has degenerate label distribution: "
            f"{y.sum()}/{len(y)} positives"
        )
    cal = Calibrator().fit(X, y, feature_names=list(FEATURE_NAMES))
    return cal


def train_prm800k_neural(
    df: pd.DataFrame,
    config: Optional[NeuralPRMConfig] = None,
    embedder: Optional[Embedder] = None,
    val_df: Optional[pd.DataFrame] = None,
    verbose: bool = False,
) -> NeuralPRM:
    """Train the NeuralPRM (MiniLM + MLP head) on PRM800K labels.

    Defaults to a slightly shorter training schedule than NeuralPRMConfig()
    — these are big enough datasets that 50 epochs is overkill for the head.
    Tests should pass `embedder=HashEmbedder(dim=...)` to skip the MiniLM
    download.
    """
    train = build_prm800k_training_frame(df)
    val = build_prm800k_training_frame(val_df) if val_df is not None else None
    cfg = config or NeuralPRMConfig(max_epochs=20, patience=4, batch_size=512)
    prm = NeuralPRM(config=cfg, embedder=embedder)
    prm.fit(train, val_df=val, verbose=verbose)
    return prm


# ---------------------------------------------------------------------------
# Evaluation on JudgeRM held-out trajectories
# ---------------------------------------------------------------------------


def _build_judgerm_eval_frame(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    label_source: str = "trajectory",
) -> pd.DataFrame:
    """Build the same per-step frame schema NeuralPRM expects, but from the
    JudgeRM trajectory + judgment parquets. Used as the eval target for
    PRM800K-trained models (apples-to-apples vs JudgeRM-trained models).

    `label_source`:
      * "trajectory" — y = (final_answer == gold_answer); same weak labels we
        used for the original LR baseline. Fine for AUC; less honest for ECE.
      * "mc"         — would pull from data/raw/step_labels_mc.parquet (caller
        supplies the merged frame instead — for this baseline we keep the API
        simple and rely on the caller using the existing build_training_frame).
    """
    from judgerm.neural_prm import build_training_frame

    return build_training_frame(traj_df, judge_df, mc_df=None)


def evaluate_on_judgerm(
    prm,
    eval_df: pd.DataFrame,
) -> CalibrationMetrics:
    """Score a trained PRM (Calibrator OR NeuralPRM) on a held-out per-step
    frame produced from JudgeRM trajectories.

    `eval_df` must have columns step_text, hand_features, judge_score, label.
    For Calibrator we use only hand_features (matches the training schema).
    For NeuralPRM the full row is consumed.
    """
    y_soft = np.asarray(eval_df["label"].values, dtype=np.float32)
    y_hard = (y_soft > 0.5).astype(np.int32)

    if isinstance(prm, Calibrator):
        X = np.stack(eval_df["hand_features"].tolist()).astype(np.float32)
        probs = prm.predict_proba(X)
    elif isinstance(prm, NeuralPRM):
        probs = prm.predict_proba(eval_df)
    else:
        raise TypeError(
            f"Unsupported PRM type {type(prm).__name__}; expected Calibrator or NeuralPRM"
        )

    return CalibrationMetrics(
        ece=_expected_calibration_error(y_soft, probs),
        brier=_brier(y_soft, probs),
        auc=_auc(y_hard, probs),
        n=len(y_soft),
    )
