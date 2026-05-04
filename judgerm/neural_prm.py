"""Neural PRM — frozen sentence-transformer backbone + small MLP head.

The LR calibrator (calibration.py) is a strong 8-feature MVP, but reviewers
will (rightly) ask: "does adding learned step-text representations help?"
This module answers that empirically by training an MLP head on

    concat[ step_text_embedding_384d ,  hand_features_8d ,  judge_score ]

with MC-rollout soft labels in [0, 1] as target (BCE with soft targets).

Design choices:

* **Frozen backbone.** MiniLM-L6-v2 is small (~22M params), runs fast on CPU,
  and its sentence-pooled outputs carry surprising amount of step-quality
  signal already. We only train the MLP head (~50K params). Benefits: fast
  training on CPU (no grads through MiniLM), cheap to deploy inline in the
  streaming controller, single artifact to ship. Full fine-tune of a 1B model
  is saved for the paper's "future work" section.
* **Soft-target BCE.** MC labels are real-valued (e.g. 3/4 = 0.75). BCE with
  soft targets is the standard choice; no discretization loss.
* **Trajectory-disjoint split.** Train/val split is at the trajectory level,
  not the step level — steps from the same trajectory don't appear in both
  sets. (Leakage cost in reported numbers would be huge; explicit.)
* **Pluggable embedder.** The backbone is an injectable callable so tests can
  use a tiny hash-based embedder (no 22M-param download per test run) and
  production can use real MiniLM. Keeps unit tests < 1 sec.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from judgerm.calibration import CalibrationMetrics, _auc, _brier, _expected_calibration_error
from judgerm.features import FEATURE_NAMES


NEURAL_PRM_VERSION = "v1"  # bump when head architecture or features change


# ---------------------------------------------------------------------------
# Embedder interface
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """Callable that maps N strings -> (N, D) float32 array."""

    dim: int

    def __call__(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerBackbone:
    """Real backbone: `sentence-transformers/all-MiniLM-L6-v2` (384-dim)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: Optional[str] = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    def __call__(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        embs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embs.astype(np.float32)


class HashEmbedder:
    """Dependency-free hash-bucket embedder for tests / offline dev.

    Splits on whitespace, hashes each token into `dim` buckets, and writes
    token count into those buckets. Not semantically meaningful — but gives
    a real non-constant feature vector per unique step, which is all a
    smoke-test needs.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in t.split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
                out[i, h] += 1.0
            # L2-normalize each row (so scale doesn't blow up long steps).
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


# ---------------------------------------------------------------------------
# Head
# ---------------------------------------------------------------------------


@dataclass
class NeuralPRMConfig:
    backbone: str = "sentence-transformers/all-MiniLM-L6-v2"
    hand_feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    hidden_sizes: tuple[int, ...] = (128, 64)
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 50
    patience: int = 5                 # early-stop on val BCE
    seed: int = 42
    version: str = NEURAL_PRM_VERSION


class _MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]  # logits; sigmoid applied in loss / inference
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# NeuralPRM
# ---------------------------------------------------------------------------


class NeuralPRM:
    """Train/eval/predict over step-level rows.

    Rows are dicts or a DataFrame with columns:
      step_text          (str)
      hand_features      (np.ndarray shape (F,))  or expanded float cols
      judge_score        (float, 0..1; pass mean ensemble score)
      label              (float in [0, 1]; MC soft label, or {0,1} for hard)
    """

    def __init__(
        self,
        config: Optional[NeuralPRMConfig] = None,
        embedder: Optional[Embedder] = None,
    ):
        self.config = config or NeuralPRMConfig()
        self._embedder = embedder  # lazy — real backbone loaded on first .embed()
        self.head: Optional[_MLPHead] = None
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self._in_dim: Optional[int] = None

    # --- embedder plumbing -------------------------------------------------

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = SentenceTransformerBackbone(self.config.backbone)
        return self._embedder

    # --- vectorization -----------------------------------------------------

    def _pack(self, step_texts: list[str], hand_feats: np.ndarray,
              judge_scores: np.ndarray) -> np.ndarray:
        """Concat [emb || hand_feats || judge_score] row-wise."""
        emb = self.embedder(step_texts)
        js = judge_scores.reshape(-1, 1)
        x = np.concatenate([emb, hand_feats, js], axis=1).astype(np.float32)
        return x

    def _standardize(self, x: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self._feat_mean = x.mean(axis=0)
            self._feat_std = x.std(axis=0) + 1e-6
        assert self._feat_mean is not None and self._feat_std is not None
        return (x - self._feat_mean) / self._feat_std

    # --- fit ---------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        verbose: bool = False,
        sample_weight_col: Optional[str] = None,
    ) -> "NeuralPRM":
        """Train the MLP head. `df` must have columns step_text, hand_features
        (array-valued), judge_score, label.

        Val split: if `val_df` is None, we carve a 20% holdout split internally
        BY TRAJECTORY using `problem_id` + `trajectory_id` if those columns
        exist; else by random row shuffle. The trajectory-disjoint case is the
        only one that produces non-leaky numbers.

        `sample_weight_col` (optional): name of a per-row weight column in `df`
        (and `val_df` if supplied). When set, the per-row BCE loss is multiplied
        by that weight before reduction — used by hard-negative mining.
        """
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        if val_df is None:
            val_df, df = self._carve_val(df, frac=0.2)

        X_train, y_train = self._df_to_arrays(df, fit_standardizer=True)
        X_val, y_val = self._df_to_arrays(val_df, fit_standardizer=False)

        if sample_weight_col is not None and sample_weight_col in df.columns:
            w_train = df[sample_weight_col].astype(np.float32).values
        else:
            w_train = np.ones(len(df), dtype=np.float32)
        if (
            sample_weight_col is not None
            and val_df is not None
            and sample_weight_col in val_df.columns
        ):
            w_val = val_df[sample_weight_col].astype(np.float32).values
        else:
            w_val = np.ones(len(val_df), dtype=np.float32)

        self._in_dim = X_train.shape[1]
        self.head = _MLPHead(self._in_dim, self.config.hidden_sizes, self.config.dropout)

        opt = torch.optim.AdamW(
            self.head.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        def _weighted_bce(logits: torch.Tensor, target: torch.Tensor,
                          weight: torch.Tensor) -> torch.Tensor:
            per = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            return (per * weight).sum() / weight.sum().clamp_min(1e-8)

        xt = torch.from_numpy(X_train)
        yt = torch.from_numpy(y_train.astype(np.float32))
        wt = torch.from_numpy(w_train.astype(np.float32))
        xv = torch.from_numpy(X_val)
        yv = torch.from_numpy(y_val.astype(np.float32))
        wv = torch.from_numpy(w_val.astype(np.float32))

        best_val = float("inf")
        best_state: Optional[dict] = None
        no_improve = 0

        for epoch in range(self.config.max_epochs):
            self.head.train()
            perm = torch.randperm(len(xt))
            epoch_loss = 0.0
            for start in range(0, len(xt), self.config.batch_size):
                idx = perm[start : start + self.config.batch_size]
                opt.zero_grad()
                logits = self.head(xt[idx])
                loss = _weighted_bce(logits, yt[idx], wt[idx])
                loss.backward()
                opt.step()
                epoch_loss += float(loss) * len(idx)
            epoch_loss /= max(len(xt), 1)

            self.head.eval()
            with torch.no_grad():
                vlogits = self.head(xv)
                vloss = float(_weighted_bce(vlogits, yv, wv))

            if verbose:
                print(f"epoch {epoch:3d}  train={epoch_loss:.4f}  val={vloss:.4f}")

            if vloss < best_val - 1e-5:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in self.head.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    if verbose:
                        print(f"early stop at epoch {epoch}  best_val={best_val:.4f}")
                    break

        if best_state is not None:
            self.head.load_state_dict(best_state)
        return self

    # --- predict / eval ----------------------------------------------------

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return calibrated-ish P(correct) per step. Note: head is trained
        with BCE on soft labels — outputs are well-shaped but not guaranteed
        ECE-calibrated out of the box. Chain an isotonic on top if you need
        that; for discrimination (AUC) this is enough.
        """
        if self.head is None:
            raise RuntimeError("NeuralPRM not fit yet")
        X, _ = self._df_to_arrays(df, fit_standardizer=False, require_label=False)
        self.head.eval()
        with torch.no_grad():
            logits = self.head(torch.from_numpy(X))
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    def evaluate(self, df: pd.DataFrame) -> CalibrationMetrics:
        """ECE/Brier/AUC on a labeled df. AUC uses the hard-thresholded label
        (> 0.5) since AUC requires binary ground truth; ECE/Brier use the raw
        soft label for apples-to-apples with MC targets.
        """
        probs = self.predict_proba(df)
        y_soft = np.asarray(df["label"].values, dtype=np.float32)
        y_hard = (y_soft > 0.5).astype(np.int32)
        return CalibrationMetrics(
            ece=_expected_calibration_error(y_soft, probs),
            brier=_brier(y_soft, probs),
            auc=_auc(y_hard, probs),
            n=len(y_soft),
        )

    # --- persistence -------------------------------------------------------

    def save(self, path: Path) -> None:
        if self.head is None:
            raise RuntimeError("NeuralPRM not fit yet")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.head.state_dict(),
                "in_dim": self._in_dim,
                "feat_mean": self._feat_mean,
                "feat_std": self._feat_std,
                "config": self.config.__dict__,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, embedder: Optional[Embedder] = None) -> "NeuralPRM":
        blob = torch.load(path, weights_only=False)
        cfg = NeuralPRMConfig(**blob["config"])
        obj = cls(config=cfg, embedder=embedder)
        obj._in_dim = blob["in_dim"]
        obj._feat_mean = blob["feat_mean"]
        obj._feat_std = blob["feat_std"]
        obj.head = _MLPHead(obj._in_dim, cfg.hidden_sizes, cfg.dropout)
        obj.head.load_state_dict(blob["state_dict"])
        obj.head.eval()
        return obj

    # --- internals ---------------------------------------------------------

    def _df_to_arrays(
        self,
        df: pd.DataFrame,
        fit_standardizer: bool,
        require_label: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        step_texts = df["step_text"].astype(str).tolist()
        hand = np.stack(df["hand_features"].tolist()).astype(np.float32)
        judge = df["judge_score"].astype(np.float32).values
        X = self._pack(step_texts, hand, judge)
        X = self._standardize(X, fit=fit_standardizer)
        if require_label:
            y = df["label"].astype(np.float32).values
        else:
            y = np.zeros(len(df), dtype=np.float32)
        return X, y

    def _carve_val(
        self, df: pd.DataFrame, frac: float
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (val, train). Splits by (problem_id, trajectory_id) if those
        columns exist; otherwise random rows. Trajectory-disjoint avoids the
        obvious leakage where prefix and suffix of the same trajectory end up
        in train and val.
        """
        rng = np.random.default_rng(self.config.seed)
        if {"problem_id", "trajectory_id"}.issubset(df.columns):
            keys = df[["problem_id", "trajectory_id"]].drop_duplicates().reset_index(drop=True)
            perm = rng.permutation(len(keys))
            n_val = max(1, int(len(keys) * frac))
            val_keys = keys.iloc[perm[:n_val]]
            mask = df.merge(val_keys, on=["problem_id", "trajectory_id"], how="left", indicator=True)
            val_mask = (mask["_merge"] == "both").values
            return df.iloc[val_mask].reset_index(drop=True), df.iloc[~val_mask].reset_index(drop=True)
        idx = rng.permutation(len(df))
        n_val = max(1, int(len(df) * frac))
        return df.iloc[idx[:n_val]].reset_index(drop=True), df.iloc[idx[n_val:]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dataset builder — joins trajectory + judgment + MC-label parquets
# ---------------------------------------------------------------------------


def build_training_frame(
    traj_df: pd.DataFrame,
    judge_df: pd.DataFrame,
    mc_df: Optional[pd.DataFrame] = None,
    judge_score_col: str = "mean_score",
    judge_rating_col: str = "mean_rating",
) -> pd.DataFrame:
    """Produce one row per step with all training signals.

    Supports both shapes of judge parquet:
      * ensemble rows (mean_score + per-judge columns) — preferred
      * single-judge rows (rating) — used for the early MVP runs

    Label source priority:
      1. `mc_df` MC-rollout soft label (recommended; Math-Shepherd style)
      2. trajectory-level correctness (weak fallback)
    """
    from judgerm.features import step_features

    # Trajectory-level correctness (fallback label).
    traj_df = traj_df.copy()
    traj_df["correct"] = (
        traj_df["final_answer"].astype(str).str.strip()
        == traj_df["gold_answer"].astype(str).str.strip()
    ).astype(int)

    # Index judgments by (pid, tid, step_id) for O(1) lookup.
    jd = judge_df.copy()
    if judge_score_col in jd.columns:
        jd["_score"] = jd[judge_score_col].astype(float)
    elif "rating" in jd.columns:
        # single-judge parquet: rating 1..5 → [0, 1]
        jd["_score"] = (jd["rating"].astype(float) - 1) / 4.0
    else:
        raise KeyError("judge_df must have either ensemble 'mean_score' or single-judge 'rating'")
    jd_idx = jd.set_index(["problem_id", "trajectory_id", "step_id"])

    if mc_df is not None and len(mc_df):
        mc_idx = mc_df.set_index(["problem_id", "trajectory_id", "step_id"])
    else:
        mc_idx = None

    rows: list[dict] = []
    for _, t in traj_df.iterrows():
        pid = t["problem_id"]
        tid = int(t["trajectory_id"])
        steps = list(t["steps"])
        for step_id, step_text in enumerate(steps):
            try:
                score_raw = jd_idx.loc[(pid, tid, step_id), "_score"]
                score = float(score_raw)
                if not np.isfinite(score):
                    score = 0.5
            except (KeyError, ValueError, TypeError):
                score = 0.5  # neutral default if judgment is missing

            if mc_idx is not None:
                try:
                    label = float(mc_idx.loc[(pid, tid, step_id), "mc_label"])
                except (KeyError, ValueError, TypeError):
                    label = float(t["correct"])
            else:
                label = float(t["correct"])

            hf = step_features(step_text, step_id, judge_rating=score * 4 + 1,
                               total_steps_hint=len(steps))
            rows.append({
                "problem_id": pid,
                "trajectory_id": tid,
                "step_id": step_id,
                "step_text": step_text,
                "judge_score": score,
                "hand_features": hf,
                "label": label,
            })
    return pd.DataFrame(rows)


def calibrator_baseline_metrics(df: pd.DataFrame) -> CalibrationMetrics:
    """Fit the LR+isotonic Calibrator on the same df and return its val metrics.

    Purpose: lets train_neural_prm.py print "Neural vs LR" side by side so the
    ablation table in the paper drops in. The LR is fit on hand_features only
    (no text embedding), matching the MVP baseline faithfully.
    """
    from judgerm.calibration import Calibrator

    X = np.stack(df["hand_features"].tolist()).astype(np.float32)
    y_hard = (df["label"].values > 0.5).astype(np.int32)
    cal = Calibrator().fit(X, y_hard)
    return cal.evaluate(X, y_hard)
