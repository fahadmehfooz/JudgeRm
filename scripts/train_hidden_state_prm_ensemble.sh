#!/usr/bin/env bash
# Train 5-seed hidden-state PRM with ENSEMBLE supervision (mean_score from
# 3-judge ensemble parquet) instead of MC-rollout-only supervision.
#
# Tests whether ensemble step labels — denser than MC labels (which cover
# only 1% of steps) — produce a stronger PRM head. If yes, this becomes
# the new headline architecture.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source .venv/bin/activate
export PYTHONPATH="$(pwd)"

NPY="data/raw/hidden_states_r1_1.5b.npy"
IDX="data/raw/hidden_states_r1_1.5b_index.parquet"
TRAJ="data/raw/gsm8k_r1_10k.parquet"
MC="data/raw/step_labels_mc.parquet"
ENS="data/raw/gsm8k_r1_10k_ensemble.parquet"
CKPT_DIR="checkpoints/hidden_state_prm_ensemble"
OUT_CSV="experiments/hidden_state_prm_ensemble_5seed.csv"
mkdir -p "$CKPT_DIR"

echo "==> Train 5 seeds with ensemble mean_score supervision (+ MC where available)"
echo "seed,best_val_auc" > "$OUT_CSV"
: > "$OUT_CSV.log"
for SEED in 42 43 44 45 46; do
  echo "  -- seed $SEED --" | tee -a "$OUT_CSV.log"
  python -u judgerm/hidden_state_prm.py train \
    --hs-npy "$NPY" --index "$IDX" \
    --trajectories "$TRAJ" \
    --mc-labels "$MC" \
    --ensemble-parquet "$ENS" \
    --out-ckpt "$CKPT_DIR/seed_${SEED}.pt" \
    --seed "$SEED" --epochs 20 --batch-size 512 --lr 5e-5 --mlp-dim 256 \
    2>&1 | tee -a "$OUT_CSV.log" || echo "  (seed $SEED failed; continuing)"
  AUC=$(grep "Saved best checkpoint" "$OUT_CSV.log" | tail -1 | awk -F'val AUC ' '{print $2}' | tr -d ')' | awk '{print $1}')
  echo "$SEED,${AUC:-nan}" >> "$OUT_CSV"
done

echo "==> Summary"
python - <<PYEOF
import pandas as pd, numpy as np
df = pd.read_csv("$OUT_CSV")
df["best_val_auc"] = pd.to_numeric(df["best_val_auc"], errors="coerce")
aucs = df["best_val_auc"].dropna().values
print(f"  N seeds: {len(aucs)}")
if len(aucs):
    print(f"  Mean AUC: {aucs.mean():.4f}")
    print(f"  Std AUC:  {aucs.std():.4f}")
    print(f"  Range:    [{aucs.min():.4f}, {aucs.max():.4f}]")
PYEOF
echo "✅ Ensemble-supervised hidden-state PRM training done"
