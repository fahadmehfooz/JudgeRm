#!/usr/bin/env bash
# train_hidden_state_prm.sh — K9 training pipeline for the hidden-state PRM.
#
# Waits for K2 extraction to finish (data/raw/hidden_states_r1_1.5b.npy stable
# for 2 polls in a row — no more growing), then trains MLP head with 5 seeds
# and writes comparison metrics into experiments/.
#
# Usage: ./scripts/train_hidden_state_prm.sh

set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source .venv/bin/activate
export PYTHONPATH="$(pwd)"

NPY="data/raw/hidden_states_r1_1.5b.npy"
IDX="data/raw/hidden_states_r1_1.5b_index.parquet"
TRAJ="data/raw/gsm8k_r1_10k.parquet"
MC="data/raw/step_labels_mc.parquet"
CKPT_DIR="checkpoints/hidden_state_prm"
OUT_CSV="experiments/hidden_state_prm_5seed.csv"
mkdir -p "$CKPT_DIR"

echo "==> Phase 1: wait for $NPY to stop growing"
LAST_SIZE=-1
STABLE_COUNT=0
while true; do
  if [ ! -f "$NPY" ]; then
    echo "  [$(date +%H:%M:%S)] waiting for file to appear"
    sleep 30
    continue
  fi
  SIZE=$(stat -f%z "$NPY" 2>/dev/null || stat -c%s "$NPY")
  if [ "$SIZE" -eq "$LAST_SIZE" ]; then
    STABLE_COUNT=$((STABLE_COUNT + 1))
    echo "  [$(date +%H:%M:%S)] size stable at $SIZE ($STABLE_COUNT/2)"
    if [ "$STABLE_COUNT" -ge 2 ]; then
      break
    fi
  else
    STABLE_COUNT=0
    echo "  [$(date +%H:%M:%S)] size now $SIZE (was $LAST_SIZE)"
  fi
  LAST_SIZE=$SIZE
  sleep 60
done
echo "  Phase 1 done. Final size: $LAST_SIZE bytes"

echo "==> Phase 2: train 5 seeds"
echo "seed,best_val_auc" > "$OUT_CSV"
: > "$OUT_CSV.log"
for SEED in 42 43 44 45 46; do
  echo "  -- seed $SEED --" | tee -a "$OUT_CSV.log"
  python -u judgerm/hidden_state_prm.py train \
    --hs-npy "$NPY" --index "$IDX" \
    --trajectories "$TRAJ" \
    --mc-labels "$MC" \
    --out-ckpt "$CKPT_DIR/seed_${SEED}.pt" \
    --seed "$SEED" --epochs 20 --batch-size 512 --lr 5e-5 --mlp-dim 256 \
    2>&1 | tee -a "$OUT_CSV.log" || echo "  (seed $SEED failed; continuing)"
  AUC=$(grep "Saved best checkpoint" "$OUT_CSV.log" | tail -1 | awk -F'val AUC ' '{print $2}' | tr -d ')' | awk '{print $1}')
  echo "$SEED,${AUC:-nan}" >> "$OUT_CSV"
done

echo ""
echo "==> Phase 3: summary"
python - <<PYEOF
import pandas as pd, numpy as np
df = pd.read_csv("$OUT_CSV")
df["best_val_auc"] = pd.to_numeric(df["best_val_auc"], errors="coerce")
aucs = df["best_val_auc"].dropna().values
if len(aucs) >= 1:
    print(f"  N seeds: {len(aucs)}")
    print(f"  Mean AUC: {aucs.mean():.4f}")
    print(f"  Std AUC:  {aucs.std():.4f}")
    print(f"  Range:    [{aucs.min():.4f}, {aucs.max():.4f}]")
PYEOF

echo "✅ Hidden-state PRM training done. See $OUT_CSV"
