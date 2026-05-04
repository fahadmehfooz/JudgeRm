#!/usr/bin/env bash
# Wait for HumanEval HS extraction to finish, then run controller eval.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source .venv/bin/activate
export PYTHONPATH="$(pwd)"

NPY="data/raw/hidden_states_humaneval_via_r1_1.5b.npy"

LAST=-1; STABLE=0
while true; do
  if [ ! -f "$NPY" ]; then sleep 30; continue; fi
  S=$(stat -f%z "$NPY" 2>/dev/null || stat -c%s "$NPY")
  if [ "$S" -eq "$LAST" ]; then
    STABLE=$((STABLE+1))
    if [ $STABLE -ge 2 ]; then break; fi
  else STABLE=0; fi
  echo "  [$(date +%H:%M:%S)] HumanEval HS size=$S, stable=$STABLE"
  LAST=$S
  sleep 30
done

echo "==> HS extraction stable. Running controller eval with K9 PRM (seed 42)..."
python scripts/eval_prm_on_other_reasoner.py \
  --traj data/raw/humaneval_r1.parquet \
  --hs-npy data/raw/hidden_states_humaneval_via_r1_1.5b.npy \
  --hs-index data/raw/hidden_states_humaneval_via_r1_1.5b_index.parquet \
  --reasoner-name "HumanEval R1-Distill-1.5B (HS PRM)" \
  --output experiments/humaneval_hs_prm_controller.csv

echo "==> Joining with code-exec results for pass@1 lift..."
python - <<PYEOF
import pandas as pd
hs = pd.read_csv("experiments/humaneval_hs_prm_controller.csv")
print(hs.to_string(index=False))
PYEOF
echo "✅ HumanEval HS-PRM controller eval done"
