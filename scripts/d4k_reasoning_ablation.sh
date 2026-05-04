#!/usr/bin/env bash
# d4k_reasoning_ablation.sh — D4-K: prove the method generalizes across
# reasoning models. Uses Mistral-7B-Instruct as 2nd reasoning model
# (different family from R1-Distill-Qwen). Generates ~500 GSM8K trajectories,
# judges with Qwen-7B, trains calibrator, compares to R1-Distill baseline.
#
# Pre-req: auto_pipeline.sh has finished. Azure App should currently serve
# the Qwen judge model. We swap to reasoning, generate, swap back, judge.
#
# Usage: ./scripts/d4k_reasoning_ablation.sh
set -euo pipefail

REASONING_MODEL="solidrust/Mistral-7B-Instruct-v0.3-AWQ"
JUDGE_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
N_PROBLEMS=250
N_SAMPLES=2
TRAJ_OUT="data/raw/d4k_mistral_reasoning.parquet"
JUDGE_OUT="data/raw/d4k_mistral_qwen_judgments.parquet"
CAL_OUT="checkpoints/calibrator_d4k_mistral.joblib"

cd "$(dirname "$(realpath "$0")")/.."
source .venv/bin/activate
export PYTHONPATH="$(pwd)"
export VLLM_BASE_URL="https://mlops-vllm.<...>.azurecontainerapps.io/v1"
export VLLM_API_KEY="EMPTY"

# ---------------------------------------------------------------------------
echo "==> Phase D4K-1: swap to Mistral-7B reasoning model"
bash scripts/swap_model.sh "$REASONING_MODEL" 4096

# ---------------------------------------------------------------------------
echo "==> Phase D4K-2: generate $((N_PROBLEMS * N_SAMPLES)) trajectories"
python scripts/generate_trajectories.py \
  --dataset gsm8k --split train \
  --n-problems "$N_PROBLEMS" --n-samples "$N_SAMPLES" \
  --model "$REASONING_MODEL" \
  --output "$TRAJ_OUT" \
  --concurrency 8 --temperature 0.7 --max-tokens 2048 \
  --save-every 50

# ---------------------------------------------------------------------------
echo "==> Phase D4K-3: swap back to Qwen judge"
bash scripts/swap_model.sh "$JUDGE_MODEL" 4096

# ---------------------------------------------------------------------------
echo "==> Phase D4K-4: judge the Mistral-generated trajectories"
python scripts/judge_trajectories.py \
  --trajectories "$TRAJ_OUT" \
  --output "$JUDGE_OUT" \
  --judge-name qwen --judge-model "$JUDGE_MODEL" \
  --concurrency 16 --save-every 200

# ---------------------------------------------------------------------------
echo "==> Phase D4K-5: train calibrator on Mistral-generated data"
python scripts/train_prm.py \
  --trajectories "$TRAJ_OUT" \
  --judgments "$JUDGE_OUT" \
  --output "$CAL_OUT"

# ---------------------------------------------------------------------------
echo "==> Phase D4K-6: cross-model controller eval"
python -c "
import pandas as pd
from judgerm.calibration import Calibrator
from judgerm.eval_validation import validate_early_stop, summarize_early_stop

# Load BOTH datasets and evaluate the same calibrator on each.
r1_traj = pd.read_parquet('data/raw/gsm8k_r1_10k.parquet')
r1_judge = pd.read_parquet('data/raw/gsm8k_r1_10k_qwen_judgments.parquet')

mistral_traj = pd.read_parquet('$TRAJ_OUT')
mistral_judge = pd.read_parquet('$JUDGE_OUT')

cal_r1 = Calibrator.load('checkpoints/calibrator_d1.joblib')  # trained on R1-Distill data
cal_mistral = Calibrator.load('$CAL_OUT')                     # trained on Mistral data

rows = []
for cal_name, cal in [('R1-trained', cal_r1), ('Mistral-trained', cal_mistral)]:
    for ds_name, traj, judge in [
        ('R1-Distill-Qwen-1.5B', r1_traj, r1_judge),
        ('Mistral-7B-Instruct',  mistral_traj, mistral_judge),
    ]:
        df = validate_early_stop(traj, judge, cal, threshold=0.8, stability_window=2)
        s = summarize_early_stop(df)
        rows.append({
            'calibrator': cal_name,
            'reasoning_model': ds_name,
            **{k: v for k, v in s.items() if isinstance(v, (int, float))}
        })
out = pd.DataFrame(rows)
out.to_csv('experiments/d4k_cross_model_controller.csv', index=False)
print(out[['calibrator','reasoning_model','n','full_accuracy','mean_tokens_saved_on_stopped','full_accuracy_on_stopped']].to_string(index=False))
"

# ---------------------------------------------------------------------------
echo "==> Phase D4K-7: snapshot + summary"
bash scripts/snapshot_results.sh

echo ""
echo "✅ D4-K done. Results in experiments/d4k_cross_model_controller.csv"
echo "   Cool down when done: bash ~/Desktop/mlops-azure-demo/infra/cool.sh"
