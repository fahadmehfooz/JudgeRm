#!/bin/zsh
# Run F6 -> F7 -> F1 -> F5 sequentially after F8 finishes.
# Each script uses MPS heavily; running them sequentially avoids
# disk-IO and MPS-lock contention seen with concurrent launches.
set -e
cd /Users/fahadmehfooz/Desktop/JudgeRM

echo "=== $(date) Waiting for F8 (ablation_loss) to finish ===" 1>&2
until [ -s experiments/ablation_loss_function.csv ] && grep -q "huber" experiments/ablation_loss_function.csv 2>/dev/null; do sleep 30; done
echo "=== $(date) F8 done. Launching F6 (data scale) ===" 1>&2

.venv/bin/python -u scripts/ablation_data_scale.py > logs/ablation_data_scale.log 2>&1
echo "=== $(date) F6 done. Launching F7 (layer ablation) ===" 1>&2

.venv/bin/python -u scripts/layer_ablation_5seed_full.py > logs/layer_ablation.log 2>&1
echo "=== $(date) F7 done. Launching F1 (Mistral HS extraction) ===" 1>&2

.venv/bin/python -u scripts/extract_hs_mistral_for_reciprocal.py > logs/extract_hs_mistral.log 2>&1
echo "=== $(date) F1 step1 done. Launching F1 step2 (reciprocal eval) ===" 1>&2

.venv/bin/python -u scripts/reciprocal_math_shepherd_eval.py > logs/reciprocal_eval.log 2>&1
echo "=== $(date) F1 done. Launching F5 (Skywork) ===" 1>&2

.venv/bin/python -u scripts/eval_skywork_prm_baseline.py > logs/skywork.log 2>&1
echo "=== $(date) ALL_REMAINING_DONE ===" 1>&2
