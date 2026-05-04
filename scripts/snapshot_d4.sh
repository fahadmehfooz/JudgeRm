#!/bin/bash
# Day-4 snapshot bundle. Excludes large .npy files (referenced by path).
set -eu
cd /Users/fahadmehfooz/Desktop/JudgeRM
TS=$(date +%Y%m%d-%H%M%S)
OUT="experiments/snapshots/d4-mainsprint-${TS}"
mkdir -p "$OUT"

echo "Snapshotting to $OUT/"

# Day-4 CSVs / JSONs
for f in \
    experiments/threshold_sweep_ensemble_v2.csv \
    experiments/recalibration_v2_summary.json \
    experiments/ensemble_size_ablation.csv \
    experiments/ensemble_size_ablation_summary.csv \
    experiments/math_shepherd_baseline.csv \
    experiments/math_shepherd_baseline_summary.json \
    experiments/processbench_eval.csv \
    experiments/processbench_predictions.parquet \
    experiments/processbench_summary.json \
    experiments/reconstruction_recovery.csv \
    experiments/reconstruction_recovery_summary.json \
    experiments/cross_reasoner_math500_hard.csv \
    experiments/layer_ablation.csv \
    ; do
    [ -f "$f" ] && cp "$f" "$OUT/" && echo "  + $f"
done

# Documentation snapshot
cp RESULTS.md STATUS.md SPRINT_DAY4.md EXECUTIVE_SUMMARY.md "$OUT/" 2>/dev/null || true

# Day-4 figures
mkdir -p "$OUT/figs"
for f in paper/figs/fig_ensemble_size.pdf paper/figs/fig_layer_ablation.pdf; do
    [ -f "$f" ] && cp "$f" "$OUT/figs/"
done
# Updated controller figures (regenerated with new recovery rate)
for f in paper/figs/fig_cost_pareto_full_set.pdf paper/figs/fig_lr_vs_hidden_state_controller.pdf; do
    [ -f "$f" ] && cp "$f" "$OUT/figs/"
done

# Checkpoint references (don't copy weights; just record paths + sizes)
ls -la checkpoints/_t4_ensemble_size/ checkpoints/hidden_state_prm_ensemble_recal/ \
    checkpoints/_t6_layers/ 2>/dev/null > "$OUT/checkpoints_index.txt" || true

# Dataset index (don't copy npy files; record paths)
ls -la data/raw/ > "$OUT/data_raw_index.txt"

echo
echo "Snapshot contents:"
ls -la "$OUT"
echo
echo "Total size:"
du -sh "$OUT"
