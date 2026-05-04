#!/usr/bin/env bash
# Freeze current data + checkpoints + experiments into a timestamped snapshot.
# Run this any time you want a "we'd ship this if time ran out" checkpoint.
set -euo pipefail

cd "$(dirname "$(realpath "$0")")/.."
TS=$(date +%Y%m%d-%H%M%S)
SNAP="experiments/snapshots/$TS"
mkdir -p "$SNAP"/{data,checkpoints,experiments,logs}

# Data — parquets only (raw text already in repo via gitignored data/raw/).
for f in data/raw/*.parquet; do
  [ -f "$f" ] && cp "$f" "$SNAP/data/" || true
done

# Checkpoints — joblib + pt heads.
for f in checkpoints/*.joblib checkpoints/*.pt; do
  [ -f "$f" ] && cp "$f" "$SNAP/checkpoints/" || true
done

# Experiments — CSVs + JSONs.
for f in experiments/*.csv experiments/*.json; do
  [ -f "$f" ] && cp "$f" "$SNAP/experiments/" || true
done

# Recent logs.
for f in logs/*.log; do
  [ -f "$f" ] && cp "$f" "$SNAP/logs/" || true
done

# Manifest with row counts.
{
  echo "# JudgeRM snapshot — $TS"
  echo ""
  echo "## Data row counts"
  for f in "$SNAP"/data/*.parquet; do
    [ -f "$f" ] || continue
    n=$(python -c "import pandas as pd; print(len(pd.read_parquet('$f')))" 2>/dev/null || echo "?")
    echo "- $(basename $f): $n rows"
  done
  echo ""
  echo "## Checkpoints"
  ls -lh "$SNAP/checkpoints/" 2>/dev/null | awk 'NR>1 {print "- " $9 " (" $5 ")"}'
  echo ""
  echo "## Experiments"
  ls -lh "$SNAP/experiments/" 2>/dev/null | awk 'NR>1 {print "- " $9 " (" $5 ")"}'
  echo ""
  echo "## Git head"
  git rev-parse HEAD 2>/dev/null || echo "(no git)"
  git status --short 2>/dev/null || true
} > "$SNAP/MANIFEST.md"

echo "✅ Snapshot at $SNAP"
ls "$SNAP"
