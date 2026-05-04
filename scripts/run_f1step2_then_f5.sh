#!/bin/zsh
# Run F1 step 2 (reciprocal eval) then F5 (Skywork) sequentially.
# Both load 7B models on MPS so cannot run concurrently.
# Boost their priority with taskpolicy -B once they hit transformers import.
set -e
cd /Users/fahadmehfooz/Desktop/JudgeRM

echo "=== $(date) Launching F1 step 2 (reciprocal eval) ===" 1>&2
nohup .venv/bin/python -u scripts/reciprocal_math_shepherd_eval.py > logs/reciprocal_eval.log 2>&1 &
PID1=$!
disown
sleep 30
taskpolicy -B -t 0 -l 0 -p $PID1 2>&1
echo "=== F1 step 2 PID $PID1 boosted ===" 1>&2

# Periodic re-boost in case the process gets re-throttled
for i in 1 2 3 4 5 6 7 8 9 10; do
  if kill -0 $PID1 2>/dev/null; then
    sleep 60
    taskpolicy -B -t 0 -l 0 -p $PID1 2>&1
  else
    break
  fi
done

wait $PID1 2>/dev/null
echo "=== $(date) F1 step 2 done. Launching F5 (Skywork) ===" 1>&2

nohup .venv/bin/python -u scripts/eval_skywork_prm_baseline.py > logs/skywork.log 2>&1 &
PID2=$!
disown
sleep 30
taskpolicy -B -t 0 -l 0 -p $PID2 2>&1
echo "=== F5 PID $PID2 boosted ===" 1>&2

for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  if kill -0 $PID2 2>/dev/null; then
    sleep 60
    taskpolicy -B -t 0 -l 0 -p $PID2 2>&1
  else
    break
  fi
done

wait $PID2 2>/dev/null
echo "=== $(date) F5 done. ALL_REMAINING_DONE ===" 1>&2
