#!/usr/bin/env bash
# Launch the streaming endpoint locally + run the 100-query smoke test.
# Assumes Azure is currently serving REASONING_MODEL (and we use it as judge too
# for the smoke since it's already up).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."

export VLLM_BASE_URL="https://mlops-vllm.<...>.azurecontainerapps.io/v1"
export REASONING_MODEL="${REASONING_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
# For the smoke we judge with the same model (proof of streaming infrastructure;
# real paper numbers use Qwen judge from auto_pipeline).
export JUDGE_MODEL="${JUDGE_MODEL:-$REASONING_MODEL}"
export CALIBRATOR_PATH="${CALIBRATOR_PATH:-checkpoints/calibrator_d1.joblib}"
export PYTHONPATH="$(pwd)"

source .venv/bin/activate

# 1. Start uvicorn in background.
echo "==> Starting uvicorn streaming server on :8080..."
uvicorn serving.reason_stream_server:app --host 127.0.0.1 --port 8080 \
  > logs/stream_server.log 2>&1 &
SERVER_PID=$!
echo "    server PID $SERVER_PID"

# 2. Wait for the server to return HTTP 200 on /health (not just any response).
echo "==> Waiting for server health (require 200)..."
for i in {1..30}; do
  CODE=$(curl -s --max-time 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8080/health 2>/dev/null || echo "000")
  if [ "$CODE" = "200" ]; then echo "    server healthy (200) after $((i*2))s"; break; fi
  sleep 2
done

# 3. Fire the smoke client.
echo "==> Running 100-query smoke (concurrency=4, threshold=0.85)..."
python scripts/stream_reason_smoke.py \
  --server-url http://127.0.0.1:8080 \
  --n 100 --concurrency 4 \
  --threshold 0.85 \
  --output experiments/stream_smoke.csv

# 4. Stop the server.
echo "==> Stopping server..."
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

echo "✅ Streaming smoke complete. Server log: logs/stream_server.log"
echo "    Results: experiments/stream_smoke.csv"
