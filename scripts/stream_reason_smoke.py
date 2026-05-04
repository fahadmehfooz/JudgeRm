"""Live test client for serving/reason_stream_server.py.

Fires N concurrent /v1/reason_stream queries against the deployed FastAPI
server and reports latency + savings statistics. This is the "≥100 live
queries verified" benchmark the paper claims.

Usage:
    # Start server (separate terminal):
    export VLLM_BASE_URL=https://...
    export REASONING_MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
    export JUDGE_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
    export CALIBRATOR_PATH=checkpoints/calibrator.joblib
    uvicorn serving.reason_stream_server:app --host 0.0.0.0 --port 8080 &

    # Run smoke (this script):
    python scripts/stream_reason_smoke.py --n 100 --concurrency 8 \\
        --server-url http://localhost:8080 \\
        --output experiments/stream_smoke.csv
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from judgerm.trajectories import load_gsm8k


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-url", default="http://localhost:8080")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout-s", type=float, default=300.0)
    p.add_argument("--output", default="experiments/stream_smoke.csv")
    return p.parse_args()


async def _one_request(client: httpx.AsyncClient, url: str, problem: dict, args) -> dict:
    payload = {
        "problem": problem["problem_text"],
        "threshold": args.threshold,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    t0 = time.perf_counter()
    try:
        r = await client.post(f"{url}/v1/reason_stream", json=payload, timeout=args.timeout_s)
        r.raise_for_status()
        body = r.json()
        elapsed = time.perf_counter() - t0
        gold = problem["gold_answer"].strip()
        pred = str(body.get("final_answer", "")).strip()
        return {
            "problem_id": problem["problem_id"],
            "ok": True,
            "elapsed": elapsed,
            "stopped_early": body.get("stopped_early"),
            "final_answer": pred,
            "final_answer_source": body.get("final_answer_source"),
            "gold_answer": gold,
            "correct": pred == gold,
            "streamed_tokens": body.get("streamed_tokens"),
            "tokens_used_total": body.get("tokens_used_total"),
            "estimated_full_tokens": body.get("estimated_full_tokens"),
            "tokens_saved_ratio": body.get("tokens_saved_ratio"),
            "n_steps": len(body.get("steps", [])),
            "stopped_at_step": body.get("stopped_at_step"),
        }
    except Exception as e:
        return {
            "problem_id": problem["problem_id"],
            "ok": False,
            "elapsed": time.perf_counter() - t0,
            "error": f"{type(e).__name__}: {e}",
        }


async def run(args: argparse.Namespace) -> int:
    problems = load_gsm8k(split="test", n=args.n)
    print(f"Loaded {len(problems)} GSM8K test problems")
    print(f"Server: {args.server_url}")
    print(f"Concurrency: {args.concurrency}  threshold: {args.threshold}")

    sem = asyncio.Semaphore(args.concurrency)
    rows: list[dict] = []
    t0 = time.time()

    async def _bounded(p):
        async with sem:
            return await _one_request(client, args.server_url, p.__dict__, args)

    async with httpx.AsyncClient(timeout=args.timeout_s) as client:
        tasks = [_bounded(p) for p in problems]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            r = await fut
            rows.append(r)
            if i % 10 == 0 or i == len(problems):
                done = sum(1 for r in rows if r.get("ok"))
                print(f"  [{i}/{len(problems)}] ok={done}  elapsed={time.time()-t0:.0f}s")

    df = pd.DataFrame(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    ok = df[df["ok"] == True]  # noqa: E712
    print(f"\n=== Results — {len(df)} requests ===")
    print(f"  Success rate:       {len(ok)/len(df):.1%}")
    if len(ok):
        lat = ok["elapsed"]
        print(f"  Latency p50/p95:    {np.percentile(lat, 50):.2f}s / {np.percentile(lat, 95):.2f}s")
        print(f"  Accuracy:           {ok['correct'].mean():.1%}")
        print(f"  Stopped early:      {ok['stopped_early'].mean():.1%}")
        if ok['tokens_saved_ratio'].notna().any():
            print(f"  Mean tokens saved:  {ok['tokens_saved_ratio'].mean():.1%}")
    print(f"\n✅ Saved → {args.output}")
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
