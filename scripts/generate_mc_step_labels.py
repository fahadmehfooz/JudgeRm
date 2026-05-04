"""Generate Math-Shepherd-style MC-rollout step labels for a trajectory file.

Usage (after warming the reasoning model on Azure):

    export VLLM_BASE_URL="https://mlops-vllm.<...>.azurecontainerapps.io/v1"
    python scripts/generate_mc_step_labels.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --output data/raw/step_labels_mc.parquet \\
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
        --k 4 --temperature 0.8 --max-tokens 1024 \\
        --concurrency 4 --trajectory-limit 300

Resumable: skips (problem_id, trajectory_id, step_id) already labeled at
the current MC_VERSION.

Cost note: each step costs K rollouts. A 300-trajectory × 17-mean-step run
with K=4 = ~20K rollouts. At R1-Distill-1.5B / T4 throughput that's ~1-2 hrs.
Plan accordingly against PAPER_PLAN Day 1 budget.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

from judgerm.step_labels_mc import (
    MC_VERSION,
    completed_step_keys,
    label_trajectory,
    save_mc_labels,
)


DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", required=True, type=Path,
                   help="Parquet from generate_trajectories.py")
    p.add_argument("--output", required=True, type=Path,
                   help="Parquet to append MC labels into (resumable)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--vllm-url", default=None, help="Overrides VLLM_BASE_URL")
    p.add_argument("--k", type=int, default=4, help="Rollouts per step")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--concurrency", type=int, default=4,
                   help="Parallel step-rollouts per trajectory")
    p.add_argument("--trajectory-limit", type=int, default=None,
                   help="Cap number of trajectories processed this run")
    p.add_argument("--step-limit", type=int, default=None,
                   help="Cap number of steps labeled per trajectory")
    p.add_argument("--timeout-s", type=float, default=300.0)
    p.add_argument("--save-every", type=int, default=10,
                   help="Flush to parquet after every N trajectories")
    return p.parse_args()


async def run(args: argparse.Namespace) -> int:
    load_dotenv()

    vllm_url = args.vllm_url or os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        print("ERROR: set VLLM_BASE_URL env var or pass --vllm-url", file=sys.stderr)
        return 2

    client = AsyncOpenAI(base_url=vllm_url, api_key="EMPTY", timeout=args.timeout_s)

    trajs_df = pd.read_parquet(args.trajectories)
    if args.trajectory_limit:
        trajs_df = trajs_df.head(args.trajectory_limit)

    done = completed_step_keys(args.output)
    print(f"Loaded {len(trajs_df)} trajectories from {args.trajectories}")
    print(f"Already labeled (at {MC_VERSION}): {len(done)} (problem, traj, step) keys")
    print(f"Model: {args.model}  K={args.k}  T={args.temperature}  max_tokens={args.max_tokens}")
    print(f"Endpoint: {vllm_url}")

    batch_since_flush: list = []
    trajs_processed = 0
    trajs_since_flush = 0

    t0 = time.time()
    for _, row in trajs_df.iterrows():
        trajectory_row = row.to_dict()
        # Fast-skip trajectories whose steps are all already labeled at this
        # version — avoids per-step HTTP cost entirely. (`steps` arrives as a
        # numpy array from parquet, so avoid truthiness checks on it.)
        steps_arr = trajectory_row.get("steps")
        n_steps = 0 if steps_arr is None else len(steps_arr)
        if args.step_limit:
            n_steps = min(n_steps, args.step_limit)
        pid = trajectory_row["problem_id"]
        tid = int(trajectory_row["trajectory_id"])
        if all((pid, tid, s) in done for s in range(n_steps)):
            continue

        labels = await label_trajectory(
            client, args.model, trajectory_row,
            k=args.k,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            step_limit=args.step_limit,
        )
        # Filter out steps already labeled at this version.
        labels = [l for l in labels if (l.problem_id, l.trajectory_id, l.step_id) not in done]
        batch_since_flush.extend(labels)
        trajs_processed += 1
        trajs_since_flush += 1
        done.update({(l.problem_id, l.trajectory_id, l.step_id) for l in labels})

        if trajs_since_flush >= args.save_every:
            save_mc_labels(batch_since_flush, args.output)
            elapsed = time.time() - t0
            rate = trajs_processed / elapsed * 60 if elapsed > 0 else 0
            print(f"  [flush] trajs={trajs_processed} new_rows={len(batch_since_flush)} "
                  f"rate={rate:.1f} traj/min  out={args.output}")
            batch_since_flush = []
            trajs_since_flush = 0

    # Final flush.
    if batch_since_flush:
        save_mc_labels(batch_since_flush, args.output)

    elapsed = time.time() - t0
    print(f"\n✅ Done. Processed {trajs_processed} trajectories in {elapsed:.0f}s → {args.output}")
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
