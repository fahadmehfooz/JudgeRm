"""Generate reasoning trajectories against a deployed vLLM endpoint.

Usage (after `./infra/warm.sh` in mlops-azure-demo/):

    export VLLM_BASE_URL="https://mlops-vllm.thankfulground-739a0387.eastus.azurecontainerapps.io/v1"
    python scripts/generate_trajectories.py \\
        --n-problems 10 --n-samples 3 \\
        --output data/raw/gsm8k_smoke.parquet

Resumable: dedup is handled in save_trajectories (by problem_id + trajectory_id).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from judgerm.trajectories import (
    generate_trajectories,
    load_gsm8k,
    load_math,
    save_trajectories,
)

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "math"])
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--n-problems", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=3, help="Trajectories per problem")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--vllm-url", default=None, help="Overrides VLLM_BASE_URL")
    p.add_argument("--output", required=True, help="Parquet output path")
    p.add_argument("--concurrency", type=int, default=4,
                   help="Max concurrent requests to vLLM")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout-s", type=float, default=300.0,
                   help="Per-request timeout (seconds); raise for cold starts")
    return p.parse_args()


async def run(args: argparse.Namespace) -> int:
    load_dotenv()

    vllm_url = args.vllm_url or os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        print("ERROR: set VLLM_BASE_URL env var or pass --vllm-url", file=sys.stderr)
        return 2

    client = AsyncOpenAI(base_url=vllm_url, api_key="EMPTY", timeout=args.timeout_s)

    if args.dataset == "gsm8k":
        problems = load_gsm8k(split=args.split, n=args.n_problems)
    elif args.dataset == "math":
        problems = load_math(split=args.split, n=args.n_problems)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    total = len(problems) * args.n_samples
    print(f"Loaded {len(problems)} problems from {args.dataset}/{args.split}")
    print(f"Generating {args.n_samples} trajectories each → {total} total")
    print(f"Model:       {args.model}")
    print(f"Endpoint:    {vllm_url}")
    print(f"Concurrency: {args.concurrency}")

    trajs = await generate_trajectories(
        client,
        args.model,
        problems,
        n_samples_per_problem=args.n_samples,
        concurrency=args.concurrency,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    out_path = Path(args.output)
    save_trajectories(trajs, out_path)
    print(f"\n✅ Saved {len(trajs)} trajectories → {out_path}")

    # Quick stats for smoke-test sanity check
    if trajs:
        n_answered = sum(1 for t in trajs if t.final_answer)
        n_correct = sum(1 for t in trajs if t.final_answer == t.gold_answer)
        mean_steps = sum(t.n_steps for t in trajs) / len(trajs)
        n_zero_steps = sum(1 for t in trajs if t.n_steps == 0)
        print(f"   Answered:    {n_answered}/{len(trajs)}")
        print(f"   Correct:     {n_correct}/{len(trajs)} ({100*n_correct/len(trajs):.0f}%)")
        print(f"   Mean steps:  {mean_steps:.1f}")
        print(f"   Zero-step:   {n_zero_steps}  (indicates parsing/segmentation issues)")

    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
