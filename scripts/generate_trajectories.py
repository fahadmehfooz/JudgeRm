"""Generate reasoning trajectories against a deployed vLLM endpoint.

Usage (after `./infra/warm.sh` in mlops-azure-demo/):

    export VLLM_BASE_URL="https://mlops-vllm.<...>.azurecontainerapps.io/v1"
    python scripts/generate_trajectories.py \\
        --n-problems 5000 --n-samples 2 \\
        --output data/raw/gsm8k_r1_10k.parquet \\
        --save-every 50

Resumable + crash-safe:
  - `completed_ids(output)` is read at startup; already-done (problem, traj)
    pairs are *never sent* to the endpoint (not just deduped after).
  - The script flushes to parquet every `--save-every` completions — a crash
    at hour 2 of a 3-hour run costs you at most 50 trajectories, not 3000.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from judgerm.trajectories import (
    Trajectory,
    completed_ids,
    generate_trajectories_streaming,
    load_gsm8k,
    load_humaneval,
    load_math,
    load_mmlu_pro_math,
    save_trajectories,
)

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--dataset", default="gsm8k",
                   choices=["gsm8k", "math", "humaneval", "mmlu_pro_math"])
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
    p.add_argument("--save-every", type=int, default=50,
                   help="Flush to parquet after every N completed trajectories")
    p.add_argument("--api-key-env", default=None,
                   help="Name of env var holding the API key (default: use 'EMPTY' for self-hosted vLLM)")
    return p.parse_args()


async def run(args: argparse.Namespace) -> int:
    load_dotenv()

    vllm_url = args.vllm_url or os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        print("ERROR: set VLLM_BASE_URL env var or pass --vllm-url", file=sys.stderr)
        return 2

    api_key = "EMPTY"
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(f"ERROR: --api-key-env {args.api_key_env} is unset or empty", file=sys.stderr)
            return 2
    client = AsyncOpenAI(base_url=vllm_url, api_key=api_key, timeout=args.timeout_s)

    if args.dataset == "gsm8k":
        problems = load_gsm8k(split=args.split, n=args.n_problems)
    elif args.dataset == "math":
        problems = load_math(split=args.split, n=args.n_problems)
    elif args.dataset == "humaneval":
        problems = load_humaneval(n=args.n_problems)
    elif args.dataset == "mmlu_pro_math":
        problems = load_mmlu_pro_math(n=args.n_problems, split=args.split)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    out_path = Path(args.output)
    already_done = completed_ids(out_path)
    total = len(problems) * args.n_samples
    remaining = total - sum(
        1 for p in problems for tid in range(args.n_samples)
        if (p.problem_id, tid) in already_done
    )

    print(f"Loaded {len(problems)} problems from {args.dataset}/{args.split}")
    print(f"Generating {args.n_samples} trajectories each → {total} total")
    print(f"Already on disk: {len(already_done)} — {remaining} remaining this run")
    print(f"Model:       {args.model}")
    print(f"Endpoint:    {vllm_url}")
    print(f"Concurrency: {args.concurrency}  save_every={args.save_every}")

    if remaining == 0:
        print("Nothing to do. Exiting.")
        return 0

    # Streaming flush buffer. Gets drained every `save_every` completions.
    buf: list[Trajectory] = []
    stats = {"done": 0, "last_flush": time.time(), "t0": time.time()}

    def _on_complete(t: Trajectory) -> None:
        buf.append(t)
        stats["done"] += 1
        if len(buf) >= args.save_every:
            save_trajectories(buf, out_path)
            elapsed = time.time() - stats["t0"]
            rate = stats["done"] / elapsed * 60 if elapsed > 0 else 0
            eta_min = (remaining - stats["done"]) / max(rate, 1e-9)
            print(
                f"  [flush] done={stats['done']}/{remaining}  "
                f"rate={rate:.1f}/min  eta={eta_min:.1f}min  → {out_path}"
            )
            buf.clear()
            stats["last_flush"] = time.time()

    try:
        await generate_trajectories_streaming(
            client,
            args.model,
            problems,
            n_samples_per_problem=args.n_samples,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            on_complete=_on_complete,
            skip_keys=already_done,
        )
    finally:
        # Final flush — even on KeyboardInterrupt / exception, don't drop
        # the work that already landed in memory.
        if buf:
            save_trajectories(buf, out_path)
            print(f"  [final-flush] {len(buf)} remaining rows → {out_path}")

    # Summary
    from judgerm.trajectories import load_trajectories
    df = load_trajectories(out_path)
    print(f"\n✅ File now holds {len(df)} trajectories total → {out_path}")

    if len(df) > 0:
        n_answered = int((df["final_answer"].astype(str).str.len() > 0).sum())
        correct_mask = (
            df["final_answer"].astype(str).str.strip()
            == df["gold_answer"].astype(str).str.strip()
        )
        n_correct = int(correct_mask.sum())
        mean_steps = float(df["steps"].apply(len).mean())
        n_zero_steps = int((df["steps"].apply(len) == 0).sum())
        print(f"   Answered:    {n_answered}/{len(df)}")
        print(f"   Correct:     {n_correct}/{len(df)} ({100*n_correct/len(df):.1f}%)")
        print(f"   Mean steps:  {mean_steps:.1f}")
        print(f"   Zero-step:   {n_zero_steps}  (parsing/segmentation issues)")

    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
