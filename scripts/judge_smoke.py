"""Judge every step of every trajectory with a single judge model.

For the R1.5 smoke test we use one judge (Qwen2.5-7B-Instruct-AWQ) to verify
the judge pipeline end-to-end. The full ensemble (Qwen + Llama + Mistral) is
a later step — we cycle judges on the same Container App in later runs.

Usage:

    export VLLM_BASE_URL="https://mlops-vllm.thankfulground-739a0387.eastus.azurecontainerapps.io/v1"
    python scripts/judge_smoke.py \\
        --trajectories data/raw/gsm8k_smoke.parquet \\
        --output data/raw/gsm8k_smoke_judgments.parquet \\
        --judge-name qwen-awq \\
        --judge-model Qwen/Qwen2.5-7B-Instruct-AWQ \\
        --concurrency 8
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

from judgerm.judges import Judge, JudgeConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True, help="Input parquet from generate_trajectories")
    p.add_argument("--output", required=True, help="Where to write judgment parquet")
    p.add_argument("--judge-name", default="qwen-awq", help="Short tag for this judge")
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-7B-Instruct-AWQ",
                   help="Model string as served by vLLM")
    p.add_argument("--vllm-url", default=None, help="Overrides VLLM_BASE_URL")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit-trajectories", type=int, default=None,
                   help="Optional: cap number of trajectories for a faster smoke test")
    p.add_argument("--merge-system", action="store_true",
                   help="Fold system prompt into user message (needed for Mistral)")
    return p.parse_args()


async def run(args: argparse.Namespace) -> int:
    load_dotenv()

    vllm_url = args.vllm_url or os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        print("ERROR: set VLLM_BASE_URL or pass --vllm-url", file=sys.stderr)
        return 2

    df = pd.read_parquet(args.trajectories)
    if args.limit_trajectories:
        df = df.head(args.limit_trajectories)

    print(f"Loaded {len(df)} trajectories from {args.trajectories}")

    # Build the per-step work list: each (problem_id, trajectory_id, step_id, step_text, prior_steps)
    work_items = []
    for _, row in df.iterrows():
        steps = list(row.steps)
        for step_idx, step_text in enumerate(steps):
            work_items.append({
                "problem_id": row.problem_id,
                "trajectory_id": int(row.trajectory_id),
                "problem_text": row.problem_text,
                "step_id": step_idx,
                "step_text": step_text,
                "prior_steps": steps[:step_idx],
            })

    total_steps = len(work_items)
    print(f"Total steps to judge: {total_steps}")

    cfg = JudgeConfig(
        name=args.judge_name,
        model=args.judge_model,
        base_url=vllm_url,
        api_key="EMPTY",
        merge_system_into_user=args.merge_system,
    )
    judge = Judge(cfg)

    sem = asyncio.Semaphore(args.concurrency)

    async def _judge_one(item: dict) -> dict:
        async with sem:
            try:
                verdict = await judge.judge_step(
                    problem=item["problem_text"],
                    prior_steps=item["prior_steps"],
                    current_step=item["step_text"],
                )
            except Exception as e:
                print(f"[err] {item['problem_id']}/{item['trajectory_id']}/{item['step_id']}: {e}")
                verdict = None

            return {
                "problem_id": item["problem_id"],
                "trajectory_id": item["trajectory_id"],
                "step_id": item["step_id"],
                "step_text": item["step_text"],
                "judge_name": cfg.name,
                "judge_model": cfg.model,
                "rating": verdict.rating if verdict else None,
                "score": verdict.score if verdict else None,
                "rationale": verdict.rationale if verdict else None,
            }

    t0 = time.perf_counter()
    rows = await asyncio.gather(*(_judge_one(it) for it in work_items))
    elapsed = time.perf_counter() - t0

    out_df = pd.DataFrame(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)

    # Stats
    n_succeeded = int(out_df["rating"].notna().sum())
    n_failed = total_steps - n_succeeded
    avg_rating = out_df["rating"].mean()
    rate = total_steps / elapsed if elapsed > 0 else 0

    print()
    print(f"✅ Saved {len(out_df)} judgments → {out_path}")
    print(f"   Succeeded:       {n_succeeded}/{total_steps}")
    print(f"   Failed parsing:  {n_failed}/{total_steps}")
    print(f"   Avg rating:      {avg_rating:.2f}  (1-5 scale; >3 means judges lean positive)")
    print(f"   Elapsed:         {elapsed:.1f}s  ({rate:.1f} judgments/sec)")

    # Rating distribution
    if n_succeeded:
        print("\n   Rating distribution:")
        for r in [1, 2, 3, 4, 5]:
            count = int((out_df["rating"] == r).sum())
            bar = "█" * (count * 40 // max(1, n_succeeded))
            print(f"     {r}: {count:4d}  {bar}")

    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
