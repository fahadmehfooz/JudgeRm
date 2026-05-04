"""Groq-specific judge runner with `response_format=json_object` for high
parse rate. The generic judge_trajectories.py + Llama-3.3-70B got 14% parsed;
this should hit >95%.

Usage:
    python scripts/groq_judge_v2.py \\
        --trajectories data/raw/gsm8k_r1_scaled.parquet \\
        --output data/raw/gsm8k_groq_llama70b_v2_judgments.parquet \\
        --model llama-3.3-70b-versatile \\
        --concurrency 2 --limit-trajectories 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

from judgerm.judges import JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE, _format_prior_steps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", default="llama-3.3-70b-versatile")
    p.add_argument("--judge-name", default="groq-llama70b-v2")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--limit-trajectories", type=int, default=None)
    p.add_argument("--save-every", type=int, default=200)
    return p.parse_args()


def _flush(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["problem_id", "trajectory_id", "step_id", "judge_name"],
            keep="last",
        )
        combined.to_parquet(path, index=False)
    else:
        new_df.to_parquet(path, index=False)


async def run(args: argparse.Namespace) -> int:
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: set GROQ_API_KEY in env or .env", file=sys.stderr)
        return 2

    client = AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        timeout=60.0,
    )

    traj_df = pd.read_parquet(args.trajectories)
    if args.limit_trajectories:
        traj_df = traj_df.head(args.limit_trajectories)

    # Resume support: skip step keys already done at this judge_name.
    done: set = set()
    if args.output.exists():
        prev = pd.read_parquet(args.output)
        prev_me = prev[prev.get("judge_name", "") == args.judge_name]
        done = {(r.problem_id, int(r.trajectory_id), int(r.step_id)) for r in prev_me.itertuples()}

    work: list[dict] = []
    for _, row in traj_df.iterrows():
        steps = list(row["steps"])
        for step_idx, step_text in enumerate(steps):
            if (row["problem_id"], int(row["trajectory_id"]), step_idx) in done:
                continue
            work.append({
                "problem_id": row["problem_id"],
                "trajectory_id": int(row["trajectory_id"]),
                "problem_text": row["problem_text"],
                "step_id": step_idx,
                "step_text": step_text,
                "prior_steps": steps[:step_idx],
            })

    print(f"Loaded {len(traj_df)} trajectories")
    print(f"Done already: {len(done)}; To-do: {len(work)}")
    print(f"Model: {args.model}  concurrency={args.concurrency}")

    if not work:
        print("Nothing to do.")
        return 0

    sem = asyncio.Semaphore(args.concurrency)
    buf: list[dict] = []
    stats = {"done": 0, "parsed": 0, "t0": time.time()}

    def _maybe_flush():
        if len(buf) >= args.save_every:
            _flush(buf, args.output)
            elapsed = time.time() - stats["t0"]
            rate = stats["done"] / elapsed if elapsed else 0
            print(f"  [flush] judged={stats['done']}/{len(work)}  "
                  f"parsed={stats['parsed']} ({100*stats['parsed']/max(stats['done'],1):.0f}%)  "
                  f"rate={rate:.1f}/s")
            buf.clear()

    async def _judge_one(item: dict) -> None:
        async with sem:
            user = JUDGE_USER_TEMPLATE.format(
                problem=item["problem_text"].strip(),
                prior_steps=_format_prior_steps(item["prior_steps"]),
                current_step=item["step_text"].strip(),
            )
            try:
                resp = await client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.0,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content or ""
            except Exception as e:
                msg = str(e)[:150]
                buf.append({
                    "problem_id": item["problem_id"],
                    "trajectory_id": item["trajectory_id"],
                    "step_id": item["step_id"],
                    "step_text": item["step_text"],
                    "judge_name": args.judge_name,
                    "judge_model": args.model,
                    "rating": None,
                    "score": None,
                    "rationale": f"ERR: {msg}",
                })
                stats["done"] += 1
                _maybe_flush()
                return

            rating = None
            rationale = None
            try:
                obj = json.loads(raw)
                rating = int(obj.get("rating"))
                if not (1 <= rating <= 5):
                    rating = None
                rationale = str(obj.get("rationale", ""))[:500]
            except Exception:
                pass

            buf.append({
                "problem_id": item["problem_id"],
                "trajectory_id": item["trajectory_id"],
                "step_id": item["step_id"],
                "step_text": item["step_text"],
                "judge_name": args.judge_name,
                "judge_model": args.model,
                "rating": rating,
                "score": (rating - 1) / 4.0 if rating else None,
                "rationale": rationale,
            })
            stats["done"] += 1
            if rating:
                stats["parsed"] += 1
            _maybe_flush()

    try:
        await asyncio.gather(*(_judge_one(it) for it in work))
    finally:
        if buf:
            _flush(buf, args.output)

    df = pd.read_parquet(args.output)
    df_me = df[df.get("judge_name", "") == args.judge_name]
    print(f"\n✅ Total {args.judge_name}: {len(df_me)}, parsed {df_me['rating'].notna().sum()}")
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
