"""Judge every step of every trajectory — resumable + streaming variant.

Differs from judge_smoke.py by two production-grade additions:
  * **Resumable**: reads existing (problem_id, trajectory_id, step_id,
    judge_name) keys from output and never re-judges them.
  * **Streaming flush**: writes out every --save-every judgments, so a
    crash at hour 2 of a 6-hour run costs at most 200 judgments.

Usage (after judge model is swapped in on Azure):

    python scripts/judge_trajectories.py \\
        --trajectories data/raw/gsm8k_r1_10k.parquet \\
        --output data/raw/gsm8k_r1_10k_qwen_judgments.parquet \\
        --judge-name qwen --judge-model Qwen/Qwen2.5-7B-Instruct-AWQ \\
        --concurrency 16 --save-every 200

For Mistral (rejects system role), add --merge-system.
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
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--judge-name", required=True)
    p.add_argument("--judge-model", required=True)
    p.add_argument("--vllm-url", default=None)
    p.add_argument("--api-key", default=None,
                   help="Override; default reads $VLLM_API_KEY (or $GROQ_API_KEY for Groq URLs)")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--limit-trajectories", type=int, default=None)
    p.add_argument("--merge-system", action="store_true",
                   help="Fold system prompt into user (Mistral-Instruct)")
    p.add_argument("--save-every", type=int, default=200)
    return p.parse_args()


def _load_completed_keys(out: Path, judge_name: str) -> set[tuple[str, int, int]]:
    if not out.exists():
        return set()
    df = pd.read_parquet(out)
    if "judge_name" in df.columns:
        df = df[df["judge_name"] == judge_name]
    return {(r.problem_id, int(r.trajectory_id), int(r.step_id)) for r in df.itertuples()}


def _flush(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_parquet(path)
        combined = pd.concat([old, new_df], ignore_index=True)
        # dedup by (pid, tid, sid, judge_name) — re-judgments replace stale rows.
        combined = combined.drop_duplicates(
            subset=["problem_id", "trajectory_id", "step_id", "judge_name"],
            keep="last",
        )
        combined.to_parquet(path, index=False)
    else:
        new_df.to_parquet(path, index=False)


async def run(args: argparse.Namespace) -> int:
    load_dotenv()
    vllm_url = args.vllm_url or os.environ.get("VLLM_BASE_URL")
    if not vllm_url:
        print("ERROR: set VLLM_BASE_URL or pass --vllm-url", file=sys.stderr)
        return 2

    traj_df = pd.read_parquet(args.trajectories)
    if args.limit_trajectories:
        traj_df = traj_df.head(args.limit_trajectories)

    done = _load_completed_keys(args.output, args.judge_name)

    # Flatten (pid, tid, sid) step work-list, skipping already-done.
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

    print(f"Loaded {len(traj_df)} trajectories from {args.trajectories}")
    print(f"Already-judged ({args.judge_name}): {len(done)} step keys")
    print(f"To-do this run: {len(work)} step judgments")
    print(f"Judge: {args.judge_name}  model={args.judge_model}")
    print(f"Endpoint: {vllm_url}  concurrency={args.concurrency}  save_every={args.save_every}")

    if not work:
        print("Nothing to do.")
        return 0

    # api_key resolution: CLI flag > $VLLM_API_KEY > $GROQ_API_KEY (when URL is groq) > "EMPTY"
    api_key = args.api_key or os.environ.get("VLLM_API_KEY")
    if not api_key and "groq.com" in vllm_url:
        api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        api_key = "EMPTY"

    cfg = JudgeConfig(
        name=args.judge_name,
        model=args.judge_model,
        base_url=vllm_url,
        api_key=api_key,
        merge_system_into_user=args.merge_system,
    )
    judge = Judge(cfg)
    sem = asyncio.Semaphore(args.concurrency)

    buf: list[dict] = []
    stats = {"done": 0, "t0": time.time()}

    def _maybe_flush() -> None:
        if len(buf) >= args.save_every:
            _flush(buf, args.output)
            elapsed = time.time() - stats["t0"]
            rate = stats["done"] / elapsed if elapsed > 0 else 0
            total = len(work)
            eta = (total - stats["done"]) / max(rate, 1e-9)
            print(f"  [flush] judged={stats['done']}/{total}  "
                  f"rate={rate:.1f}/s  eta={eta/60:.1f}min → {args.output}")
            buf.clear()

    async def _judge_one(item: dict) -> None:
        async with sem:
            try:
                v = await judge.judge_step(
                    problem=item["problem_text"],
                    prior_steps=item["prior_steps"],
                    current_step=item["step_text"],
                )
            except Exception as e:
                print(f"[err] {item['problem_id']}/{item['trajectory_id']}/{item['step_id']}: {e}")
                v = None

        buf.append({
            "problem_id": item["problem_id"],
            "trajectory_id": item["trajectory_id"],
            "step_id": item["step_id"],
            "step_text": item["step_text"],
            "judge_name": cfg.name,
            "judge_model": cfg.model,
            "rating": v.rating if v else None,
            "score": v.score if v else None,
            "rationale": v.rationale if v else None,
        })
        stats["done"] += 1
        _maybe_flush()

    try:
        await asyncio.gather(*(_judge_one(it) for it in work))
    finally:
        if buf:
            _flush(buf, args.output)
            print(f"  [final-flush] {len(buf)} rows → {args.output}")

    df = pd.read_parquet(args.output)
    df_me = df[df.get("judge_name", "") == args.judge_name]
    total = len(df_me)
    n_parsed = int(df_me["rating"].notna().sum())
    print(f"\n✅ File now holds {total} {args.judge_name} judgments → {args.output}")
    print(f"   Parsed OK: {n_parsed}/{total} ({100*n_parsed/max(total,1):.1f}%)")
    if n_parsed:
        avg = float(df_me["rating"].mean())
        print(f"   Avg rating: {avg:.2f}")
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
