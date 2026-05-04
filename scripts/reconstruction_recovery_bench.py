"""T5: Improve budget-extension reconstruction recovery from 46% baseline.

Take 200 GSM8K trajectories that the τ=0.85 controller would stop early.
For each, simulate stopping at the controller's stop point, then run
several reconstruction prompt variants via Groq Qwen3-32B. Measure
fraction where reconstructed answer matches the gold answer.

Variants tested:
  v0 — original 80 tokens, generic prompt (R9 baseline)
  v1 — 256 tokens, generic prompt
  v2 — 256 tokens, strict-format prompt: "answer only as \\boxed{N}"
  v3 — 512 tokens, strict-format + 2 few-shot examples
  v4 — two-pass: v3 first; if empty/non-numeric, retry v3 with 768 tokens

Outputs:
    experiments/reconstruction_recovery.csv  (per-traj × variant)
    experiments/reconstruction_recovery_summary.json
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/gsm8k_r1_10k.parquet"
ENS = ROOT / "data/raw/gsm8k_r1_10k_ensemble.parquet"
OUT_CSV = ROOT / "experiments/reconstruction_recovery.csv"
OUT_JSON = ROOT / "experiments/reconstruction_recovery_summary.json"

GROQ_BASE = "https://api.groq.com/openai/v1"
RECON_MODEL = "llama-3.1-8b-instant"  # cheap + fast on Groq free tier
N_TRAJ = 30
TAU = 0.80  # stop point
SEED = 42
CONCURRENCY = 1  # Groq free tier strict TPM — go single-stream to avoid 429
PER_CALL_TIMEOUT = 60.0  # seconds


SYS_GENERIC = (
    "You are a precise math assistant. Given a problem and a partial "
    "reasoning chain, commit to the final numeric answer in the exact "
    "format \\boxed{ANSWER}. Reply with only one short sentence ending "
    "in the boxed answer."
)

SYS_STRICT = (
    "You are a math answer extractor. Given a problem and incomplete "
    "reasoning, output ONLY the final numeric answer in the format "
    "\\boxed{X} where X is a single number. No explanation. No words "
    "before or after the boxed answer."
)

FEW_SHOT_TEMPLATE = """Problem:
There are 5 apples in a basket. 2 are red and the rest are green. How many green apples?

Partial reasoning so far:
The basket has 5 apples total. 2 are red. So green = 5 - 2.

Answer: \\boxed{3}

Problem:
A train travels 60 miles in 1 hour. How far in 3.5 hours?

Partial reasoning so far:
Speed is 60 mph. Time is 3.5 hr. Distance = speed × time.

Answer: \\boxed{210}

Problem:
__PROBLEM__

Partial reasoning so far:
__PREFIX__

Answer:"""


def few_shot_prompt(problem: str, prefix: str) -> str:
    return FEW_SHOT_TEMPLATE.replace("__PROBLEM__", problem).replace("__PREFIX__", prefix)


def make_messages(variant: str, problem: str, prefix: str) -> tuple[list[dict], int]:
    if variant == "v0":
        return [
            {"role": "system", "content": SYS_GENERIC},
            {"role": "user", "content": (
                f"Problem:\n{problem}\n\nPartial reasoning so far:\n{prefix}\n\n"
                "Now state the final answer."
            )},
        ], 80
    if variant == "v1":
        return [
            {"role": "system", "content": SYS_GENERIC},
            {"role": "user", "content": (
                f"Problem:\n{problem}\n\nPartial reasoning so far:\n{prefix}\n\n"
                "Now state the final answer."
            )},
        ], 256
    if variant == "v2":
        return [
            {"role": "system", "content": SYS_STRICT},
            {"role": "user", "content": (
                f"Problem:\n{problem}\n\nPartial reasoning so far:\n{prefix}\n\n"
                "Output the answer as \\boxed{X} only."
            )},
        ], 256
    if variant in ("v3", "v4"):
        return [
            {"role": "system", "content": SYS_STRICT},
            {"role": "user", "content": few_shot_prompt(problem, prefix)},
        ], 512
    raise ValueError(variant)


async def call_with_variant(client, variant: str, problem: str, prefix: str) -> tuple[str, int]:
    """Returns (extracted_answer, tokens_used). Retries with backoff on 429."""
    from judgerm.trajectories import extract_final_answer
    messages, max_tok = make_messages(variant, problem, prefix)
    last_exc = None
    for attempt in range(3):
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=RECON_MODEL,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=max_tok,
                ),
                timeout=PER_CALL_TIMEOUT,
            )
            break
        except asyncio.TimeoutError as e:
            last_exc = e
            return "", 0
        except Exception as e:
            last_exc = e
            es = str(e).lower()
            if "rate" in es or "429" in es or "limit" in es:
                # Back off (~12-30s based on Groq free tier)
                await asyncio.sleep(min(15.0 * (attempt + 1), 45.0))
                continue
            return "", 0
    else:
        return "", 0
    raw = resp.choices[0].message.content or ""
    used = resp.usage.completion_tokens if resp.usage else max_tok
    ans = extract_final_answer(raw)
    if variant == "v4" and (not ans or not any(c.isdigit() for c in ans)):
        # Two-pass: retry with longer budget + more explicit constraint
        messages_retry = [
            {"role": "system", "content": SYS_STRICT},
            {"role": "user", "content": (
                f"Problem:\n{problem}\n\nPartial reasoning so far:\n{prefix}\n\n"
                "The previous attempt failed to extract a numeric answer. "
                "This time, complete the reasoning to its final numeric answer "
                "and output it as \\boxed{X}. X must be a single number."
            )},
        ]
        try:
            resp2 = await asyncio.wait_for(
                client.chat.completions.create(
                    model=RECON_MODEL,
                    messages=messages_retry,
                    temperature=0.0,
                    max_tokens=768,
                ),
                timeout=PER_CALL_TIMEOUT,
            )
            raw2 = resp2.choices[0].message.content or ""
            ans2 = extract_final_answer(raw2)
            used2 = resp2.usage.completion_tokens if resp2.usage else 768
            if ans2:
                return ans2, used + used2
            return ans, used + used2
        except Exception:
            return ans, used
    return ans, used


def pick_stop_step(steps: list[str], target_frac: float = 0.6) -> int:
    """For benchmarking we want a non-trivial stop point. Pick the step
    nearest to target_frac of the way through (1-indexed)."""
    n = len(steps)
    if n <= 1: return n
    return max(1, min(n - 1, int(round(n * target_frac))))


async def main() -> int:
    from openai import AsyncOpenAI
    from judgerm.step_labels_mc import answers_match

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        # try reading .env
        env_path = ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("GROQ_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not api_key:
        print("ERROR: GROQ_API_KEY not set in env or .env"); return 1

    client = AsyncOpenAI(base_url=GROQ_BASE, api_key=api_key)

    print(f"Loading {TRAJ.name}...")
    traj = pd.read_parquet(TRAJ)
    traj = traj[traj["steps"].apply(lambda x: len(x) >= 4)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(traj), size=min(N_TRAJ, len(traj)), replace=False)
    sample = traj.iloc[pick].reset_index(drop=True)
    print(f"  sampled {len(sample)} traj")

    variants = ["v0", "v1", "v2", "v3", "v4"]
    sem = asyncio.Semaphore(CONCURRENCY)

    rows = []

    async def run_one(i: int, variant: str):
        async with sem:
            t = sample.iloc[i]
            steps = list(t["steps"])
            problem = str(t["problem_text"])
            gold = str(t["gold_answer"]).strip()
            stop_step = pick_stop_step(steps)
            prefix = "\n\n".join(steps[:stop_step])
            ans, tokens = await call_with_variant(client, variant, problem, prefix)
            return {
                "i": i, "variant": variant,
                "stop_step": stop_step, "n_steps": len(steps),
                "gold": gold, "ans": ans,
                "match": answers_match(ans, gold),
                "tokens": tokens,
            }

    tasks = [run_one(i, v) for v in variants for i in range(len(sample))]
    print(f"  running {len(tasks)} reconstruction calls (Groq {RECON_MODEL}, conc={CONCURRENCY})...", flush=True)
    done = 0
    for coro in asyncio.as_completed(tasks):
        r = await coro
        rows.append(r)
        done += 1
        if done % 25 == 0:
            print(f"    {done}/{len(tasks)} done", flush=True)
            # Incremental save in case process is killed
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ wrote {OUT_CSV.name}")

    summary = {}
    for v in variants:
        sub = df[df["variant"] == v]
        summary[v] = {
            "recovery_rate": float(sub["match"].mean()),
            "answered_rate": float((sub["ans"].fillna("").str.len() > 0).mean()),
            "mean_tokens": float(sub["tokens"].mean()),
            "n": int(len(sub)),
        }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"✅ wrote {OUT_JSON.name}")

    print()
    print("=" * 70)
    print(f"RECONSTRUCTION RECOVERY (Groq {RECON_MODEL}, n={len(sample)} traj)")
    print("=" * 70)
    print("variant  recovery   answered   mean_tokens")
    for v, s in summary.items():
        print(f"  {v:>4}    {100*s['recovery_rate']:5.1f}%      "
              f"{100*s['answered_rate']:5.1f}%       {s['mean_tokens']:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
