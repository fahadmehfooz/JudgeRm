"""Run HumanEval canonical `test` assertions against extracted function bodies
to compute real correctness for our generated trajectories.

For each trajectory:
  1. Extract the function body (or full function definition) from raw_output.
  2. Run via subprocess with the dataset's `test` field + `check(candidate)` call.
  3. Score: PASS if no exception within timeout, FAIL otherwise.

Subprocess isolation + per-eval timeout prevent runaway code from killing the
runner. We do NOT trust the generated code — runs in a fresh `python -c` with
a tight timeout.

Usage:
    python scripts/eval_humaneval_codeexec.py \\
        --trajectories data/raw/humaneval_r1.parquet \\
        --output experiments/humaneval_codeexec.csv
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectories", required=True, type=Path)
    p.add_argument("--output", default="experiments/humaneval_codeexec.csv", type=Path)
    p.add_argument("--summary-json", default="experiments/humaneval_codeexec_summary.json", type=Path)
    p.add_argument("--timeout-s", type=float, default=8.0,
                   help="Per-test timeout (seconds)")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_DEF_RE = re.compile(r"^\s*def\s+\w+\s*\([^)]*\)", re.MULTILINE)


def _extract_python(raw: str) -> str:
    """Pull the most plausible Python function body from a model output.

    Strategy:
      1. If a ```python fenced block is present, take the LAST one (model
         often prints reasoning then a final code block).
      2. Else, find the LAST `def func(...):` in the text and return everything
         from there to end (or until the next obvious break).
      3. Else, return the raw text — caller will likely fail compile.
    """
    blocks = _CODE_BLOCK_RE.findall(raw)
    if blocks:
        return blocks[-1].strip()
    # Find last def
    matches = list(_DEF_RE.finditer(raw))
    if matches:
        start = matches[-1].start()
        tail = raw[start:]
        # Cut at common end-markers if present
        for marker in ("\n\n#", "\n```", "\n</think>", "\n## "):
            idx = tail.find(marker)
            if idx > 0:
                tail = tail[:idx]
        return tail.strip()
    return raw.strip()


def _build_runner_script(prompt: str, candidate_code: str, test: str) -> str:
    """Build the python source we'll exec in a subprocess.

    HumanEval format: `prompt` is the function signature + docstring;
    `test` defines `check(candidate)` that asserts; we need to expose the
    completed function under its declared name.

    The model may emit either:
      (a) just a function body (indented),
      (b) the full `def name(...): body`, or
      (c) something around `def`.
    Strategy: detect "def " in candidate_code; if present, exec it directly.
    Else, prepend the prompt's signature line.
    """
    if "def " in candidate_code:
        full = candidate_code
    else:
        # Treat candidate_code as the body; indent it under the prompt's def
        body = textwrap.indent(textwrap.dedent(candidate_code), "    ")
        full = prompt.rstrip() + "\n" + body
    # Identify entry point name from prompt (first `def NAME(`)
    m = _DEF_RE.search(prompt)
    if not m:
        return ""  # can't find entry point
    name = re.search(r"def\s+(\w+)\s*\(", m.group(0)).group(1)
    return (
        full
        + "\n\n"
        + test
        + "\n\n"
        + f"check({name})\n"
    )


def _run_one(prompt: str, candidate: str, test: str, timeout_s: float) -> tuple[bool, str]:
    """Returns (passed, error_message). passed=True iff the script exits 0."""
    src = _build_runner_script(prompt, candidate, test)
    if not src:
        return False, "no def in prompt"
    try:
        r = subprocess.run(
            [sys.executable, "-c", src],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if r.returncode == 0:
            return True, ""
        # Compress error
        err = (r.stderr or r.stdout or "")[-400:]
        return False, err
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    args = parse_args()
    print(f"Loading trajectories: {args.trajectories}")
    traj = pd.read_parquet(args.trajectories)
    print(f"  {len(traj)} trajectories")

    print("Loading HumanEval canonical tests...")
    he = load_dataset("openai_humaneval", split="test")
    # Index by task_id for lookup
    test_lookup = {row["task_id"]: row for row in he}
    print(f"  {len(test_lookup)} tests indexed")

    # Map our problem_id -> task_id. Our problem_id is like "humaneval-humaneval-0-0".
    def _task_id_from_problem_id(pid: str) -> str | None:
        # Format: humaneval-{tid_lower_dashed}-{i}
        m = re.match(r"humaneval-humaneval-(\d+)-\d+", pid)
        if m:
            return f"HumanEval/{m.group(1)}"
        return None

    rows: list[dict] = []
    work: list[tuple[int, dict, dict]] = []
    for i, t in traj.iterrows():
        tid = _task_id_from_problem_id(t["problem_id"])
        if tid is None or tid not in test_lookup:
            rows.append({
                "problem_id": t["problem_id"],
                "trajectory_id": int(t["trajectory_id"]),
                "passed": False,
                "error": "no matching test",
            })
            continue
        work.append((i, t, test_lookup[tid]))

    print(f"Running {len(work)} HumanEval tests with timeout={args.timeout_s}s, workers={args.workers}")

    def _eval_row(item: tuple[int, dict, dict]) -> dict:
        _, t, he_row = item
        candidate = _extract_python(t["raw_output"])
        passed, err = _run_one(he_row["prompt"], candidate, he_row["test"], args.timeout_s)
        return {
            "problem_id": t["problem_id"],
            "trajectory_id": int(t["trajectory_id"]),
            "task_id": he_row["task_id"],
            "passed": passed,
            "error": err[:200] if err else "",
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_row, w) for w in work]
        for j, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if j % 25 == 0:
                n_pass = sum(1 for r in rows if r.get("passed"))
                print(f"  [{j}/{len(work)}] passing: {n_pass}/{len(rows)} ({100*n_pass/len(rows):.0f}%)")

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    n_pass = int(df["passed"].sum())
    n_total = len(df)
    summary = {
        "n_total": n_total,
        "n_passed": n_pass,
        "pass_rate": n_pass / max(n_total, 1),
        "top_errors": df[~df["passed"]].error.value_counts().head(5).to_dict(),
    }
    args.summary_json.write_text(json.dumps(summary, indent=2, default=str))

    print()
    print(f"=== HumanEval pass@1 with code-exec ===")
    print(f"  Pass: {n_pass}/{n_total} = {100*n_pass/n_total:.1f}%")
    print(f"\n✅ Per-row → {args.output}")
    print(f"   Summary → {args.summary_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
