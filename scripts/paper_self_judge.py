#!/usr/bin/env python3
"""
paper_self_judge.py — local, LLM-free reviewer for the JudgeRM project.

Reads RESULTS_DAY1.md, STATUS.md, data/raw/, experiments/, paper/figs/,
tests/, serving/ and scores the work against a NeurIPS-main-track rubric.
Zero API calls; no LLM. Pure file inspection + regex.

Usage:
    python scripts/paper_self_judge.py           # pretty report
    python scripts/paper_self_judge.py --json    # JSON for scripting
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RubricItem:
    name: str
    max_points: int
    check: Callable[[dict], tuple[int, str]]


def _read(path: Path) -> str:
    return path.read_text(errors="ignore") if path.exists() else ""


def gather_facts() -> dict:
    f: dict = {}
    f["results_day1"] = _read(ROOT / "RESULTS_DAY1.md")
    f["results"] = _read(ROOT / "RESULTS.md")
    f["status"] = _read(ROOT / "STATUS.md")
    f["plan"] = _read(ROOT / "PAPER_PLAN.md")
    combined = f["results_day1"] + "\n" + f["status"] + "\n" + f["results"]
    f["_combined"] = combined

    # Match the main-dataset row in RESULTS_DAY1 (avoid "500 GSM8K trajectories"
    # from the cross-model ablation narrative).
    m = re.search(
        r"GSM8K trajectories[^|\n]*\|\s*\*\*\s*([\d,]+)\s*\*\*", f["results_day1"]
    )
    if not m:
        m = re.search(r"\*\*\s*([\d,]{4,})\s*\*\*[^\n]*GSM8K", f["results_day1"])
    f["gsm8k_traj"] = int(m.group(1).replace(",", "")) if m else 0
    m = re.search(r"(\d[\d,]*)\s*\(problem, traj, step\) labels", f["results_day1"])
    f["mc_labels"] = int(m.group(1).replace(",", "")) if m else 0

    raw = ROOT / "data" / "raw"
    raw_files = [p.name for p in raw.glob("*.parquet")] if raw.exists() else []
    f["raw_files"] = raw_files
    f["has_gsm8k"] = any("gsm8k" in x.lower() for x in raw_files)
    f["has_math"] = any(x.startswith("math_") for x in raw_files)
    f["has_humaneval"] = any("humaneval" in x.lower() for x in raw_files)
    f["has_gpqa"] = any("gpqa" in x.lower() for x in raw_files)
    f["has_mmlu"] = any("mmlu" in x.lower() for x in raw_files)

    f["has_r1_distill"] = any("r1" in x.lower() for x in raw_files)
    f["has_mistral_reasoner"] = any("d4k_mistral" in x for x in raw_files)

    f["has_qwen_judge"] = any("qwen_judg" in x.lower() for x in raw_files)
    f["has_llama_judge"] = any("llama_judg" in x.lower() for x in raw_files) and not any(
        "llama70b" in x.lower() for x in raw_files if "llama_judg" in x.lower()
    )
    f["has_llama_judge"] = any(
        "llama_judg" in x.lower() and "70b" not in x.lower() for x in raw_files
    )
    f["has_mistral_judge"] = any("mistral_judg" in x.lower() for x in raw_files)
    f["has_frontier_judge"] = any("llama70b" in x.lower() or "groq" in x.lower() for x in raw_files)

    exp = ROOT / "experiments"
    exp_files = (
        [p.name for p in exp.glob("*.csv")] + [p.name for p in exp.glob("*.json")]
        if exp.exists()
        else []
    )
    f["exp_files"] = exp_files
    f["has_bon"] = any("bon" in x.lower() for x in exp_files)
    f["has_selfcons"] = any("selfcons" in x.lower() for x in exp_files)
    f["has_budgetforcing"] = any("budgetforcing" in x.lower() for x in exp_files)
    f["has_prm800k"] = (ROOT / "checkpoints" / "prm800k_baseline" / "comparison.csv").exists() or (
        ROOT / "judgerm" / "prm800k_baseline.py"
    ).exists()
    f["has_multiseed"] = any("multi_seed" in x for x in exp_files)
    f["has_multiseed_ensemble"] = any("multi_seed_ensemble" in x for x in exp_files)
    f["has_threshold_sweep"] = any("threshold_sweep" in x for x in exp_files)
    f["has_hard_neg"] = any("hard_neg" in x for x in exp_files)
    f["has_cross_model"] = any("d4k_cross" in x for x in exp_files)

    ms_path = ROOT / "experiments" / "multi_seed_neural_prm_summary.json"
    if ms_path.exists():
        try:
            f["multi_seed_summary"] = json.loads(ms_path.read_text())
        except Exception:
            f["multi_seed_summary"] = None

    figs = ROOT / "paper" / "figs"
    f["figures"] = sorted(p.name for p in figs.glob("*.pdf")) if figs.exists() else []

    tests = ROOT / "tests"
    f["test_files"] = sorted(p.name for p in tests.glob("test_*.py")) if tests.exists() else []

    f["has_stream_server"] = (ROOT / "serving" / "reason_stream_server.py").exists()

    snaps = ROOT / "experiments" / "snapshots"
    f["snapshot_count"] = len([p for p in snaps.iterdir() if p.is_dir()]) if snaps.exists() else 0

    live_done = re.search(r"(\d+)\s*live\s*(quer|request)", combined, re.I)
    f["live_queries_done"] = int(live_done.group(1)) if live_done else 0
    if re.search(r"live.*pending|verification pending|live eval pending", combined, re.I):
        f["live_queries_done"] = 0

    return f


def build_rubric() -> list[RubricItem]:
    R: list[RubricItem] = []

    def novelty(f):
        pts, notes = 0, []
        txt = f["_combined"].lower()
        if "open" in txt and "ensemble" in txt:
            pts += 5
            notes.append("open-ensemble PRM angle")
        if f["has_frontier_judge"]:
            pts += 3
            notes.append("frontier (70B) correlation baseline")
        if f["mc_labels"] > 0:
            pts += 3
            notes.append(f"MC-rollout labels ({f['mc_labels']})")
        if f["has_stream_server"]:
            pts += 2
            notes.append("streaming controller")
        if "not a strict ceiling" in txt or "outperforms frontier" in txt:
            pts += 2
            notes.append("counter-intuitive PRM800K result")
        return min(pts, 15), "; ".join(notes) or "weak novelty signal"

    R.append(RubricItem("Novelty & positioning", 15, novelty))

    def scale(f):
        pts, notes = 0, []
        t = f["gsm8k_traj"]
        if t >= 10_000:
            pts += 8
        elif t >= 5_000:
            pts += 6
        elif t >= 2_000:
            pts += 4
        elif t >= 500:
            pts += 2
        notes.append(f"gsm8k_traj={t}")
        n_bench = sum(
            [f["has_gsm8k"], f["has_math"], f["has_humaneval"], f["has_gpqa"], f["has_mmlu"]]
        )
        if n_bench >= 3:
            pts += 5
        elif n_bench == 2:
            pts += 3
        else:
            pts += 1
        notes.append(f"benchmarks={n_bench}")
        n_r = sum([f["has_r1_distill"], f["has_mistral_reasoner"]])
        if n_r >= 2:
            pts += 2
        notes.append(f"reasoning_models={n_r}")
        return min(pts, 15), "; ".join(notes)

    R.append(RubricItem("Empirical scale", 15, scale))

    def baselines(f):
        pts, notes = 0, []
        if f["has_bon"]:
            pts += 3; notes.append("BoN")
        if f["has_selfcons"]:
            pts += 3; notes.append("self-consistency")
        if f["has_budgetforcing"]:
            pts += 3; notes.append("s1 budget-forcing")
        if f["has_prm800k"]:
            pts += 3; notes.append("PRM800K")
        if f["has_frontier_judge"]:
            pts += 3; notes.append("frontier judge")
        return min(pts, 15), ", ".join(notes) or "no baselines on disk"

    R.append(RubricItem("Baselines", 15, baselines))

    def ablations(f):
        pts, notes = 0, []
        if f["has_threshold_sweep"]:
            pts += 3; notes.append("threshold sweep")
        if f["has_hard_neg"]:
            pts += 2; notes.append("hard-neg alpha sweep")
        if f["has_cross_model"]:
            pts += 3; notes.append("cross-reasoning-model")
        if f["has_qwen_judge"] and f["has_llama_judge"] and f["has_mistral_judge"]:
            pts += 2; notes.append("3-judge ensemble vs single")
        return min(pts, 10), ", ".join(notes) or "missing"

    R.append(RubricItem("Ablations", 10, ablations))

    def rigor(f):
        pts, notes = 0, []
        if f["has_multiseed"]:
            pts += 4; notes.append("5-seed CIs on single-judge")
        if f["has_multiseed_ensemble"]:
            pts += 2; notes.append("5-seed CIs on ensemble")
        if re.search(r"3σ|3-sigma|≈3σ", f["_combined"]):
            pts += 2; notes.append("≈3σ lift claimed")
        if "± " in f["_combined"] or "±" in f["_combined"]:
            pts += 2; notes.append("mean±std reported")
        return min(pts, 10), ", ".join(notes) or "no CIs"

    R.append(RubricItem("Statistical rigor", 10, rigor))

    def deploy(f):
        pts, notes = 0, []
        if f["has_stream_server"]:
            pts += 2; notes.append("stream server code")
        if (ROOT / "judgerm" / "eval_validation.py").exists():
            pts += 1; notes.append("early-stop validation module")
        n = f["live_queries_done"]
        if n >= 100:
            pts += 2; notes.append(f"{n} live queries verified")
        elif n > 0:
            pts += 1; notes.append(f"{n} live queries (<100)")
        else:
            notes.append("NO live-query verification")
        return min(pts, 5), ", ".join(notes)

    R.append(RubricItem("Deployment / systems", 5, deploy))

    def repro(f):
        pts, notes = 0, []
        if f["snapshot_count"] > 0:
            pts += 3; notes.append(f"{f['snapshot_count']} snapshots")
        nt = len(f["test_files"])
        if nt >= 10: pts += 4
        elif nt >= 5: pts += 3
        else: pts += 1
        notes.append(f"{nt} test files")
        nr = len(f["raw_files"])
        if nr >= 15: pts += 3
        elif nr >= 8: pts += 2
        else: pts += 1
        notes.append(f"{nr} parquets")
        return min(pts, 10), ", ".join(notes)

    R.append(RubricItem("Reproducibility", 10, repro))

    def effect(f):
        pts, notes = 0, []
        txt = f["_combined"]
        m = re.search(r"(\d+)%\s*tokens saved", txt)
        if m:
            s = int(m.group(1))
            if s >= 60: pts += 3
            elif s >= 40: pts += 2
            else: pts += 1
            notes.append(f"max_tokens_saved≈{s}%")
        m3 = re.search(r"(\d+)%\s*accuracy on the stopped subset", txt, re.I)
        if m3:
            pts += 2; notes.append(f"stopped_acc={m3.group(1)}%")
        if "+0.045" in txt:
            pts += 1; notes.append("AUC lift +0.045 (modest)")
        if "not a strict ceiling" in txt.lower():
            pts += 2; notes.append("surprising PRM800K headline")
        if "+12pp" in txt or "+19pp" in txt or "2.5×" in txt:
            pts += 2; notes.append("ensemble discrimination gap")
        return min(pts, 10), ", ".join(notes)

    R.append(RubricItem("Effect size / headline", 10, effect))

    def writing(f):
        pts, notes = 0, []
        n = len(f["figures"])
        if n >= 6: pts += 5
        elif n >= 4: pts += 3
        else: pts += 1
        notes.append(f"{n} figures")
        rl = len(f["results_day1"].splitlines())
        if rl >= 250: pts += 3
        elif rl >= 100: pts += 2
        notes.append(f"RESULTS_DAY1 lines={rl}")
        if re.search(r"honest|caveat|limitation", f["_combined"], re.I):
            pts += 2; notes.append("honesty/caveats present")
        paper_tex = (ROOT / "paper" / "main.tex").exists()
        if paper_tex:
            pts += 0  # not bonus; bar is having a draft
            notes.append("paper/main.tex FOUND")
        else:
            notes.append("paper/main.tex MISSING")
        return min(pts, 10), ", ".join(notes)

    R.append(RubricItem("Writing / figures readiness", 10, writing))

    return R


def verdict(total: int) -> str:
    if total >= 75:
        return "NeurIPS main-track: plausible accept."
    if total >= 60:
        return "NeurIPS main-track: borderline reject. Strong workshop (Efficient ML) accept."
    if total >= 45:
        return "NeurIPS main-track: likely reject. Workshop accept is realistic."
    return "NeurIPS main-track: reject. Ship as arXiv + submit to workshop."


def recommendations(f: dict) -> list[tuple[str, str, str]]:
    recs: list[tuple[str, str, str]] = []
    if not f["has_humaneval"] and not f["has_gpqa"]:
        recs.append(
            (
                "HIGH",
                "$1-2 Azure",
                "Add a third benchmark (HumanEval 164 problems or GPQA 200 problems) — 1 warm T4 hour. Controller story on GSM8K alone is a kill-switch for main-track.",
            )
        )
    if f["live_queries_done"] < 100:
        recs.append(
            (
                "HIGH",
                "$0.50 Azure",
                "Run ≥100 live queries on /v1/reason_stream; attach p50/p95/p99 latency. PAPER_PLAN MVP gate requires this.",
            )
        )
    if f["gsm8k_traj"] < 10_000:
        recs.append(
            (
                "MEDIUM",
                "$3-4 Azure",
                f"Close the {f['gsm8k_traj']} → 10K GSM8K gap so the abstract matches the data.",
            )
        )
    if not f["has_multiseed_ensemble"]:
        recs.append(
            (
                "MEDIUM",
                "$0 (CPU)",
                "Multi-seed (5 seeds) the ensemble neural PRM — CPU-only training, closes CI gap vs single-judge.",
            )
        )
    recs.append(
        (
            "HIGH",
            "$0",
            "Fix PRM800K baseline: current LR AUC 0.539 is near-random. Train a NEURAL PRM on PRM800K with their step segmentation and re-run. Right now a reviewer reads 'baseline is broken, not PRM800K beaten'.",
        )
    )
    recs.append(
        (
            "HIGH",
            "$0",
            "Drop the 'OUTPERFORMS frontier human supervision' framing until the above is fixed — too aggressive for the evidence. Soften to 'open-judge calibrator matches PRM800K calibrator on held-out MATH despite schema mismatch'.",
        )
    )
    recs.append(
        (
            "HIGH",
            "$0",
            "Headline chart: cost-adjusted accuracy Pareto (tokens vs accuracy) with JudgeRM, BoN, self-consistency, s1 on the SAME axes. The 'tokens saved' table doesn't visually dominate — the Pareto might.",
        )
    )
    recs.append(
        (
            "HIGH",
            "$0",
            "Start paper/main.tex TODAY. Numbers are locked; writing 9 pages + figs in 2 days solo is the real bottleneck. Decision gate is May 2 hard deadline, not experiments.",
        )
    )
    recs.append(
        (
            "MEDIUM",
            "$0",
            "Re-run Groq Llama-70B with stricter JSON prompt to push parse rate above 14% — the r=0.703 claim rests on n=148 which reviewers WILL flag.",
        )
    )
    recs.append(
        (
            "LOW",
            "$0",
            "Address the reasoner-smaller-than-judge awkwardness: R1-Distill-1.5B is being judged by 7-8B models. Either framing (distill-then-judge makes sense for inference) or re-run with R1-Distill-7B on a subset.",
        )
    )
    return recs


def render(report, total, f):
    lines = []
    lines.append("=" * 80)
    lines.append("JudgeRM — paper self-judge (local, no LLM, no API calls)")
    lines.append("=" * 80)
    lines.append(f"{'Dimension':<32} {'Score':>10}   Notes")
    lines.append("-" * 80)
    for item, pts, note in report:
        lines.append(f"{item.name:<32} {f'{pts}/{item.max_points}':>10}   {note}")
    lines.append("-" * 80)
    lines.append(f"{'TOTAL':<32} {f'{total}/100':>10}")
    lines.append("")
    lines.append(f"Verdict → {verdict(total)}")
    lines.append("")

    lines.append("Bottom-4 dimensions (work on these first):")
    for item, pts, note in sorted(report, key=lambda x: x[1] / x[0].max_points)[:4]:
        frac = pts / item.max_points
        lines.append(f"  • {item.name}: {pts}/{item.max_points} ({frac:.0%}) — {note}")
    lines.append("")

    lines.append("Prioritized recommendations:")
    for prio, cost, text in recommendations(f):
        lines.append(f"  [{prio:<6}] ({cost:<10}) {text}")
    lines.append("")
    lines.append(f"Reproducibility snapshot counts: {f['snapshot_count']}")
    lines.append(f"Parquets on disk: {len(f['raw_files'])}  |  Tests: {len(f['test_files'])}  |  Figures: {len(f['figures'])}")
    lines.append("")
    lines.append("Budget discipline: this script makes ZERO API calls.")
    lines.append("All recommendations are tagged with Azure cost; nothing here blows your $200 credit.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    f = gather_facts()
    rubric = build_rubric()
    report = [(item, *item.check(f)) for item in rubric]
    total = sum(p for _, p, _ in report)
    if args.json:
        print(
            json.dumps(
                {
                    "total": total,
                    "verdict": verdict(total),
                    "breakdown": [
                        {"dim": i.name, "score": p, "max": i.max_points, "note": n}
                        for i, p, n in report
                    ],
                    "recommendations": [
                        {"priority": prio, "cost": cost, "action": text}
                        for prio, cost, text in recommendations(f)
                    ],
                },
                indent=2,
            )
        )
    else:
        print(render(report, total, f))


if __name__ == "__main__":
    main()
