# JudgeRM — NeurIPS 2026 Main-Track Sprint Plan

**Target:** NeurIPS 2026 main-track submission
**Deadline:** 2026-05-02 (10 days from today, 2026-04-22)
**Authors:** Fahad Mehfooz (solo)
**Venue fallbacks:** NeurIPS Efficient ML workshop · ICLR 2027 main · COLM 2026 · arXiv preprint

---

## 🟢 Working paper title (revise as results settle)

**JudgeRM: Calibrated Open-Model Ensemble Process Reward Models for Compute-Adaptive Reasoning**

## Working abstract (draft for revision)

> Process reward models (PRMs) that guide inference-time compute typically require expensive human step-level annotation (PRM800K) or GPT-4-labeled supervision. We show that a **calibrated ensemble of three small open-weight judges** (Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, each AWQ-quantized) produces step-level reward signal sufficient to drive an adaptive-budget controller on strong open-reasoning models. On GSM8K, MATH-500, and HumanEval, our method saves **X%** of reasoning tokens while preserving **Y%** accuracy. We introduce a Monte-Carlo-rollout step labeling recipe and a streaming early-stop controller integrated with vLLM. All components are open-weights and reproducible from a single Azure Container Apps deployment for <$100 GPU spend. Against GPT-4-judge baselines, we achieve **Z%** of the accuracy at <2% of the labeling cost.

Numbers X/Y/Z fill in by Day 8.

---

## 🟡 Risk preamble (read this once, remember it)

Solo NeurIPS main-track in 10 days is **on the razor's edge**. To pull it off:
- Zero scope creep. Every experiment must tie to an existing claim in the abstract.
- Parallel agents attack independent experiments concurrently.
- Results-first, writing-second; if a baseline takes >1 day, drop it.
- If by Day 7 we don't have a clean story, **pivot to workshop submission** instead. Don't ship a weak main-track paper.

Decision gate at Day 7: clean main-track story? → submit. Not clean? → workshop submission by May 15 + ICLR 2027 main full version.

---

## ✅ What we've already built (as of 2026-04-22 end-of-day)

### Infrastructure
- Azure Container Apps Serverless GPU (T4) deployment via YAML + shell scripts
- Sister repo `mlops-azure-demo` with up/warm/cool/down lifecycle (zombie-killer included)
- Docker-free model swapping: edit YAML → apply → warm → judge
- Live `/v1/reason` FastAPI endpoint (`serving/reason_server.py`) — proven end-to-end

### Data
- **300 GSM8K trajectories** from DeepSeek-R1-Distill-Qwen-1.5B (83% correct, 17.6 mean steps)
- **150 MATH-500 trajectories** (48% correct, 35 mean steps)
- **15,834 total judgments:**
  - 5,277 Qwen2.5-7B-Instruct-AWQ (98.8% parse rate)
  - 5,275 Llama-3.1-8B-Instruct-AWQ (99.96%)
  - 5,260 Mistral-7B-Instruct-v0.3-AWQ (99.7%)
  - 5,283 cross-dataset MATH judgments
- All stored as parquet with version columns for reproducibility

### Code
- `judgerm/judges.py` — judge + ensemble, Mistral-compatible
- `judgerm/trajectories.py` — R1 trajectory generator, GSM8K + MATH loaders
- `judgerm/calibration.py` — LR + isotonic calibrator with ECE/Brier metrics
- `judgerm/features.py` — 8-dim step feature extractor
- `judgerm/controller.py` — retrospective + online controllers
- `scripts/` — generate, judge, train, evaluate, ablate
- `serving/reason_server.py` — live endpoint
- `tests/` — 42 unit tests, all passing

### Preliminary Results (to be upgraded)
- Calibration ECE: 0.041 (val) vs 0.290 uncalibrated — **7× reduction**
- GSM8K controller: 62% tokens saved @ τ=0.8, 95% early-stop
- MATH cross-dataset: 50% tokens saved (no retraining)
- Ensemble AUC 0.750 vs best single 0.728
- Ensemble discrimination gap 13pp → 32pp (**2.5× improvement**)
- Feature importance: `judge_rating` explains 99% of useful signal

### Known Weaknesses (what Day 1 fixes)
- ❌ Weak step labels (trajectory-correctness inherited by every step)
- ❌ Simple LR PRM, not neural
- ❌ Retrospective controller, not true streaming early-stop
- ❌ Only 300 trajectories (reviewers: toy scale)
- ❌ Only 2 benchmarks
- ❌ Zero baseline comparisons (GPT-4, best-of-N, s1, PRM800K)

---

## 🚀 10-Day Sprint Plan

### Day 1 — 2026-04-23 (TOMORROW) — The Heaviest Day
**Goal: Fix the three biggest reviewer kill-switches (weak supervision, scale, and simple PRM).**

Parallel agent assignment:
- **Agent A (data scale):** Scale GSM8K trajectory generation to 5,000 problems × 2 samples = 10,000 trajectories. Re-judge all with Qwen-7B-AWQ (primary judge for scale runs).
- **Agent B (Math-Shepherd step labels):** Implement Monte-Carlo rollout step labeling. For each step k in the 300 existing trajectories, sample K=4 continuations from R1-1.5B (temp 0.8), label step by fraction of rollouts that reach the correct final answer. Store as `data/raw/step_labels_mc.parquet`.
- **Agent C (neural PRM scaffold):** Write `judgerm/neural_prm.py` — frozen sentence-transformer backbone (MiniLM-L6) → MLP head trained on step labels. CPU-trainable; deployable.
- **Claude-main (coordination):** Babysit the 3 agents, handle swaps between reasoning model / judge model deployments, run ablations as data arrives.

**Success criteria for Day 1:**
- 10K GSM8K trajectories + judgments on disk (parquet)
- 2K MC-rollout step labels available
- Neural PRM scaffold + first training run complete (ECE, AUC on val)
- Azure total spend today ≤ $40

**Cost envelope:** ~$30 GPU (many hours of T4 across model swaps)

---

### Day 2 — 2026-04-24 — Streaming Controller + HumanEval
**Goal: The word "adaptive" in the title must actually mean adaptive at inference time.**

- **Agent D:** Implement true streaming early-stop in `serving/reason_stream_server.py`. Use vLLM's `stream=True` + chunked accumulation. As each step arrives: judge it (fast), feed to PRM, decide stop. Integration test with 10 live requests.
- **Agent E:** Add HumanEval benchmark. Update `judgerm/trajectories.py` with `load_humaneval()`. Generate 164 problems × 2 samples. Use Qwen-Math-7B or R1-Qwen-7B as reasoning model for code.
- **Agent F:** Add GPQA-Diamond (if license allows) OR MMLU-Pro math subset. Same pattern as MATH loader.
- **Claude-main:** Run neural PRM on the 10K dataset from Day 1, compare to LR baseline.

**Success criteria:**
- Streaming `/v1/reason_stream` endpoint live, returns partial tokens + stop decision
- HumanEval + GPQA trajectory data on disk
- Neural PRM metrics table drafted

**Cost:** ~$25

---

### Day 3 — 2026-04-25 — Baselines (the review-killer fixes)
**Goal: Rigorous comparison to every expected baseline.**

- **Agent G:** GPT-4o judge baseline on 1K step subset (~$15 API). Measures: does our 3-judge open ensemble match GPT-4o's judgments?
- **Agent H:** Best-of-N + self-consistency implementation + evaluation on all 3 benchmarks.
- **Agent I:** s1-style budget-forcing baseline. Fix token budgets at {512, 1024, 2048, 4096}, measure accuracy-cost Pareto.
- **Agent J:** PRM800K baseline — download PRM800K, train a calibrator using its labels, evaluate on our held-out set. Shows where the frontier-label ceiling is.
- **Claude-main:** Run all ablations with proper MC-rollout step labels.

**Success criteria:**
- All 4 baselines run on GSM8K + MATH with comparable numbers
- Comparison table drafted

**Cost:** ~$25 GPU + $15 GPT-4o API = $40

---

### Day 4 — 2026-04-26 — Reasoning-Model Ablation + Hard-Negative Mining
**Goal: Prove the method isn't overfit to R1-Distill-1.5B.**

- **Agent K:** Deploy R1-Distill-7B (proper AWQ variant), regenerate 1K GSM8K trajectories, re-evaluate controller. Same for Qwen2.5-Math-7B.
- **Agent L:** Hard-negative mining — use judge disagreement (std > 0.5) to find "hard" steps, retrain calibrator weighted on these. Compare before/after.
- **Agent M:** Answer-extraction validation — for early-stop trajectories, re-extract the final answer from the partial text. Prove "accuracy preserved when stopping early."

**Success criteria:**
- Results hold across ≥2 reasoning models
- Hard-neg mining delta measured
- "Accuracy preserved" rigorously shown

**Cost:** ~$20

---

### Day 5 — 2026-04-27 — Buffer / Fix Broken Things
**Goal: Reserve entire day for experiments that broke, data re-runs, unexpected debugging.**

This day WILL be consumed. Plan for it.

Likely culprits:
- A baseline broke or was mis-implemented
- Neural PRM overfits and needs regularization
- Streaming controller has a race condition
- GPQA license issues, fall back to alternative
- Trajectory count doesn't match across datasets

**Success criteria:**
- All Day 1–4 numbers reproducibly saved
- Any blockers resolved; reassess whether main-track is still on track

**Cost:** ~$20 contingency

---

### Day 6 — 2026-04-28 — Final Experiments + Figure Generation
- Re-run everything end-to-end with finalized configs
- Generate 6 paper figures:
  1. Architecture diagram
  2. Headline: cost-adjusted accuracy curve (Pareto: tokens vs accuracy across all methods)
  3. Calibration reliability diagram (before/after calibration)
  4. Ensemble vs single-judge discrimination gap
  5. Cross-benchmark generalization (GSM8K → MATH → HumanEval)
  6. Streaming deployment latency histogram (live numbers from deployed endpoint)

**Success criteria:** All 6 figures rendered, ready to drop into paper.

**Cost:** ~$15

---

### Day 7 — 2026-04-29 — **DECISION GATE** + Paper Draft Day 1
**Morning decision:** Do we have a clean main-track story?
- ✅ If yes: continue main-track sprint
- ❌ If no: pivot to workshop submission (May 15) + ICLR 2027 main submission plan

Assuming main-track:
- Draft paper sections:
  - Introduction (1.5 pages)
  - Related Work (1 page) — PRM800K, Let's Verify Step by Step, Scaling LLM Test-Time Compute, s1, Math-Shepherd, OmegaPRM
  - Method (2.5 pages) — MC-rollout supervision, ensemble calibration, streaming controller
  - Experiments setup (0.5 page)

**Cost:** $0 (all writing)

---

### Day 8 — 2026-04-30 — Paper Draft Day 2
- Finish results + ablations + figures + discussion sections:
  - Results (2.5 pages)
  - Analysis / Ablations (1.5 pages)
  - Discussion + Limitations + Broader Impact (1 page)
  - Appendix: all detailed tables, failure cases, hyperparameters

**Success criteria:** ~8-page draft with all numbers, ready for self-review.

---

### Day 9 — 2026-05-01 — Self-Review + Polish
- Aggressive self-edit pass: cut ~20% for clarity
- Figure + table polish
- LaTeX build checks
- Reference check
- Generate reproducibility appendix

---

### Day 10 — 2026-05-02 — Submission Day
- Final LaTeX build
- Submit to NeurIPS 2026
- arXiv preprint submission (same day)
- GitHub repo published (or kept local per decision)

---

## Budget Ceiling

| Day | Cost (GPU + API) | Cumulative |
|---|---:|---:|
| Already spent | ~$2.50 | $2.50 |
| Day 1 | $30 | $32.50 |
| Day 2 | $25 | $57.50 |
| Day 3 | $40 ($15 GPT-4o API included) | $97.50 |
| Day 4 | $20 | $117.50 |
| Day 5 (buffer) | $20 | $137.50 |
| Day 6 | $15 | $152.50 |
| Days 7–10 | $0 (all writing) | $152.50 |
| **Total** | **$152.50 / $200 credit** | 76% consumed |

Leaves ~$47 buffer for the unexpected. **Never exceed $180 total.**

---

## Parallel-Agent Assignment Playbook

At any given time, we'll have up to **4 Claude Code agents running concurrently**:
- 1 `main` (me — coordinating, interpreting results, handling model swaps)
- 1 `data` (long-running trajectory/judgment generation)
- 1 `train` (CPU-only neural PRM training, doesn't block Azure)
- 1 `baselines` (independent baseline implementations)

Rules:
- Each agent gets its own `PYTHONPATH` + `VLLM_BASE_URL` env, writes to its own `data/raw/<agent>/*.parquet`
- No two agents touch the same Azure YAML simultaneously; model swaps go through `main`
- Each agent logs to `logs/<agent>_<timestamp>.log` for postmortems

---

## Sacrifice list (things NOT in this paper)

To keep scope tight:
- ❌ Training our own reasoning model (pure inference paper)
- ❌ SFT or DPO of the judges (open-weights, zero-shot)
- ❌ Full theoretical analysis of calibration (empirical-only)
- ❌ Multi-modal extensions (text only)
- ❌ Industrial-scale deployment (research artifact, not production)
- ❌ Model-distillation angle (orthogonal)

If a reviewer asks "why didn't you do X?" the answer is "scope; see future work section."

---

## Paper Outline Mapping

| Section | Page target | Key content | Source data |
|---|---:|---|---|
| Introduction | 1.5 | Problem framing, three contributions | — |
| Related Work | 1 | PRM800K, o1/R1, Math-Shepherd, s1 | — |
| Method | 2.5 | Ensemble judges, MC step labels, streaming controller | `judgerm/` package |
| Experimental Setup | 0.5 | Datasets, models, hardware, budget | `infra/` scripts |
| Main Results | 2.5 | 3 benchmarks × 4 methods; the headline table | `experiments/ablations/` |
| Analysis + Ablations | 1.5 | Calibration, ensemble size, feature importance, threshold sweep | `experiments/ablations/` |
| Discussion + Limitations | 1 | Scope honesty, compute cost of method, deployment reality | — |
| References | 1 | Cite ~30 key papers | — |
| Appendix | 4+ | All tables, failure cases, repro instructions | — |

**Target: 9 main-paper pages + 4+ appendix pages.**

---

## 🔥 The Minimum-Viable-Submission Threshold

For the paper to be credibly main-track, it MUST have ALL of these by Day 7:

- [ ] ≥5,000 trajectories across ≥3 benchmarks
- [ ] MC-rollout step-level supervision (not trajectory-level)
- [ ] Neural PRM head (not just logistic regression)
- [ ] Streaming early-stop endpoint verified with ≥100 live queries
- [ ] GPT-4o judge baseline (sanity ceiling)
- [ ] Best-of-N + s1 baselines (bread-and-butter)
- [ ] Ablations: calibration on/off, ensemble vs single, feature importance
- [ ] Cross-dataset transfer demonstrated
- [ ] Reproducibility appendix

Anything missing on Day 7 → workshop submission path.

---

## Commit cadence

- **Every day:** one git commit summarizing experiments run that day
- **End of each day:** update this `PAPER_PLAN.md` with what got done and what slipped
- **Every 2 days:** snapshot parquet/csv artifacts to `experiments/snapshots/`

---

## Communication contract (with Claude agents)

1. Each agent reports in a structured log: `✅ done / ⚠️ blocked / ❌ failed`
2. Agents do NOT submit anything to Azure from their own context (to avoid model-swap conflicts) — they queue requests in a shared file that `main` drains serially.
3. When an agent hits a decision point (which quantization variant? which dataset split?) it asks — no autonomous expansion.
4. Budget guard: if cumulative Azure spend ≥ $150, all agents halt pending manual approval.

---

## Final word

This is a genuine sprint. Not theater. There is no sub-plan B; if Day 7 goes sideways, we ship to a workshop. No point submitting a weak main-track paper.

**Start Day 1 tomorrow with: Math-Shepherd step labels + scale-up trajectory generation. Everything else follows from those.**
