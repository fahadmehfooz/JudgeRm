# JudgeRM — Research Project Plan

**Working title:** *JudgeRM: Distilling Process Reward Models from LLM-as-Judge for Compute-Adaptive Reasoning at Inference Time*

**Owner:** Fahad Mehfooz
**Started:** 2026-04-21
**Target venues:** NeurIPS 2026 Efficient ML workshop (realistic) · ICLR 2027 / NeurIPS 2026 main track (stretch) · COLM
**Total budget estimate:** ~$100 (free tier + $200 Azure credit with headroom)

---

## Pitch (elevator version)

> Process Reward Models improve reasoning but require expensive human annotation (PRM800K cost ~$200K) or strong proprietary teachers (GPT-4). I show that a **small open-model ensemble** (7B-scale: Qwen2.5-7B + Llama-3.1-8B + Mistral-7B) can replace human labelers — with proper calibration — producing a PRM that controls inference-time compute **adaptively**. On GSM8K / MATH / GPQA, the method matches fixed-budget accuracy with ~40% fewer reasoning tokens. **Fully reproducible with open weights; no proprietary API calls required.**

---

## Literature scan & the gap we target

| Work | Contribution | Gap it leaves |
|---|---|---|
| **Let's Verify Step by Step** (OpenAI, 2023) | PRM trained on 800K human-labeled steps (PRM800K) | Human labels prohibitively expensive |
| **Scaling LLM Test-Time Compute** (DeepMind, 2024) | Budget-forcing + best-of-N with verifiers | Fixed budget per query |
| **s1: Simple test-time scaling** (late 2024) | Budget-forcing suffices; simple works | No adaptivity — every query gets same budget |
| **DeepSeek-R1 / o1** | Long CoT via RL | Fixed "thinking" — no per-query adaptation |
| **Process Reward Models (various)** | Improve reasoning via step-level rewards | Training-data bottleneck remains |
| **ReST, ReST-EM** | Self-generated trajectory data for RL training | Policy training focus, not reward model |

### The gap in one sentence
**Nobody has shown a rigorously calibrated process reward model distilled from a *small open-model judge ensemble* (no frontier API, no human labels), deployed as an adaptive-budget controller at inference with real production latency/cost numbers.**

### Why small open judges matter (the bold claim)
The field assumes frontier models (GPT-4, Claude) are needed for reliable LLM-as-judge signal. Recent work (e.g., judge-model evaluations in LiveBench, JudgeBench) is beginning to question this. If we can show that a **small open-model ensemble is sufficient** for PRM distillation, we (a) make PRM training genuinely cheap, (b) eliminate reproducibility concerns from proprietary APIs, and (c) challenge a prevailing assumption. That's a counter-intuitive finding — reviewer catnip.

---

## Three novel contributions

1. **Calibrated small-open-judge ensemble PRM training recipe**
   - **Fully open** multi-model judge ensemble: Qwen2.5-7B-Instruct + Llama-3.1-8B-Instruct + Mistral-7B-Instruct-v0.3 (all self-hosted via vLLM on T4)
   - Temperature scaling + isotonic regression on judge scores → proper calibration
   - Hard-negative mining from high-judge-disagreement trajectories
   - No proprietary APIs in the loop — 25× cheaper than GPT-4o-based distillation and fully reproducible

2. **Token-level adaptive budget controller**
   - PRM confidence drives an **early-stopping** rule during reasoning: stop if confidence > τ and prediction is stable across 2 steps; continue otherwise
   - Uses *calibrated* confidence, not raw logits — key for when-to-stop decisions

3. **Production deployment validation**
   - Not a purely academic paper: reuse the existing `mlops-azure-demo` stack (vLLM + FastAPI + Azure Container Apps)
   - Report **real** serving latency + cost savings — rare in test-time-compute papers
   - Moat: any serious research group can reproduce the method; few bother to productionize

---

## Research plan (phases)

Each phase is a reviewable chunk with a clear artifact.

### Phase R1 — Trajectory generation + judge pipeline (2 weeks)
**Goal:** produce a dataset of ~50K `(step, score, uncertainty)` tuples.

- Base reasoning model: **DeepSeek-R1-Distill-Qwen-7B** (or Qwen2.5-Math-7B as backup)
- Datasets: GSM8K train, MATH train, optional GPQA (if license allows)
- Per problem: sample 5 trajectories at `temperature=0.7`; segment each into reasoning steps
- Judge ensemble (**all self-hosted on T4**, swapped in/out via `containerapp.yaml`):
  - **Qwen2.5-7B-Instruct** (AWQ)
  - **Llama-3.1-8B-Instruct** (AWQ)
  - **Mistral-7B-Instruct-v0.3** (AWQ)
- Diversity rationale: three distinct model families → reduces per-family judge bias
- Store: `(problem_id, trajectory_id, step_id, step_text, judge_scores[3], disagreement)`
- Artifact: `data/traj_v1.parquet`

**Budget:** ~$20 total Azure T4 time (trajectory generation + three judge passes, each reusing the same T4 replica by cycling through models).

**Optional validation step (stretch):** sample 500-1K steps → query GPT-4o ONCE for ground-truth correlation check. Reports "our 7B ensemble agrees with GPT-4o at X%." Costs ~$3. Purely validation — not in the training loop.

### Phase R2 — PRM training + calibration (1 week)
**Goal:** a small PRM head that returns **calibrated** per-step quality scores.

- Freeze the reasoning-model backbone; extract hidden states at step boundaries
- Train a shallow MLP regression head on aggregate judge scores
- Hold out 10% of problems for calibration
- Apply temperature scaling on logits; then isotonic regression on the scaled probabilities
- Validate calibration with **ECE** (expected calibration error) and **Brier score**
- Artifact: `checkpoints/judgerm_v1.safetensors` + calibration parameters

**Budget:** ~$15 Colab A100 OR free on Kaggle P100.

### Phase R3 — Adaptive-budget controller (1 week)
**Goal:** an inference-time decision procedure that uses the PRM to stop or continue.

- Extend `mlops-azure-demo/app/main.py` with a new route: `/v1/reason`
- Inside: generate reasoning step-by-step (use vLLM's incremental decoding)
- After each step, compute calibrated PRM confidence
- Stop if confidence > τ AND answer prediction stable across 2 consecutive steps
- τ is the main hyperparameter — sweep on val set

**Artifact:** working FastAPI endpoint + controller module `app/judgerm/controller.py`.

### Phase R4 — Evaluation (2 weeks)
**Benchmarks:** GSM8K, MATH, GPQA-Diamond subset, optional HumanEval.

**Baselines to compare against:**
- Fixed budget — vanilla R1-distill at {512, 1024, 2048, 4096} token budgets
- Best-of-N self-consistency (N=4, 8, 16)
- Majority voting
- Budget-forcing (s1-style)
- Upper bound: PRM800K-trained PRM (if time + budget permit)

**Primary metrics:**
- **Cost-adjusted accuracy** = accuracy / mean-tokens-generated (our headline)
- Accuracy at fixed compute budget
- Tokens-to-correct distribution (key plot)
- Calibration: ECE, Brier, reliability diagram
- **Production latency** (p50/p95/p99 TTFT, e2e)

**Ablations (the Kaggle-GM superpower):**
- Single judge vs 3-model ensemble (how much does ensembling help?)
- Model-family diversity: Qwen-only ensemble vs Qwen+Llama+Mistral mix
- Uncalibrated vs calibrated scores (does calibration actually matter?)
- Confidence threshold τ sweep
- Reasoning models: R1-distill-7B vs R1-distill-1.5B vs Qwen-Math
- Backbone freezing vs fine-tuning the head
- **Judge size ablation** (optional, paper bonus): 7B ensemble vs single-70B (if we can afford an A100 day) vs GPT-4o on small subset — proves 7B ensemble's sufficiency

### Phase R5 — Paper writing (2 weeks)
- Draft targeting NeurIPS / ICLR format (~9 pages + appendix)
- Figures: headline cost-accuracy plot, calibration diagram, ablation tables
- Limitations section (be honest — single-domain risks, judge biases)

### Phase R6 — Release (1 week)
- arXiv preprint
- GitHub repo: code + data (synthetic tracks) + trained PRM checkpoints
- Technical blog post + LinkedIn announcement
- Submit to workshop + main track in parallel where allowed

**Total timeline:** ~9 weeks part-time.

---

## Budget breakdown

| Category | Cost |
|---|---|
| Azure T4 time — trajectory generation | ~$10 |
| Azure T4 time — 3× self-hosted judge passes | ~$15 |
| PRM training (Kaggle P100 free tier, fallback Colab A100) | $0–15 |
| Serving eval + deployment testing | ~$15 |
| Optional GPT-4o validation on 500-1K steps | ~$3 |
| Buffer for iteration / debugging cold-starts | ~$20 |
| **Total** | **~$60–80** |

Well inside the $200 Azure credit. **No required API spend.** Optional GPT-4o validation is tiny ($3) and only if we want a ground-truth correlation number for the paper.

---

## Venue strategy

| Tier | Venue | Fit | Probability |
|---|---|---|---|
| **Base case** | NeurIPS 2026 Efficient ML workshop | Perfect thematic fit | **High** |
| **Base case** | ICLR 2027 Tiny Papers / Blog Track | Alt workshop route | High |
| **Stretch** | ICLR 2027 main track | "Inference time" is hot | Medium |
| **Stretch** | NeurIPS 2026 main track | Higher bar but fits | Medium |
| **Natural home** | COLM 2026 (Conference on Language Modeling) | Purpose-built for this work | Medium-High |
| **Fallback** | arXiv preprint only | Still strong recruiter signal | Guaranteed |

Even the fallback (arXiv + open GitHub) is a materially stronger Research Scientist application signal than most applied engineers have.

---

## Deployment (reuses existing stack)

```
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI middleware                                             │
│  POST /v1/reason                                                │
│    ├─▶ generate next reasoning chunk (vLLM incremental)         │
│    ├─▶ extract step embedding → PRM → calibrated confidence     │
│    ├─▶ if confidence > τ AND answer stable: STOP                │
│    │   else: continue                                           │
│    └─▶ emit SSE with answer + tokens_used + confidence trace   │
└─────────────────────────────────────────────────────────────────┘
           ▲
           └─── Azure Container Apps (vLLM + PRM head colocated on one GPU)
                Same stack as mlops-azure-demo (reused)
```

Section 5 of the paper: **"Production Deployment — Real-World Latency and Cost at Serving Scale"**. Few test-time-compute papers include this. Your moat.

---

## Why this fits my specific profile

1. **Kaggle GM** → rigorous benchmarks + ablations are table stakes for me
2. **SFT + GRPO experience (MenuData)** → PRM training + RL plumbing feels natural
3. **LLM-as-judge at scale (MenuData with small open models)** → direct expertise in judge reliability AND a prior that small/mid-size open models can judge effectively — the core assumption this paper validates rigorously
4. **mlops-azure-demo stack** → deployment validation comes essentially free; judge-model swapping is a one-line YAML change
5. **Story coherence** → "I built LLM-as-judge in industry → I researched HOW to make it rigorous at minimal cost → I shipped the research with full open reproducibility"

---

## Repo structure (target)

```
JudgeRM/
├── PLAN.md                           # this file
├── README.md                         # project intro
├── LICENSE                           # MIT or similar
├── pyproject.toml                    # deps + ruff + pytest config
├── requirements.txt
├── data/
│   ├── raw/                          # generated trajectories (gitignored after release)
│   ├── processed/                    # parquet files
│   └── README.md                     # data provenance + licensing
├── judgerm/
│   ├── __init__.py
│   ├── trajectories.py               # generate trajectories via vLLM
│   ├── judges.py                     # judge ensemble (GPT-4o, Claude, Llama)
│   ├── calibration.py                # temperature scaling + isotonic regression
│   ├── prm.py                        # PRM head training + inference
│   ├── controller.py                 # adaptive-budget decision logic
│   └── eval.py                       # benchmark runner
├── scripts/
│   ├── generate_trajectories.py
│   ├── train_prm.py
│   ├── calibrate.py
│   ├── evaluate.py
│   └── ablations.py
├── serving/
│   └── reason_route.py               # FastAPI /v1/reason route
├── notebooks/
│   ├── 01_judge_agreement_analysis.ipynb
│   ├── 02_calibration_plots.ipynb
│   └── 03_ablation_figures.ipynb
├── checkpoints/                      # gitignored; released via HF Hub
├── experiments/
│   ├── phase_r4_baselines/
│   └── phase_r4_ablations/
├── paper/
│   ├── main.tex
│   ├── figures/
│   └── bib.bib
└── tests/
    ├── test_calibration.py
    ├── test_controller.py
    └── test_judges.py
```

---

## Success criteria

1. **Beat fixed-budget baseline** by ≥20% cost savings at matched accuracy (strong evidence of novelty)
2. **ECE ≤ 0.05** after calibration (proves calibration contribution)
3. **Ablation matters:** single-judge vs ensemble must show meaningful gap (justifies complexity)
4. **Production numbers:** at least 1 full hour of serving traffic with p95 latency reported
5. **Repo + preprint** public by end of Phase R6
6. **At least one workshop acceptance** at a top venue

---

## Next concrete step (when you're ready)

Say **"kickoff R1"** and we'll:
- Scaffold `JudgeRM/judgerm/` package
- Write `judgerm/trajectories.py` (trajectory generation via vLLM — reuse mlops-azure-demo's endpoint)
- Write `judgerm/judges.py` (judge prompts + ensemble logic)
- Create a small `scripts/generate_trajectories.py` to produce the first 1K trajectories as a sanity check
- All local + judge-API work, no large Azure spend yet

Until then this plan lives here as the north star.
