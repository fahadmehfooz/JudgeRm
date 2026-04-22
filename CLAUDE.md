# JudgeRM — Claude Code session context

**Read this file first.** It primes the next Claude Code session so we pick up fast.

---

## Project in one line

Calibrated **small-open-model** LLM-as-judge process reward models (PRMs) for compute-adaptive reasoning at inference time. **No proprietary APIs required.** Target: NeurIPS / ICLR workshop paper + arXiv + public GitHub.

**Full plan:** see `PLAN.md` in this directory. 259 lines. Read it before proposing any change to scope.

**Status:** Plan committed. No code written yet. Starting point = Phase R1 (trajectory generation + judge pipeline).

---

## Working agreement (user-requested, non-negotiable)

Carries over from the `mlops-azure-demo` project:

1. **One logical unit at a time.** Don't batch multiple files/commands.
2. **After each step, report three things:**
   - ✅ What was done (files touched, commands run)
   - 🎯 What we achieved (concrete capability unlocked)
   - 👀 What to review (specific files + what to look for)
3. **Then STOP and wait for approval.** No "and I also did Y while I was at it."
4. **User reviews to learn**, not just approve. Explain *why* in each step's report.
5. **If tests fail or state drifts, STOP and report.** Don't auto-fix without approval.
6. **Ask for decisions before acting** when a decision is needed.

---

## Azure setup (already done — reuse via `mlops-azure-demo`)

The serving infrastructure lives in `~/Desktop/mlops-azure-demo/`. We'll REUSE it for JudgeRM's Phase R3/R4 deployment — just swap the model via `containerapp.yaml`.

- **Azure account:** `fahiii1211@gmail.com`
- **Subscription ID:** `3f96023b-3a3f-48c9-bc93-7a6b2031e38d`
- **Quota:** `FreeTrial_2014-09-01` (~$200 credit, spending limit ON — cannot overspend)
- **Resource group:** `mlops-azure-demo-rg` (East US)
- **Reusable resources:** `mlops-logs` (Log Analytics), `mlops-env` (Container Apps env with `gpu-t4` workload profile)
- **Container App (`mlops-vllm`):** currently DELETED. Run `~/Desktop/mlops-azure-demo/infra/up.sh` to restore.

### Critical cost rules
- **`min_replicas=0` always.** Only flip to 1 via `warm.sh` for active sessions.
- **Run `cool.sh` or `down.sh` at the end of every session.** T4 GPU is ~$0.53/hr; a forgotten zombie costs $12/day.
- **Both `warm.sh` and `cool.sh` auto-deactivate old revisions** (zombie killer, learned the hard way).
- If the Azure credit hits $0, Azure auto-suspends everything — can't overspend. But budget matters for the full project (~$100 target).

### Switching the model (for JudgeRM)
JudgeRM uses **`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`** as the reasoning base. To switch:

Edit `~/Desktop/mlops-azure-demo/infra/containerapp.yaml`, change the first arg under `args:`:
```yaml
args:
  - deepseek-ai/DeepSeek-R1-Distill-Qwen-7B    # was: Qwen/Qwen2.5-7B-Instruct-AWQ
  - --max-model-len
  - "8192"                                     # was: "4096" — R1 needs longer context
  - --gpu-memory-utilization
  - "0.9"
```

Then: `~/Desktop/mlops-azure-demo/infra/up.sh`

---

## API keys / env vars needed for this project

**NONE required. This project is fully open-model / self-hosted by design.** That's a research feature, not a limitation — see PLAN.md's "Why small open judges matter" section.

Optional:
```bash
# HuggingFace (only if any gated model/dataset; most we use are ungated)
HF_TOKEN=hf_...

# W&B (only if we want to track PRM training runs — nice-to-have, not required)
WANDB_API_KEY=...

# GPT-4o for a ONE-OFF validation sample (~$3 spend, purely optional)
# Used to produce "our 7B ensemble correlates with GPT-4o at X%" for the paper
OPENAI_API_KEY=sk-...
```

**Azure** is managed via `az login` in the shell. No explicit key needed; the az CLI uses the cached token.

**Key management advice:** if you do set any of the above, put them in `.env` (gitignored). Never echo them into Claude Code's chat or include in commits.

---

## Repo structure (target, from PLAN.md)

```
JudgeRM/
├── CLAUDE.md                 ← this file
├── PLAN.md                   ← research plan
├── README.md                 ← (to write)
├── .gitignore                ← (to write — must include .env, checkpoints/, data/raw/)
├── pyproject.toml            ← (to write)
├── requirements.txt          ← (to write)
├── judgerm/                  ← main package
│   ├── trajectories.py
│   ├── judges.py
│   ├── calibration.py
│   ├── prm.py
│   ├── controller.py
│   └── eval.py
├── scripts/                  ← runnable entry points
├── serving/                  ← FastAPI /v1/reason route (integrates with mlops-azure-demo)
├── notebooks/
├── data/                     ← gitignored raw data; parquet summaries OK
├── checkpoints/              ← gitignored; release via HF Hub
├── experiments/              ← CSVs + configs for each run
├── paper/                    ← main.tex + figures
└── tests/
```

---

## User profile (for framing technical depth)

- Kaggle Grandmaster
- Founding AI engineer at MenuData — has shipped SFT + GRPO training with custom reward functions (n-gram overlap + embedding similarity), built LLM-as-judge eval loops at production scale (100K+ items, 85%+ accuracy)
- Strong ML/research chops; new to some MLOps/ops vocabulary but picking up fast
- Job-searching — targeting Research Scientist / Applied Scientist roles
- Budget-constrained (personal project, no company credit card)

**Implication:** don't over-explain ML concepts (SFT, DPO, PRM, calibration, RL are native vocab). DO explain infra/ops/protocol concepts (MCP, KEDA, YAML semantics, etc.). Lead with rigor and measurement — he reads `TDD/ablations/numbers` as first-class signal.

---

## Next step when a session starts

If a new Claude Code session starts and the user says "kickoff R1" or similar:

1. Scaffold `judgerm/` package (empty `__init__.py`, then `judges.py` first)
2. Write judge prompt templates (careful — these are research-critical)
3. Swap the vLLM model on `mlops-azure-demo` → `DeepSeek-R1-Distill-Qwen-7B` (see "Switching the model" above). Bring warm.
4. Write `trajectories.py` — small first run, 10 problems, verify pipeline end-to-end
5. If trajectory pipeline works: generate 1K trajectories
6. Now cycle the SAME T4 replica through 3 judge models by editing `containerapp.yaml` and re-applying: Qwen2.5-7B-Instruct → Llama-3.1-8B-Instruct → Mistral-7B-Instruct-v0.3. Each takes a cold-start (~5 min) then judges at ~20 judgments/sec.
7. STOP and review with user before running the full 5K+ job

**Do not skip step 4.** Running a 10K-trajectory job on a broken pipeline wastes money AND time.

**Note on judge rotation:** we cycle through judges on the SAME Container App by changing the `--model` arg in `containerapp.yaml`. This is cheaper than running 3 parallel Container Apps. Plan: judge batches sequentially.

---

## Important resources / references

- Base reasoning model: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
- Benchmarks:
  - GSM8K — https://huggingface.co/datasets/openai/gsm8k
  - MATH — https://huggingface.co/datasets/hendrycks/competition_math
  - GPQA — https://huggingface.co/datasets/Idavidrein/gpqa (licensed, check before use)
- Prior work (must-read for context):
  - "Let's Verify Step by Step" (Lightman et al., 2023)
  - "Scaling LLM Test-Time Compute..." (Snell et al., DeepMind 2024)
  - "s1: Simple Test-Time Scaling" (Muennighoff et al., 2024-2025)
- TRL (training library): https://github.com/huggingface/trl
- vLLM (serving): https://github.com/vllm-project/vllm

---

## Do NOT do without explicit approval

- Push code to any public GitHub repo (user has declined GitHub commits so far)
- Set `min_replicas > 0` on any Azure Container App for >20 min
- Spend >$5 on judge API calls in one pass (scale up only after small-batch verification)
- Commit any `.env` file, any checkpoint, any `data/raw/` content
- Deploy a new Container App without running `warm.sh`'s zombie-cleanup logic

---

**Start of session checklist for next time:**
- [ ] Read `PLAN.md` in full
- [ ] Check `.env` has OPENAI_API_KEY + ANTHROPIC_API_KEY set
- [ ] Verify Azure state: `az containerapp list -g mlops-azure-demo-rg -o table`
- [ ] Confirm user's goal for the session (R1 kickoff? R1 continuation? planning?)
- [ ] Show this CLAUDE.md + PLAN.md summary before proposing first action
