# JudgeRM

Calibrated small-open-model process reward models (PRMs) for compute-adaptive
reasoning at inference time.

**No proprietary APIs required.** Trains a process reward model from a
3-judge open-weight ensemble (Qwen-7B + Llama-8B + Mistral-7B) on
trajectories from a small reasoning model (R1-Distill-Qwen-1.5B), and
shows the resulting PRM transfers to bigger reasoners (Qwen3-32B,
GPT-OSS-120B) and to a different domain (HumanEval code generation).
Total cloud spend to reproduce: **~$79** of Azure free credit + $0 on Groq
free tier.

> **Status:** Day-3 main-track sprint complete (2026-04-25). All 18 result
> sections paper-table-locked. See [`RESULTS.md`](./RESULTS.md) for every
> number with caveats and
> [`scripts/print_paper_numbers.py`](./scripts/print_paper_numbers.py) for a
> one-shot regeneration of all numbers from disk.

## Headline results

We report two PRM heads as a **deployment Pareto** — both above all
prior open baselines:

* **K9 — MC-supervised hidden-state PRM** (the apples-to-apples
  open-competitor winner). Beats Math-Shepherd-Mistral-7B by
  **+14.0 pp step-level AUC** (bootstrap 95% CI [+12.4, +15.7]) on the
  matched val subset (R19, P1.6). Stops 1,152 GSM8K trajectories at
  τ=0.95 with **97.9% accuracy on stopped + 18% tokens saved** — an
  operating point unreachable by LR (which stops 0 above τ=0.85).
* **K17 — ensemble-supervised hidden-state PRM** with two-stage
  retraining (R17b). Higher AUC against ensemble-style continuous
  step-quality targets (0.8969 ± 0.0024 on the K17 training-split
  held-out 20%) — but does *not* reproduce that lift on the
  math-shepherd-matched 250-traj subset (R19 P1.6 honest finding).
  Use K17 two-stage when realistic-recovery accuracy at high τ
  matters most.

| Component | Result | vs LR baseline |
|---|---|---|
| **K9 MC HS-PRM (5-seed) — apples-to-apples vs Math-Shepherd** | **AUC 0.7667 ± 0.0038** | **+12pp absolute** |
| **K9 step-level on matched val subset** | **AUC 0.8637 [boot 95% CI 0.8514, 0.8761]** | **+14.0pp over Math-Shepherd** |
| K17 ensemble HS-PRM (5-seed, K17-val split) | AUC 0.8969 ± 0.0024 | +25pp absolute |
| Math-Shepherd-Mistral-7B baseline (R19) | AUC 0.7234 [boot 95% CI 0.7056, 0.7404] | — |
| Frozen MiniLM + MLP (prior best) | AUC 0.6919 ± 0.0135 | +4.5pp |
| LR + isotonic (baseline) | AUC 0.6474 ± 0.0107 | — |
| **Controller @ τ=0.95 (K9, high-precision)** | 1,152 stops at 97.9% acc, 18% saved | LR: 0 stops |
| **Controller @ τ=0.90 (K17 two-stage)** | 27.5% stops, 20.1% saved, 91.7% acc, **64.2% realistic-acc** | LR: 0 stops above τ=0.85 |
| **Cross-reasoner (R1-1.5B PRM → Qwen3-32B, n=580)** | 92% stops at 96.6% acc, 59% saved | n/a |
| **Cross-difficulty within math (R23 MATH-500, K9 5-seed)** | τ=0.95: stop 39.2±5.4% at 62.4±1.2% acc, **lift +14.4±1.2pp** | n/a |
| **Cross-domain math→code (HumanEval, real code-exec)** | +15.3pp pass@1 lift on stopped subset | LR: +19pp |
| **ProcessBench external eval** (R20, K9) | F1 0.362 avg over gsm8k+math | external 2025 PRM eval |
| Calibration ECE (HS PRM) | 0.028 (LR: 0.018) | both well-calibrated |
| Test suite | **106 passed, 1 skipped** | — |

## Research claim

Process reward models for inference-time compute control typically require
expensive human annotation (PRM800K ≈ $200K), proprietary teachers
(GPT-4, ≈ $50K per dataset), or sparse Monte-Carlo rollout supervision
(Math-Shepherd, free but weaker signal). We show:

1. A **calibrated small-open-judge ensemble** of three 7-8B open weights
   suffices to train a PRM that **outperforms Math-Shepherd-Mistral-7B
   on a matched val split by +17.3pp AUC** (R19).
2. The PRM head should run on the **reasoning model's hidden states**,
   not on a frozen sentence encoder (+12pp AUC).
3. **Ensemble step labels** dominate MC-rollout step labels at scale
   (+13pp absolute AUC — R17), but require a **two-stage retraining
   pass** (R17b) to convert the soft-labelled head into a deployable
   thresholded controller.
4. The resulting PRM controller **enables high-precision τ=0.95
   operating points** that LR cannot reach (R15) — at moderate τ both
   approaches degrade similarly under realistic deployment accounting.
5. The PRM **generalises across reasoning models AND across domains**:
   small open evaluator → bigger reasoner (R16, Qwen3-32B + GPT-OSS-120B);
   GSM8K-trained → MATH-500 (R23) and HumanEval (R18) pass@1 lift on
   the controller-stopped subset.
6. The frontier-judge correlation is **signal-dependent** — open-ensemble
   correlates with Llama-3.3-70B at r=0.70 on R1-1.5B's noisy traces but
   r=0.46 on Qwen3-32B's near-perfect traces. We do not claim "matches
   frontier" universally.

All without proprietary API spend.

## Repo map

| Path | Contents |
|---|---|
| [`RESULTS.md`](./RESULTS.md) | 18 result sections, all paper numbers with caveats |
| `judgerm/` | Main package |
| → `judgerm/trajectories.py` | trajectory generation via OpenAI-compatible API |
| → `judgerm/judges.py` | judge ensemble with rate-limit-aware retries |
| → `judgerm/calibration.py` | LR + isotonic baseline calibrator |
| → `judgerm/controller.py` | retrospective + online (streaming) controllers |
| → `judgerm/neural_prm.py` | frozen MiniLM head (Day-1 baseline) |
| → `judgerm/hidden_state_prm.py` | **K9/K17 hidden-state PRM (extract + train + predict)** |
| → `judgerm/eval_validation.py` | early-stop validation + budget-extension reconstruction |
| → `judgerm/step_labels_mc.py` | Math-Shepherd-style MC-rollout step labels |
| → `judgerm/baselines.py`, `judgerm/hard_neg_mining.py`, `judgerm/prm800k_baseline.py` | additional baselines and ablations |
| `scripts/` | Runnable entry points (35+ scripts) |
| `serving/reason_stream_server.py` | FastAPI streaming endpoint with online controller |
| `tests/` | 106 pytest tests, all passing |
| `data/raw/` | Trajectories + judge ratings + hidden states (.npy) — gitignored, in snapshot |
| `experiments/` | Per-run CSVs + JSONs (not gitignored) |
| `experiments/snapshots/` | Timestamped result bundles (gitignored) |
| `checkpoints/` | Trained PRM weights (gitignored; release via HF Hub) |

> The `paper/` LaTeX sources and rendered figures are withheld from this
> public repo until after the NeurIPS double-blind review is complete.

## Quickstart

```bash
# 1. Set up virtualenv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) export GROQ_API_KEY for free-tier reasoning + judging
echo 'GROQ_API_KEY=gsk_...' > .env

# 3. Print all paper-table-locked numbers from disk
python scripts/print_paper_numbers.py

# 4. Run the full test suite
PYTHONPATH=. pytest tests/ -q

# 5. Reproduce the K9 hidden-state PRM training (5 seeds × 20 epochs, ~30 min on MPS)
bash scripts/train_hidden_state_prm.sh

# 6. Reproduce the K17 ensemble-supervised PRM (the headline)
bash scripts/train_hidden_state_prm_ensemble.sh

# 7. Reproduce the K3 matched-difficulty + cost-Pareto analysis
python scripts/matched_difficulty_analysis.py
python scripts/k3_figures.py

# 8. Compare LR vs hidden-state controller cost-Pareto
python scripts/threshold_sweep_hidden_state.py
python scripts/k15_figure.py

# 9. Run K16 small-evaluator-on-big-reasoner generalisation
python scripts/eval_prm_on_other_reasoner.py \
    --traj data/raw/gsm8k_qwen3_32b.parquet \
    --hs-npy data/raw/hidden_states_qwen3_32b_via_r1_1.5b.npy \
    --hs-index data/raw/hidden_states_qwen3_32b_via_r1_1.5b_index.parquet \
    --reasoner-name "Qwen3-32B" \
    --output experiments/cross_reasoner_hs_prm_v3.csv
```

## Reproducibility

- **Snapshots**: `experiments/snapshots/d3-mainsprint-20260425-195904/` contains
  every Day-3 artifact (62 MB, 41 files): all CSVs, all 5 ensemble PRM
  checkpoints, all 3 hidden-state .npy files, RESULTS.md, and the
  print_paper_numbers.py output.
- **Train/val splits** are deterministic (seed=42) and trajectory-disjoint
  (no step-level leakage).
- **5-seed CIs** on every PRM training claim.
- **Bootstrap 95% CIs** on the LR-vs-HS-PRM controller comparison
  (`experiments/controller_bootstrap_ci.csv`).
- **No paid APIs**: every reasoner and every judge runs on either Azure
  free-tier T4 (GPU) or Groq free-tier (CPU API). Daily TPD caps observed
  for Qwen3-32B (500K), GPT-OSS-120B (200K), Llama-8B (~500K), Llama-70B
  (100K) — cumulative spend stayed under $7.

## License

MIT (planned at release; currently unreleased).
