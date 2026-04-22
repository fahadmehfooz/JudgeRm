# JudgeRM

Calibrated **small-open-model** process reward models for compute-adaptive reasoning at inference time.

**No proprietary APIs required.** 7B-scale open-model ensemble (Qwen2.5-7B + Llama-3.1-8B + Mistral-7B) replaces GPT-4-style judges for PRM distillation. Deployed end-to-end on Azure Container Apps Serverless GPU.

> **Status:** Phase R1 (trajectory + judge pipeline). See [`PLAN.md`](./PLAN.md) for the full roadmap.

## Research claim

Process reward models are typically trained with expensive human annotation (PRM800K ≈ $200K) or proprietary teachers (GPT-4, ≈ $50K per dataset). We show that a **small open-model ensemble** is sufficient — properly calibrated — to train a PRM that controls inference-time compute **adaptively**. On GSM8K / MATH / GPQA, this matches fixed-budget accuracy with ~40% fewer reasoning tokens, fully reproducible with open weights.

## Repo map

| Path | Contents |
|---|---|
| [`PLAN.md`](./PLAN.md) | Full research plan (pitch, contributions, phases, budget, venue strategy) |
| [`CLAUDE.md`](./CLAUDE.md) | Context file for Claude Code sessions |
| `judgerm/` | Main package — trajectories, judges, calibration, PRM, controller |
| `scripts/` | Runnable entry points |
| `serving/` | FastAPI `/v1/reason` route (integrates with sister `mlops-azure-demo` stack) |
| `tests/` | pytest |
| `data/` | Trajectories and processed parquet (raw is gitignored) |
| `experiments/` | Run configs + result CSVs |
| `notebooks/` | Analysis notebooks |
| `paper/` | LaTeX manuscript + figures |
| `checkpoints/` | Trained PRM weights (gitignored; released via HF Hub) |

## Quickstart (Phase R1 kickoff)

```bash
# 1. Virtualenv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Sister infrastructure — the vLLM inference backend
#    Reuses ~/Desktop/mlops-azure-demo/. Run once per session:
~/Desktop/mlops-azure-demo/infra/warm.sh

# 3. (Coming) generate trajectories
# python -m scripts.generate_trajectories --dataset gsm8k --n 10
```

## License

MIT (planned at release; currently unreleased).
