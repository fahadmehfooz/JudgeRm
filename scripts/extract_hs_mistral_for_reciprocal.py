"""F1 step 1: Extract R1-Distill-Qwen-1.5B hidden states on the
500 Mistral-7B trajectories for the reciprocal Math-Shepherd evaluation.

Outputs:
    data/raw/hidden_states_mistral_via_r1_1.5b.npy
    data/raw/hidden_states_mistral_via_r1_1.5b_index.parquet
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
TRAJ = ROOT / "data/raw/d4k_mistral_reasoning.parquet"
OUT_NPY = ROOT / "data/raw/hidden_states_mistral_via_r1_1.5b.npy"
OUT_IDX = ROOT / "data/raw/hidden_states_mistral_via_r1_1.5b_index.parquet"


def main() -> int:
    print("[startup] loading torch / transformers...", flush=True)
    import torch
    from transformers import AutoModel, AutoTokenizer
    from judgerm.hidden_state_prm import _build_full_text, _token_indices_for_steps

    DEVICE = "mps"
    DTYPE = torch.float16
    MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    print(f"[startup] loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    model.eval()
    hidden_dim = model.config.hidden_size
    print(f"  hidden_dim={hidden_dim}", flush=True)

    print(f"\nLoading {TRAJ.name}...", flush=True)
    traj = pd.read_parquet(TRAJ)
    print(f"  {len(traj)} trajectories", flush=True)

    buf = []
    idx_rows = []
    t0 = time.time()
    for ti, t in traj.iterrows():
        steps = list(t["steps"])
        if not steps: continue
        problem = str(t["problem_text"])
        full_text, step_ends = _build_full_text(problem, steps)
        enc = tok(full_text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=4096)
        offsets = enc["offset_mapping"][0].tolist()
        step_idx_tokens = _token_indices_for_steps(offsets, step_ends)
        keep = [(i, ti2) for i, ti2 in enumerate(step_idx_tokens)
                if ti2 < len(offsets) and offsets[ti2][1] >= step_ends[i] - 5]
        if not keep: continue
        input_ids = enc["input_ids"].to(DEVICE)
        with torch.no_grad():
            out = model(input_ids, output_hidden_states=True, use_cache=False)
        last = out.hidden_states[-1][0]
        for sid, ti_tok in keep:
            vec = last[ti_tok].detach().to("cpu").float().numpy().astype(np.float16)
            buf.append(vec)
            idx_rows.append({
                "problem_id": str(t["problem_id"]),
                "trajectory_id": int(t["trajectory_id"]),
                "step_id": int(sid),
                "row_idx": len(idx_rows),
                "n_steps": len(steps),
                "chars_to_step_end": int(step_ends[sid]),
            })
        if (ti + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (ti + 1) / elapsed * 60
            eta = (len(traj) - ti - 1) / max(rate / 60, 1e-6)
            print(f"  {ti+1}/{len(traj)} done ({rate:.1f}/min, eta {eta/60:.0f}m)",
                  flush=True)

    arr = np.stack(buf)
    np.save(OUT_NPY, arr)
    pd.DataFrame(idx_rows).to_parquet(OUT_IDX, index=False)
    print(f"\n✅ wrote {OUT_NPY.name} shape={arr.shape}", flush=True)
    print(f"✅ wrote {OUT_IDX.name} rows={len(idx_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
