# microvllm

A from-scratch LLM inference engine on Apple Silicon (MLX). The transformer forward pass, paged KV cache,
continuous-batching scheduler and speculative decoder are all written here; only tensor ops come from MLX.
Model: Qwen2.5-0.5B-Instruct (draft/serving), Qwen2.5-1.5B-Instruct (speculative target). Measured on an M1 / 16 GB.

| Layer | File | What it does |
|---|---|---|
| 1 Baseline | `model.py`, `baseline.py` | Hand-written Qwen2 forward pass + contiguous KV cache. Logits are bit-identical to `mlx_lm` in bf16. |
| 2 Paged KV | `paged.py` | Block pool + per-sequence block tables. Blocks allocated on demand, freed on finish. |
| 3 Continuous batching | `engine.py` | Admit / decode / retire every token step. Recompute-style preemption when memory runs out. |
| 4 Speculative decoding | `speculative.py` | 0.5B drafts k tokens, 1.5B verifies in one pass, KV rollback on rejection. |
| Serving | `server.py` | Streaming SSE endpoint, one engine thread. |

## Results (bf16, 64 new tokens/request, `python bench.py`)
| concurrent | sequential tok/s | continuous tok/s | speedup | TTFT p50 (seq -> cont) |
|---|---|---|---|---|
| 1  | 46.9 | 43.3  | 0.92x | 1365 -> 42 ms |
| 4  | 46.5 | 129.4 | 2.79x | 3454 -> 77 ms |
| 16 | 44.6 | 387.5 | 8.68x | 12098 -> 284 ms |

Speculative decoding, 1.5B target + 0.5B draft (`python bench_spec.py`): code 1.68x (k=6, 86% accepted),
facts 1.26x (k=4), prose 0.98x (k=4) and 0.75x (k=6). Gains depend on how predictable the text is.

## Honest notes
- **Batch non-invariance:** in bf16, a different batch shape rounds differently and can flip a near-tie argmax, so batched/speculative
  output can differ from solo output after a few dozen tokens. In fp32 outputs are *exactly* equal; the tests assert that.
- **Paged attention is gather-based:** MLX has no paged-attention kernel, so each step copies blocks into a padded tensor.
  That is why concurrency=1 is 8% slower than the baseline. A custom Metal kernel is the obvious next step.
- **Memory win not yet measured fairly:** the benchmark gives the baseline exact lengths; real servers reserve max length.

## Run
    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx numpy safetensors huggingface_hub tokenizers fastapi uvicorn pytest mlx-lm
    .venv/bin/python -m pytest tests            # fp32 exactness tests (speculative ones take ~10 min)
    .venv/bin/python bench.py ; .venv/bin/python bench_spec.py
    .venv/bin/python -m uvicorn microvllm.server:app --port 8765
