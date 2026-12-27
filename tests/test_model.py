import mlx.core as mx
from mlx_lm import load
from conftest import MODEL
from microvllm.baseline import ContiguousCache, causal_mask, greedy_generate


def test_logits_match_mlx_lm_exactly(model, tok):
    ids = tok.encode("The capital of France is Paris. It is the largest city in Europe and the").ids
    x, T = mx.array([ids]), len(ids)
    ref, _ = load(MODEL)
    out = model(x, mx.array([0]), ContiguousCache(model.cfg.layers), mask=causal_mask(T, T))
    assert mx.abs(out.astype(mx.float32) - ref(x).astype(mx.float32)).max().item() == 0.0


def test_cached_decode_equals_full_recompute(model, tok):
    ids = tok.encode("Once upon a time").ids
    gen = greedy_generate(model, ids, 12)
    full = ids + gen
    x, T = mx.array([full]), len(full)
    logits = model(x, mx.array([0]), ContiguousCache(model.cfg.layers), mask=causal_mask(T, T))
    assert logits[0, len(ids) - 1:-1].argmax(-1).tolist() == gen
