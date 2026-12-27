"""Layer 1: the baseline. One request at a time, plain contiguous KV cache."""
import mlx.core as mx
from tokenizers import Tokenizer


class ContiguousCache:
    """One growing buffer per layer. Simple, and the number every later layer must beat."""

    def __init__(self, layers):
        self.k = [None] * layers
        self.v = [None] * layers

    def update_and_fetch(self, layer, k, v):
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = mx.concatenate([self.k[layer], k], axis=2)
            self.v[layer] = mx.concatenate([self.v[layer], v], axis=2)
        return self.k[layer], self.v[layer]


def causal_mask(T, S, dtype=mx.bfloat16):
    """[T,S] additive mask: query i (absolute pos S-T+i) may see keys 0..S-T+i."""
    q = mx.arange(S - T, S)[:, None]
    k = mx.arange(S)[None, :]
    return mx.where(k <= q, 0.0, -mx.inf).astype(dtype)


def greedy_generate(model, prompt_ids, max_new, eos=None):
    cache = ContiguousCache(model.cfg.layers)
    toks = mx.array([prompt_ids])
    T = toks.shape[1]
    logits = model(toks, mx.array([0]), cache, mask=causal_mask(T, T))
    out, pos = [], T
    for _ in range(max_new):
        nxt = int(mx.argmax(logits[0, -1]).item())
        if nxt == eos:
            break
        out.append(nxt)
        logits = model(mx.array([[nxt]]), mx.array([pos]), cache, mask=None)
        pos += 1
    return out
