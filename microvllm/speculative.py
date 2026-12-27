"""Layer 4 (experimental): speculative decoding with a small draft model + big target model.

Greedy variant: output is *identical* to running the target alone, just with fewer target passes.

Round:
  1. DRAFT   small model proposes k tokens autoregressively (cheap).
  2. VERIFY  target scores [last, d1..dk] in ONE forward pass -> its own greedy pick g_0..g_k.
  3. ACCEPT  longest m with d_j == g_{j-1}; emit d_1..d_m plus g_m (correction or bonus token).
  4. ROLLBACK both caches to the accepted length. Rejected tokens already wrote K/V; we just
     shrink the sequence length and later writes overwrite the stale slots.
"""
import math
import time

import mlx.core as mx

from .paged import PagedCache


class _Side:
    """One model + its own paged cache + one sequence's block table."""

    def __init__(self, model, num_blocks, block_size):
        self.model, self.bs = model, block_size
        self.dtype = model.model.embed_tokens.weight.dtype
        self.cache = PagedCache(model.cfg, num_blocks, block_size, self.dtype)
        self.blocks, self.n = [], 0          # n = tokens whose K/V are valid

    def run(self, toks):
        """Feed `toks` at positions n..n+T-1; returns logits [T,V]. Advances n by T."""
        T, start = len(toks), self.n
        while len(self.blocks) * self.bs < start + T:
            self.blocks.append(self.cache.alloc.alloc())
        pos = range(start, start + T)
        wb = mx.array([[self.blocks[p // self.bs] for p in pos]])
        ws = mx.array([[p % self.bs for p in pos]])
        S = len(self.blocks) * self.bs
        self.cache.set_plan(wb, ws, mx.array([self.blocks]))
        q = mx.arange(start, start + T)[:, None]
        mask = mx.where(mx.arange(S)[None, :] <= q, 0.0, -mx.inf)[None, None].astype(self.dtype)
        logits = self.model(mx.array([toks]), mx.array([start]), self.cache, mask)
        self.n += T
        return logits[0]

    def rollback(self, n):
        self.n = n
        keep = math.ceil(n / self.bs)
        self.cache.alloc.release(self.blocks[keep:])
        self.blocks = self.blocks[:keep]


def speculative_generate(target, draft, prompt, max_new, k=4, eos=None, num_blocks=256, block_size=16):
    """Returns (tokens, stats)."""
    T, D = _Side(target, num_blocks, block_size), _Side(draft, num_blocks, block_size)
    toks = list(prompt)
    first = int(mx.argmax(T.run(toks)[-1]).item())
    D.run(toks)
    toks.append(first)
    out = [] if first == eos else [first]
    stats = {"target_passes": 1, "draft_passes": 1, "proposed": 0, "accepted": 0}
    t0 = time.perf_counter()
    while len(out) < max_new and first != eos:
        # 1. DRAFT: catch the draft cache up on tokens it hasn't seen, then roll k proposals
        props = []
        feed = toks[D.n:]
        for i in range(k):
            lg = D.run(feed)
            stats["draft_passes"] += 1
            d = int(mx.argmax(lg[-1]).item())
            props.append(d)
            feed = [d]
        # 2. VERIFY: one target pass over [last, d1..dk] (last = toks[-1], not yet in target cache)
        base = T.n
        g = mx.argmax(T.run([toks[-1]] + props), axis=-1).tolist()          # g[j] = target pick after j-th input
        stats["target_passes"] += 1
        # 3. ACCEPT
        m = 0
        while m < k and props[m] == g[m]:
            m += 1
        new = props[:m] + [g[m]]
        stats["proposed"] += k
        stats["accepted"] += m
        # 4. ROLLBACK: target keeps [last, d1..dm]; draft keeps whatever of those it has actually seen
        T.rollback(base + m + 1)
        D.rollback(min(D.n, base + m + 1))
        for t in new:
            toks.append(t)
            if t == eos:
                break
            out.append(t)
            if len(out) >= max_new:
                break
        first = new[-1] if eos in new else toks[-1]
        if eos in new:
            break
    stats["seconds"] = time.perf_counter() - t0
    return out[:max_new], stats
