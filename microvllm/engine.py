"""Layer 3: continuous batching scheduler on top of the paged cache.

Every engine.step():
  1. ADMIT   waiting requests while a batch slot and enough free blocks exist (prefill each).
  2. DECODE  one token for *all* running requests in a single batched forward pass.
  3. RETIRE  finished requests immediately, freeing their blocks for the next step.
If memory runs out mid-decode, the newest request is PREEMPTED: its blocks are freed and it
goes back to the queue to be re-prefilled later (recompute-style preemption, as in vLLM).
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field

import mlx.core as mx

from .paged import PagedCache


@dataclass
class Request:
    rid: int
    prompt: list
    max_new: int
    temperature: float = 0.0
    eos: int | None = None
    generated: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    n_cached: int = 0          # tokens whose K/V are in the cache
    t_arrive: float = 0.0
    t_first: float | None = None
    t_done: float | None = None
    preemptions: int = 0
    done: bool = False

    @property
    def tokens(self):
        return self.prompt + self.generated


def sample(logits, temps):
    """logits [B,V], temps list[B]. Greedy where temp==0."""
    greedy = mx.argmax(logits, axis=-1)
    if not any(t > 0 for t in temps):
        return greedy.tolist()
    t = mx.array([max(x, 1e-6) for x in temps])[:, None]
    sampled = mx.random.categorical(logits / t)
    pick = mx.array([x > 0 for x in temps])
    return mx.where(pick, sampled, greedy).tolist()


class Engine:
    def __init__(self, model, num_blocks=512, block_size=16, max_batch=16):
        self.model, self.cfg = model, model.cfg
        self.dtype = model.model.embed_tokens.weight.dtype
        self.cache = PagedCache(self.cfg, num_blocks, block_size, self.dtype)
        self.bs, self.max_batch = block_size, max_batch
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self._rid = 0
        self.stats = {"steps": 0, "decode_tokens": 0, "preemptions": 0, "peak_blocks": 0}

    # ---- public API ------------------------------------------------------------------
    def add_request(self, prompt, max_new=64, temperature=0.0, eos=None):
        self._rid += 1
        r = Request(self._rid, list(prompt), max_new, temperature, eos, t_arrive=time.perf_counter())
        self.waiting.append(r)
        return r

    def has_work(self):
        return bool(self.waiting or self.running)

    def step(self):
        """Run one scheduler iteration. Returns list of (request, new_token)."""
        events = []
        self._admit(events)
        if self.running:
            self._decode(events)
        self.stats["steps"] += 1
        self.stats["peak_blocks"] = max(self.stats["peak_blocks"], self.cache.alloc.used)
        return events

    # ---- helpers ---------------------------------------------------------------------
    def _blocks_for(self, n_tokens):
        return math.ceil(n_tokens / self.bs)

    def _build_plan(self, reqs, T, starts):
        """Plan K/V writes for T new tokens per request starting at absolute pos starts[i]."""
        wb, ws = [], []
        for r, s in zip(reqs, starts):
            pos = range(s, s + T)
            wb.append([r.blocks[p // self.bs] for p in pos])
            ws.append([p % self.bs for p in pos])
        nb = max(len(r.blocks) for r in reqs)
        tables = [r.blocks + [0] * (nb - len(r.blocks)) for r in reqs]
        self.cache.set_plan(mx.array(wb), mx.array(ws), mx.array(tables))
        S = nb * self.bs
        offs = mx.array(starts)
        # key j visible to query t of row b iff j <= start_b + t (also hides null/padded blocks)
        q = offs[:, None] + mx.arange(T)[None, :]                      # [B,T]
        mask = mx.where(mx.arange(S)[None, None, :] <= q[:, :, None], 0.0, -mx.inf)
        return offs, mask[:, None].astype(self.dtype)                 # [B,1,T,S]

    def _admit(self, events):
        while self.waiting and len(self.running) < self.max_batch:
            r = self.waiting[0]
            toks = r.tokens
            need = self._blocks_for(len(toks) + 1)
            if not self.cache.alloc.can_alloc(need):
                break
            self.waiting.popleft()
            r.blocks = [self.cache.alloc.alloc() for _ in range(self._blocks_for(len(toks)))]
            offs, mask = self._build_plan([r], len(toks), [0])
            logits = self.model(mx.array([toks]), offs, self.cache, mask)
            r.n_cached = len(toks)
            tok = sample(logits[:, -1], [r.temperature])[0]
            self.running.append(r)
            self._emit(r, tok, events)

    def _decode(self, events):
        # make sure every running request has a block for the token it is about to write
        for r in list(self.running):
            if r.done or r not in self.running:   # retired, or preempted earlier in this loop
                continue
            if r.n_cached // self.bs >= len(r.blocks):
                while not self.cache.alloc.can_alloc(1):
                    if not self._preempt(exclude=r):
                        break
                if self.cache.alloc.can_alloc(1):
                    r.blocks.append(self.cache.alloc.alloc())
                else:
                    self._preempt_self(r)
        reqs = [r for r in self.running if not r.done]
        if not reqs:
            return
        toks = mx.array([[r.tokens[-1]] for r in reqs])
        offs, mask = self._build_plan(reqs, 1, [r.n_cached for r in reqs])
        logits = self.model(toks, offs, self.cache, mask)
        for r in reqs:
            r.n_cached += 1
        new = sample(logits[:, -1], [r.temperature for r in reqs])
        self.stats["decode_tokens"] += len(reqs)
        for r, t in zip(reqs, new):
            self._emit(r, t, events)

    def _emit(self, r, tok, events):
        if r.t_first is None:
            r.t_first = time.perf_counter()
        stop = tok == r.eos
        if not stop:
            r.generated.append(tok)
            events.append((r, tok))
        if stop or len(r.generated) >= r.max_new:
            self._retire(r)

    def _retire(self, r):
        r.done, r.t_done = True, time.perf_counter()
        self.cache.alloc.release(r.blocks)
        r.blocks = []
        self.running.remove(r)
        self.finished.append(r)

    def _preempt(self, exclude):
        victims = [x for x in self.running if x is not exclude and not x.done]
        if not victims:
            return False
        self._preempt_self(victims[-1])
        return True

    def _preempt_self(self, r):
        self.cache.alloc.release(r.blocks)
        r.blocks, r.n_cached = [], 0
        r.preemptions += 1
        self.stats["preemptions"] += 1
        self.running.remove(r)
        self.waiting.appendleft(r)   # re-prefilled from prompt+generated when memory frees up
