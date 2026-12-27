"""A from-scratch Qwen2 / Llama-style transformer in MLX.

The model never owns KV memory. Attention calls `cache.update_and_fetch(layer, k, v)`
and gets back the full K/V history to attend over. That one seam is what lets us swap a
simple contiguous cache for a paged one without touching the model.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@dataclass
class Config:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    inter: int
    vocab: int
    rope_theta: float
    eps: float
    tie: bool

    @property
    def head_dim(self):
        return self.hidden // self.heads

    @classmethod
    def load(cls, path):
        c = json.loads((Path(path) / "config.json").read_text())
        return cls(c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
                   c["num_key_value_heads"], c["intermediate_size"], c["vocab_size"],
                   c["rope_theta"], c["rms_norm_eps"], c.get("tie_word_embeddings", False))


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.cfg, self.layer = cfg, layer
        d = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden, cfg.heads * d, bias=True)   # Qwen2 has qkv bias
        self.k_proj = nn.Linear(cfg.hidden, cfg.kv_heads * d, bias=True)
        self.v_proj = nn.Linear(cfg.hidden, cfg.kv_heads * d, bias=True)
        self.o_proj = nn.Linear(cfg.heads * d, cfg.hidden, bias=False)
        self.rope = nn.RoPE(d, traditional=False, base=cfg.rope_theta)

    def __call__(self, x, offsets, cache, mask):
        # x: [B,T,H]; offsets: [B] absolute position of x[:,0] for each row (for RoPE)
        B, T, _ = x.shape
        c = self.cfg
        q = self.q_proj(x).reshape(B, T, c.heads, c.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, c.kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, c.kv_heads, c.head_dim).transpose(0, 2, 1, 3)
        q, k = self.rope(q, offset=offsets), self.rope(k, offset=offsets)
        K, V = cache.update_and_fetch(self.layer, k, v)          # [B,Hkv,S,D]
        out = mx.fast.scaled_dot_product_attention(q, K, V, scale=c.head_dim ** -0.5, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.up_proj = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.down_proj = nn.Linear(cfg.inter, cfg.hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer)
        self.mlp = MLP(cfg)
        self.input_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)

    def __call__(self, x, offsets, cache, mask):
        x = x + self.self_attn(self.input_layernorm(x), offsets, cache, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab, cfg.hidden)
        self.layers = [Block(cfg, i) for i in range(cfg.layers)]
        self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)


class LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.model = Transformer(cfg)
        if not cfg.tie:
            self.lm_head = nn.Linear(cfg.hidden, cfg.vocab, bias=False)

    def __call__(self, tokens, offsets, cache, mask=None):
        """tokens [B,T] int, offsets [B] int -> logits [B,T,V]."""
        x = self.model.embed_tokens(tokens)
        for blk in self.model.layers:
            x = blk(x, offsets, cache, mask)
        x = self.model.norm(x)
        if self.cfg.tie:
            return self.model.embed_tokens.as_linear(x)
        return self.lm_head(x)


def load_model(path, dtype=mx.bfloat16):
    path = Path(path)
    cfg = Config.load(path)
    model = LM(cfg)
    weights = {}
    for f in path.glob("*.safetensors"):
        weights.update(mx.load(str(f)))
    weights = {k: v.astype(dtype) for k, v in weights.items() if "rotary_emb" not in k}
    if cfg.tie:
        weights.pop("lm_head.weight", None)
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model
