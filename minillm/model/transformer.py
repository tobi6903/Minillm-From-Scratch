"""Decoder-only transformer. Every design choice is a config switch for ablation."""

import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 8
    max_len: int = 512
    dropout: float = 0.0
    norm: str = "rms"  # rms | layer
    ffn: str = "swiglu"  # swiglu | gelu
    pos: str = "rope"  # rope | learned | none
    prenorm: bool = True
    tie_weights: bool = True
    rope_theta: float = 10000.0

    def __post_init__(self):
        for name, allowed in (("norm", {"rms", "layer"}), ("ffn", {"swiglu", "gelu"}),
                              ("pos", {"rope", "learned", "none"})):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown model settings: {sorted(unknown)}")
        return cls(**d)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return h.type_as(x) * self.weight


def make_norm(cfg):
    return RMSNorm(cfg.d_model) if cfg.norm == "rms" else nn.LayerNorm(cfg.d_model)


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [B, 1, T, D/2]."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, rope, mask, cache):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin).type_as(v), apply_rope(k, cos, sin).type_as(v)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=mask is None and cache is None and T > 1,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    """SwiGLU uses 8/3*d hidden units so it has the same size as GELU with 4*d."""

    def __init__(self, cfg):
        super().__init__()
        self.gated = cfg.ffn == "swiglu"
        hidden = 4 * cfg.d_model
        if self.gated:
            hidden = 64 * math.ceil(8 * cfg.d_model / 3 / 64)
            self.gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        h = F.silu(self.gate(x)) * self.up(x) if self.gated else F.gelu(self.up(x))
        return self.drop(self.down(h))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.prenorm = cfg.prenorm
        self.norm1, self.norm2 = make_norm(cfg), make_norm(cfg)
        self.attn, self.ffn = Attention(cfg), FeedForward(cfg)

    def forward(self, x, rope, mask, cache):
        if self.prenorm:
            x = x + self.attn(self.norm1(x), rope, mask, cache)
            return x + self.ffn(self.norm2(x))
        x = self.norm1(x + self.attn(x, rope, mask, cache))
        return self.norm2(x + self.ffn(x))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = make_norm(cfg) if cfg.prenorm else nn.Identity()
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.pos == "rope":
            d_head = cfg.d_model // cfg.n_heads
            inv = 1.0 / cfg.rope_theta ** (torch.arange(0, d_head, 2).float() / d_head)
            angles = torch.outer(torch.arange(cfg.max_len).float(), inv)
            self.register_buffer("cos", angles.cos(), persistent=False)
            self.register_buffer("sin", angles.sin(), persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # shrink residual-path projections
            if name.endswith(("attn.out.weight", "ffn.down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, positions=None, key_valid=None, caches=None):
        """idx: [B, T] -> logits [B, T, vocab].

        positions / key_valid are only needed for left-padded generation.
        """
        B, T = idx.shape
        past = caches[0]["k"].shape[2] if caches and "k" in caches[0] else 0
        if positions is None:
            positions = torch.arange(past, past + T, device=idx.device).expand(B, T)
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(positions)
        rope = None
        if self.cfg.pos == "rope":
            rope = (self.cos[positions][:, None], self.sin[positions][:, None])

        mask = None
        if key_valid is not None or (past and T > 1):
            total = past + T
            i = torch.arange(past, total, device=idx.device)[:, None]
            j = torch.arange(total, device=idx.device)[None, :]
            mask = (j <= i)[None, None].expand(B, 1, T, total)
            if key_valid is not None:
                # padding rows may only attend to themselves, which avoids NaNs
                mask = (mask & key_valid[:, None, None, :]) | (j == i)[None, None]

        for n, block in enumerate(self.blocks):
            x = block(x, rope, mask, caches[n] if caches is not None else None)
        return self.head(self.final_norm(x))
