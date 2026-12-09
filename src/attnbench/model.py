"""From-scratch decoder-only transformer with swappable attention.

Attention variants (``variant``):
  * ``mha``  - standard multi-head attention (n_kv_head == n_head)
  * ``gqa``  - grouped-query attention (n_kv_head < n_head, K/V heads shared by groups of query heads)
  * ``swa``  - sliding-window attention (each token attends to the last ``window`` tokens, itself included)

Kernel paths (``impl``):
  * ``naive``   - explicit QK^T, mask, softmax, @V (materialises the T x T matrix; can return weights)
  * ``sdpa``    - torch.nn.functional.scaled_dot_product_attention (fused where the backend supports it)
  * ``chunked`` - sliding-window only: queries are processed in blocks of ``window`` and each block only
                  sees the previous + current key block, so cost is O(T * 2w) instead of O(T^2)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("mha", "gqa", "swa")
IMPLS = ("naive", "sdpa", "chunked")


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    ctx: int = 256
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 8
    n_kv_head: int = 8
    window: int | None = None  # sliding window size (tokens), None = full causal
    impl: str = "sdpa"
    mlp_mult: int = 4
    dropout: float = 0.0
    variant: str = field(default="mha")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)


def make_config(variant: str, *, vocab_size: int = 8192, ctx: int = 256, d_model: int = 256,
                n_layer: int = 4, n_head: int = 8, kv_heads: int = 2, window: int = 64,
                impl: str = "sdpa") -> ModelConfig:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    n_kv = n_head if variant in ("mha", "swa") else kv_heads
    win = window if variant == "swa" else None
    if impl == "chunked" and variant != "swa":
        impl = "sdpa"  # chunked path only exists for sliding windows
    return ModelConfig(vocab_size=vocab_size, ctx=ctx, d_model=d_model, n_layer=n_layer, n_head=n_head,
                       n_kv_head=n_kv, window=win, impl=impl, variant=variant)


# ----------------------------------------------------------------------------- masks / rope

def causal_window_mask(T: int, window: int | None, device=None) -> torch.Tensor:
    """Boolean mask [T, T], True = may attend. Query i sees keys j with 0 <= i - j < window."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    m = j <= i
    if window is not None:
        m = m & (i - j < window)
    return m


def rope_cache(T: int, hd: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    t = torch.arange(T, device=device, dtype=torch.float32)
    f = torch.outer(t, inv)  # [T, hd/2]
    return f.cos(), f.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, hd]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2).type_as(x)


# ----------------------------------------------------------------------------- attention kernels

def attn_naive(q, k, v, window: int | None, return_weights: bool = False):
    """q: [B,H,T,hd]; k,v: [B,Hkv,T,hd]."""
    H, Hkv = q.shape[1], k.shape[1]
    if Hkv != H:
        k = k.repeat_interleave(H // Hkv, dim=1)
        v = v.repeat_interleave(H // Hkv, dim=1)
    T = q.shape[2]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    mask = causal_window_mask(T, window, q.device)
    scores = scores.masked_fill(~mask, float("-inf"))
    w = scores.softmax(dim=-1)
    out = w @ v
    return (out, w) if return_weights else (out, None)


def attn_sdpa(q, k, v, window: int | None):
    H, Hkv = q.shape[1], k.shape[1]
    if Hkv != H:
        k = k.repeat_interleave(H // Hkv, dim=1)
        v = v.repeat_interleave(H // Hkv, dim=1)
    if window is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    mask = causal_window_mask(q.shape[2], window, q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _chunk_mask(nb: int, w: int, device) -> torch.Tensor:
    """[nb, w, 2w] mask for block-local sliding window. Key slot k of block b is absolute (b-1)*w + k."""
    a = torch.arange(w, device=device)[:, None]
    kk = torch.arange(2 * w, device=device)[None, :]
    m = (kk >= a + 1) & (kk <= a + w)  # 0 <= q - k_abs <= w-1
    m = m[None].expand(nb, w, 2 * w).clone()
    m[0, :, :w] = False  # block 0 has no previous block (those slots are padding)
    return m


def attn_chunked(q, k, v, window: int):
    """Sliding-window attention computed block-wise: O(T * 2w) scores instead of O(T^2)."""
    B, H, T, hd = q.shape
    Hkv = k.shape[1]
    if Hkv != H:
        k = k.repeat_interleave(H // Hkv, dim=1)
        v = v.repeat_interleave(H // Hkv, dim=1)
    w = window
    pad = (-T) % w
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    Tp = T + pad
    nb = Tp // w
    qb = q.view(B, H, nb, w, hd)
    kp = F.pad(k, (0, 0, w, 0)).view(B, H, nb + 1, w, hd)
    vp = F.pad(v, (0, 0, w, 0)).view(B, H, nb + 1, w, hd)
    kb = torch.cat([kp[:, :, :-1], kp[:, :, 1:]], dim=3)  # [B,H,nb,2w,hd]
    vb = torch.cat([vp[:, :, :-1], vp[:, :, 1:]], dim=3)
    mask = _chunk_mask(nb, w, q.device)
    out = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask)  # [B,H,nb,w,hd]
    out = out.reshape(B, H, Tp, hd)
    return out[:, :, :T]


# ----------------------------------------------------------------------------- modules

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0 and cfg.n_head % cfg.n_kv_head == 0
        self.cfg = cfg
        hd = cfg.head_dim
        self.q = nn.Linear(cfg.d_model, cfg.n_head * hd, bias=False)
        self.kv = nn.Linear(cfg.d_model, 2 * cfg.n_kv_head * hd, bias=False)
        self.o = nn.Linear(cfg.n_head * hd, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, return_weights: bool = False):
        cfg = self.cfg
        B, T, _ = x.shape
        hd = cfg.head_dim
        q = self.q(x).view(B, T, cfg.n_head, hd).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, cfg.n_kv_head, hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        weights = None
        if return_weights or cfg.impl == "naive":
            y, weights = attn_naive(q, k, v, cfg.window, return_weights)
        elif cfg.impl == "chunked" and cfg.window is not None:
            y = attn_chunked(q, k, v, cfg.window)
        else:
            y = attn_sdpa(q, k, v, cfg.window)
        y = y.transpose(1, 2).reshape(B, T, cfg.n_head * hd)
        return self.o(y), weights


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = nn.RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.mlp_mult * cfg.d_model, bias=False), nn.GELU(),
                                 nn.Linear(cfg.mlp_mult * cfg.d_model, cfg.d_model, bias=False))

    def forward(self, x, cos, sin, return_weights=False):
        a, w = self.attn(self.n1(x), cos, sin, return_weights)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x, w


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # tied
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def set_impl(self, impl: str):
        if impl == "chunked" and self.cfg.window is None:
            impl = "sdpa"
        self.cfg.impl = impl
        for b in self.blocks:
            b.attn.cfg.impl = impl

    def forward(self, idx, targets=None, return_weights: bool = False):
        B, T = idx.shape
        cos, sin = rope_cache(T, self.cfg.head_dim, idx.device)
        x = self.tok(idx)
        all_w = []
        for b in self.blocks:
            x, w = b(x, cos, sin, return_weights)
            if return_weights:
                all_w.append(w)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        if return_weights:
            return logits, loss, torch.stack(all_w, dim=1)  # [B, L, H, T, T]
        return logits, loss


# ----------------------------------------------------------------------------- accounting

def count_params(model: nn.Module, non_embedding: bool = True) -> int:
    n = sum(p.numel() for p in model.parameters())
    if non_embedding:
        n -= model.tok.weight.numel()
    return n


def mean_attended(T: int, window: int | None) -> float:
    """Mean number of keys a query attends to under a causal (+window) mask."""
    w = T if window is None else min(window, T)
    # positions 0..T-1 attend to min(i+1, w) keys
    full = sum(min(i + 1, w) for i in range(T))
    return full / T


def train_flops_per_token(cfg: ModelConfig, n_params_nonemb: int) -> float:
    """6N for the dense matmuls (fwd+bwd) + 6 * L * 2 * d_attn * mean_attended for QK^T and AV,
    + 6 * d * V for the (tied) output head. Mask-skipped work is NOT counted (idealised kernel)."""
    d_attn = cfg.n_head * cfg.head_dim
    attn = 6 * cfg.n_layer * 2 * d_attn * mean_attended(cfg.ctx, cfg.window)
    head = 6 * cfg.d_model * cfg.vocab_size
    return 6 * n_params_nonemb + attn + head


def kv_cache_bytes(cfg: ModelConfig, seq_len: int, bytes_per: int = 2) -> int:
    """KV-cache size for one sequence at inference (fp16 by default); windows cap the cache."""
    kept = seq_len if cfg.window is None else min(seq_len, cfg.window)
    return 2 * cfg.n_layer * cfg.n_kv_head * cfg.head_dim * kept * bytes_per
