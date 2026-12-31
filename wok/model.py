"""Decoder-only transformer from scratch: RMSNorm, RoPE, SwiGLU, GQA, tied embeddings."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(dtype)


def _rope_tables(head_dim: int, max_len: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int) -> torch.Tensor:
    """x: [B, H, T, D]; interleaved-pair rotary embedding."""
    t = x.shape[2]
    c = cos[start_pos : start_pos + t].to(x.dtype)[None, None, :, :]
    s = sin[start_pos : start_pos + t].to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout

        self.n1 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.qkv = nn.Linear(cfg.dim, (cfg.n_heads + 2 * cfg.n_kv_heads) * self.head_dim, bias=False)
        self.o = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.n2 = RMSNorm(cfg.dim, cfg.norm_eps)
        self.w1 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.hidden_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        kv_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n1(x)
        qkv = self.qkv(h)
        qd = self.n_heads * self.head_dim
        kd = self.n_kv_heads * self.head_dim
        q = qkv[..., :qd].view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = qkv[..., qd : qd + kd].view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = qkv[..., qd + kd :].view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, rope_cos, rope_sin, start_pos)
        k = apply_rope(k, rope_cos, rope_sin, start_pos)

        if kv_pair is None:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            attn = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            kc, vc = kv_pair
            kc[:, :, start_pos : start_pos + t, :] = k
            vc[:, :, start_pos : start_pos + t, :] = v
            kt = repeat_kv(kc[:, :, : start_pos + t, :], self.n_rep)
            vt = repeat_kv(vc[:, :, : start_pos + t, :], self.n_rep)
            if t > 1:
                q_pos = torch.arange(start_pos, start_pos + t, device=x.device)
                k_pos = torch.arange(start_pos + t, device=x.device)
                mask = k_pos[None, :] > q_pos[:, None]
                attn = F.scaled_dot_product_attention(q, kt, vt, attn_mask=mask)
            else:
                attn = F.scaled_dot_product_attention(q, kt, vt)

        x = x + self.o(attn.transpose(1, 2).reshape(b, t, d))
        h2 = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class WokModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.emb.weight

        cos, sin = _rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=True)
        self.register_buffer("rope_sin", sin, persistent=True)

        self.apply(self._init_weights)
        # Scale residual projections for stable deep from-scratch training.
        scale = 1.0 / math.sqrt(2 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.o.weight, std=0.02 * scale)
            nn.init.normal_(blk.w2.weight, std=0.02 * scale)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def new_kv_cache(self, batch: int, device: torch.device, dtype: torch.dtype):
        c = self.cfg
        shape = (batch, c.n_kv_heads, c.max_seq_len, c.head_dim)
        return [
            (torch.empty(shape, device=device, dtype=dtype),
             torch.empty(shape, device=device, dtype=dtype))
            for _ in range(c.n_layers)
        ]

    def forward(
        self,
        idx: torch.Tensor,
        start_pos: int = 0,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        x = self.emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, start_pos, self.rope_cos, self.rope_sin,
                    None if kv_cache is None else kv_cache[i])
        return self.lm_head(self.norm(x))

    def forward_loss(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Chunked CE over the vocabulary to keep peak VRAM low."""
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, 0, self.rope_cos, self.rope_sin, None)
        x = self.norm(x).reshape(-1, self.cfg.dim)
        t = targets.reshape(-1)
        valid = int((t != ignore_index).sum().item())
        if valid == 0:
            return x.sum() * 0.0
        loss_sum = 0.0
        for i in range(0, x.shape[0], chunk_size):
            logits = self.lm_head(x[i : i + chunk_size]).float()
            loss_sum = loss_sum + F.cross_entropy(
                logits, t[i : i + chunk_size], ignore_index=ignore_index, reduction="sum"
            )
        return loss_sum / valid
