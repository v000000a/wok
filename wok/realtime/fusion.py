"""Cross-modal fusion: align audio + video tokens to backbone (wok) space."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class FusionConfig:
    audio_dim: int = 256
    video_dim: int = 256
    backbone_dim: int = 768  # wok's dim
    n_heads: int = 8
    n_layers: int = 2


class CrossModalFusion(nn.Module):
    """Fuse audio and video token streams into backbone (wok) embedding space."""

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.cfg = cfg
        # Project each modality to backbone dim
        self.audio_proj = nn.Linear(cfg.audio_dim, cfg.backbone_dim)
        self.video_proj = nn.Linear(cfg.video_dim, cfg.backbone_dim)
        # Cross-attention layers (audio attends to video and vice versa)
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(cfg.backbone_dim, cfg.n_heads, batch_first=True)
            for _ in range(cfg.n_layers)
        ])
        self.norm = nn.LayerNorm(cfg.backbone_dim)

    def forward(self, audio_tokens: torch.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        # audio_tokens: (B, Ta, audio_dim)
        # video_tokens: (B, Tv, video_dim)
        # Returns: (B, Ta+Tv, backbone_dim) fused tokens for the backbone
        a = self.audio_proj(audio_tokens)  # (B, Ta, backbone_dim)
        v = self.video_proj(video_tokens)  # (B, Tv, backbone_dim)
        # Cross-attention: audio attends to video
        for layer in self.layers:
            a_cross, _ = layer(a, v, v)
            a = a + a_cross
            v_cross, _ = layer(v, a, a)
            v = v_cross + v
        # Concatenate for backbone
        fused = torch.cat([a, v], dim=1)  # (B, Ta+Tv, backbone_dim)
        return self.norm(fused)
