"""Video encoder: low-res frames (224x224) -> per-frame tokens, temporal pooling."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class VideoConfig:
    frame_size: int = 224
    fps: float = 12.0
    patch_size: int = 16
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    temporal_pool: int = 2  # pool every N frames to match audio cadence


class PatchEmbed(nn.Module):
    """Split frame into patches and project to d_model."""

    def __init__(self, cfg: VideoConfig):
        super().__init__()
        self.cfg = cfg
        n_patches = (cfg.frame_size // cfg.patch_size) ** 2
        self.proj = nn.Conv2d(3, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, cfg.d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 3, H, W) -> (B, T, n_patches+1, d_model)
        B, T, C, H, W = frames.shape
        frames = frames.view(B * T, C, H, W)
        x = self.proj(frames)  # (B*T, d_model, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B*T, n_patches, d_model)
        cls = self.cls_token.expand(B * T, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B*T, n_patches+1, d_model)
        x = x + self.pos_embed
        x = x.view(B, T, -1, self.cfg.d_model)  # (B, T, n_patches+1, d_model)
        return x


class VideoEncoder(nn.Module):
    """Frame sequence -> temporally pooled token sequence."""

    def __init__(self, cfg: VideoConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=cfg.d_model, nhead=cfg.n_heads,
                                     dim_feedforward=cfg.d_model * 4, batch_first=True)
            for _ in range(cfg.n_layers)
        ])
        self.temporal_pool = nn.AvgPool1d(cfg.temporal_pool, stride=cfg.temporal_pool)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 3, H, W) -> (B, T//temporal_pool, d_model)
        B, T, C, H, W = frames.shape
        x = self.patch_embed(frames)  # (B, T, n_patches+1, d_model)
        # Use CLS token per frame
        x = x[:, :, 0, :]  # (B, T, d_model)
        for layer in self.layers:
            x = layer(x)
        # Temporal pool to match audio cadence
        x = x.transpose(1, 2)  # (B, d_model, T)
        x = self.temporal_pool(x)  # (B, d_model, T//pool)
        x = x.transpose(1, 2)  # (B, T//pool, d_model)
        return x
