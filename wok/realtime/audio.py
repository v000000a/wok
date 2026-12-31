"""Audio encoder: 16 kHz PCM -> mel-spectrogram -> token sequence (~50 Hz)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 400
    hop_length: int = 160  # 10 ms -> 100 Hz mel frames
    frame_stack: int = 2   # 2 x 10ms = 20ms -> 50 Hz token rate
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4


class MelSpectrogram(nn.Module):
    """Compute log-mel spectrogram from raw 16 kHz PCM."""

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.cfg = cfg
        self.mel_fb = nn.Parameter(torch.zeros(cfg.n_mels, cfg.n_fft // 2 + 1), requires_grad=False)
        # placeholder: real impl uses torchaudio or manual filterbank
        nn.init.xavier_uniform_(self.mel_fb)

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        # pcm: (B, T) float32 in [-1, 1], T samples at 16kHz
        # Returns (B, n_mels, n_frames) log-mel spectrogram
        # Placeholder: real impl would use STFT + mel filterbank
        B, T = pcm.shape
        n_frames = T // self.cfg.hop_length
        return torch.zeros(B, self.cfg.n_mels, n_frames, device=pcm.device)


class AudioEncoder(nn.Module):
    """Mel-spectrogram -> downsampled token sequence at ~50 Hz."""

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.cfg = cfg
        self.mel = MelSpectrogram(cfg)
        # Conv downsampling: 100 Hz mel -> 50 Hz tokens
        self.conv = nn.Conv1d(cfg.n_mels, cfg.d_model, kernel_size=cfg.frame_stack * 2,
                              stride=cfg.frame_stack, padding=cfg.frame_stack)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=cfg.d_model, nhead=cfg.n_heads,
                                     dim_feedforward=cfg.d_model * 4, batch_first=True)
            for _ in range(cfg.n_layers)
        ])

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        # pcm: (B, T) -> tokens: (B, T//hop//frame_stack, d_model)
        mel = self.mel(pcm)  # (B, n_mels, n_frames)
        x = self.conv(mel)   # (B, d_model, n_tokens)
        x = x.transpose(1, 2)  # (B, n_tokens, d_model)
        x = self.norm(x)
        for layer in self.layers:
            x = layer(x)
        return x
