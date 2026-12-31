"""Streaming temporal state: maintains context across audio/video chunks."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch


@dataclass
class StreamState:
    """Rolling buffer of recent audio/video tokens + model KV cache."""
    audio_tokens: deque = field(default_factory=lambda: deque(maxlen=256))
    video_tokens: deque = field(default_factory=lambda: deque(maxlen=64))
    text_tokens: deque = field(default_factory=lambda: deque(maxlen=512))
    # KV cache for the backbone (managed by infer.py)
    kv_cache: dict | None = None

    def push_audio(self, tokens: torch.Tensor) -> None:
        for t in tokens:
            self.audio_tokens.append(t)

    def push_video(self, tokens: torch.Tensor) -> None:
        for t in tokens:
            self.video_tokens.append(t)

    def push_text(self, tokens: torch.Tensor) -> None:
        for t in tokens:
            self.text_tokens.append(t)

    def get_audio_tensor(self) -> torch.Tensor | None:
        if not self.audio_tokens:
            return None
        return torch.stack(list(self.audio_tokens))

    def get_video_tensor(self) -> torch.Tensor | None:
        if not self.video_tokens:
            return None
        return torch.stack(list(self.video_tokens))

    def clear(self) -> None:
        self.audio_tokens.clear()
        self.video_tokens.clear()
        self.text_tokens.clear()
        self.kv_cache = None
