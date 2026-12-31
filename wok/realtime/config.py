"""Configuration for wok-realtime multimodal layer."""
from __future__ import annotations

from dataclasses import dataclass

from .audio import AudioConfig
from .video import VideoConfig
from .fusion import FusionConfig


@dataclass
class RealtimeConfig:
    # Backbone (wok 100M)
    backbone_dim: int = 768
    backbone_vocab: int = 32002

    # Audio
    audio: AudioConfig = None

    # Video
    video: VideoConfig = None

    # Fusion
    fusion: FusionConfig = None

    # Streaming
    audio_chunk_ms: int = 200       # process audio in 200ms chunks
    video_fps: float = 12.0        # 12 FPS video
    max_context_tokens: int = 4096  # rolling context window

    def __post_init__(self):
        if self.audio is None:
            self.audio = AudioConfig(d_model=256)
        if self.video is None:
            self.video = VideoConfig(d_model=256)
        if self.fusion is None:
            self.fusion = FusionConfig(
                audio_dim=self.audio.d_model,
                video_dim=self.video.d_model,
                backbone_dim=self.backbone_dim,
            )
