"""Configuration for the Vector real-time layer."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VectorConfig:
    # Capture
    fps: float = 12.0                 # 11-15 FPS target
    capture_region: tuple | None = None  # (x, y, w, h) or None for full screen
    max_frame_width: int = 1280        # downscale for model input
    # Audio
    audio_rate: int = 16000            # 16 kHz
    audio_channels: int = 1
    audio_chunk_ms: int = 100          # 100 ms chunks
    # Overlay UI (Skydive-style)
    overlay_enabled: bool = True
    overlay_top: bool = True           # always-on-top
    show_cursor_trail: bool = True
    # Safety
    pause_before_sensitive: bool = True  # confirm before send/delete/submit
    mouse_takeover_stops: bool = True   # user moving mouse aborts current action
    max_actions_per_round: int = 8
    action_timeout_s: float = 10.0
    # Model
    context_tokens: int = 2048