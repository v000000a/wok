"""Vector: real-time multimodal layer for wok-realtime (audio + video + computer use).

This package is the *layer*, not a model. It handles screen capture, input control,
overlay UI, audio capture, and the real-time orchestration loop. The model (wok-realtime)
plugs in via a `model_step(frame, audio) -> list[Action]` callback.

Target OSes: any Linux (X11/Wayland via mss) and Windows 10+.
"""
from .config import VectorConfig
from .actions import Action
from .loop import VectorLoop

__all__ = ["VectorConfig", "Action", "VectorLoop"]