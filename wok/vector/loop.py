"""Real-time orchestration loop: capture -> model -> actions -> overlay.

The model is supplied as a callback `model_step(frame, audio) -> list[Action]`.
For wok-realtime this will run the multimodal model; for testing it can be a stub.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, List

from .actions import Action, ActionExecutor
from .capture import ScreenCapture
from .config import VectorConfig
from .overlay import OverlayWindow

try:
    from .audio import AudioCapture
    _HAS_AUDIO = True
except Exception:
    _HAS_AUDIO = False


class VectorLoop:
    def __init__(self, config: VectorConfig, model_step: Callable[[object, object], List[Action]] | None = None):
        self.config = config
        self.model_step = model_step or (lambda frame, audio: [])
        self.capture = ScreenCapture(region=config.capture_region, fps=config.fps,
                                    max_width=config.max_frame_width)
        self.overlay = OverlayWindow() if config.overlay_enabled else None
        self.executor = ActionExecutor(overlay=self.overlay)
        self._stop = threading.Event()
        self._audio_chunks: list = []
        self._audio = None

    def start_audio(self):
        if not _HAS_AUDIO:
            return
        try:
            self._audio = AudioCapture(rate=self.config.audio_rate,
                                       channels=self.config.audio_channels,
                                       chunk_ms=self.config.audio_chunk_ms)
            self._audio.start(lambda c: self._audio_chunks.append(c))
        except Exception as e:
            print(f"[vector] audio unavailable: {e}", flush=True)
            self._audio = None

    def stop(self):
        self._stop.set()
        if self._audio is not None:
            self._audio.stop()

    def run(self, max_rounds: int | None = None):
        if self.overlay:
            self.overlay.show()
        self.start_audio()
        rounds = 0
        prev_mouse = None
        try:
            for frame in self.capture.stream(self._stop):
                if max_rounds is not None and rounds >= max_rounds:
                    break
                if self.overlay is not None and getattr(self.overlay, "stopped", False):
                    self._stop.set()
                    break
                # Mouse takeover -> abort current actions
                if self.config.mouse_takeover_stops and self.capture.mouse_moved_by_user(prev_mouse):
                    if self.overlay:
                        self.overlay.set_status("User took control — paused")
                    prev_mouse = frame.cursor
                    time.sleep(0.2)
                    continue
                prev_mouse = frame.cursor

                audio = self._audio_chunks.pop() if self._audio_chunks else None
                if self.overlay:
                    self.overlay.set_status("Thinking…")
                actions = self.model_step(frame, audio) or []
                actions = actions[: self.config.max_actions_per_round]
                for a in actions:
                    if a.sensitive and self.config.pause_before_sensitive:
                        if self.overlay:
                            self.overlay.set_status(f"Confirm: {a.kind} {a.text or ''}")
                        # In a real UI, wait for user confirm; here we skip sensitive actions.
                        continue
                    res = self.executor.execute(a)
                    if self.overlay:
                        self.overlay.set_status(f"{a.kind} -> {res}")
                rounds += 1
        finally:
            self.stop()
            if self.overlay:
                self.overlay.set_status("Stopped")