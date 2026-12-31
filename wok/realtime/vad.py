"""Voice Activity Detection: barge-in / interruption detection."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VADConfig:
    energy_threshold: float = 0.01
    min_speech_ms: int = 100
    min_silence_ms: int = 300


class SimpleVAD:
    """Energy-based VAD for barge-in detection."""

    def __init__(self, cfg: VADConfig | None = None):
        self.cfg = cfg or VADConfig()
        self._speech_frames = 0
        self._silence_frames = 0

    def is_speech(self, chunk: bytes, sample_rate: int = 16000) -> bool:
        """Return True if chunk contains speech (energy above threshold)."""
        import struct
        n = len(chunk) // 2
        if n == 0:
            return False
        samples = struct.unpack(f"<{n}h", chunk[:n * 2])
        energy = sum(s * s for s in samples) / n / (32768 ** 2)
        if energy > self.cfg.energy_threshold:
            self._speech_frames += 1
            self._silence_frames = 0
            return self._speech_frames * (1000 // (sample_rate // n)) >= self.cfg.min_speech_ms
        else:
            self._silence_frames += 1
            self._speech_frames = 0
            return False

    def reset(self) -> None:
        self._speech_frames = 0
        self._silence_frames = 0
