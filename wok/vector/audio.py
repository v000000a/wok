"""16 kHz audio capture + simple energy-based VAD for barge-in detection."""
from __future__ import annotations

import time

try:
    import sounddevice as sd
    import numpy as np
    _HAS_SD = True
except Exception:
    _HAS_SD = False
    np = None


class AudioCapture:
    def __init__(self, rate: int = 16000, channels: int = 1, chunk_ms: int = 100):
        self.rate = rate
        self.channels = channels
        self.chunk = int(rate * chunk_ms / 1000)
        self._stream = None

    @staticmethod
    def available() -> bool:
        return _HAS_SD

    def start(self, callback):
        if not _HAS_SD:
            raise RuntimeError("sounddevice not installed (pip install sounddevice)")
        def cb(indata, frames, time_info, status):
            callback(indata.copy())
        self._stream = sd.InputStream(samplerate=self.rate, channels=self.channels,
                                      blocksize=self.chunk, callback=cb, dtype="float32")
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @staticmethod
    def energy_vad(chunk, threshold: float = 0.01) -> bool:
        if not _HAS_SD:
            return False
        rms = float((chunk ** 2).mean() ** 0.5)
        return rms > threshold