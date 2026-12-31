"""Cross-platform screen capture at 11-15 FPS."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterator

try:
    import mss
    _HAS_MSS = True
except Exception:
    _HAS_MSS = False

try:
    from PIL import ImageGrab
    _HAS_PIL_GRAB = True
except Exception:
    _HAS_PIL_GRAB = False


@dataclass
class Frame:
    image: object          # PIL.Image
    timestamp: float
    cursor: tuple[int, int] | None = None


class ScreenCapture:
    """Yields Frame objects at the configured FPS. Cross-platform."""

    def __init__(self, region=None, fps: float = 12.0, max_width: int = 1280):
        self.region = region
        self.fps = fps
        self.max_width = max_width
        self._sct = mss.mss() if _HAS_MSS else None
        self._last_mouse = None

    def _grab(self):
        if _HAS_MSS and self._sct is not None:
            mon = self._sct.monitors[1] if len(self._sct.monitors) > 1 else self._sct.monitors[0]
            if self.region:
                x, y, w, h = self.region
                mon = {"left": x, "top": y, "width": w, "height": h}
            raw = self._sct.grab(mon)
            from PIL import Image
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        elif _HAS_PIL_GRAB:
            bbox = None
            if self.region:
                x, y, w, h = self.region
                bbox = (x, y, x + w, y + h)
            img = ImageGrab.grab(bbox=bbox, all_screens=True)
        else:
            raise RuntimeError("No screen capture backend (install mss or Pillow with grab support).")
        if img.width > self.max_width:
            scale = self.max_width / img.width
            img = img.resize((self.max_width, int(img.height * scale)))
        return img

    def _mouse_pos(self):
        try:
            import pyautogui
            return pyautogui.position()
        except Exception:
            return None

    def stream(self, stop_event) -> Iterator[Frame]:
        interval = 1.0 / max(1.0, self.fps)
        while not stop_event.is_set():
            t0 = time.time()
            img = self._grab()
            yield Frame(image=img, timestamp=t0, cursor=self._mouse_pos())
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def mouse_moved_by_user(self, prev_pos) -> bool:
        cur = self._mouse_pos()
        if prev_pos is None or cur is None:
            return False
        return abs(cur[0] - prev_pos[0]) + abs(cur[1] - prev_pos[1]) > 8