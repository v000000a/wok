"""Action schema + executor for Vector (click, type, scroll, draw, highlight, speak)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .input import InputController


@dataclass
class Action:
    kind: str                 # click | double_click | type | press | scroll | move | highlight | draw | speak | wait
    x: int | None = None
    y: int | None = None
    text: str | None = None
    key: str | None = None
    amount: int | None = None
    bbox: tuple | None = None  # (x, y, w, h) for highlight/draw
    sensitive: bool = False
    extra: dict = field(default_factory=dict)


SENSITIVE = {"send", "delete", "submit", "publish", "pay", "confirm", "remove", "trash"}


class ActionExecutor:
    def __init__(self, controller: InputController | None = None, overlay=None):
        self.controller = controller
        self.overlay = overlay

    def execute(self, action: Action) -> str:
        try:
            if action.kind == "move" and action.x is not None:
                self.controller.move(action.x, action.y)
                return "moved"
            if action.kind == "click":
                if self._sensitive_text(action):
                    return "BLOCKED: sensitive action requires confirmation"
                self.controller.click(action.x, action.y, double=action.kind == "double_click")
                return "clicked"
            if action.kind == "type" and action.text is not None:
                self.controller.type_text(action.text)
                return "typed"
            if action.kind == "press" and action.key:
                self.controller.press(action.key)
                return "pressed"
            if action.kind == "scroll" and action.amount is not None:
                self.controller.scroll(action.amount)
                return "scrolled"
            if action.kind == "highlight" and action.bbox:
                if self.overlay:
                    self.overlay.highlight(*action.bbox)
                return "highlighted"
            if action.kind == "draw" and action.bbox:
                if self.overlay:
                    self.overlay.highlight(*action.bbox)
                return "drawn"
            if action.kind == "speak" and action.text:
                return f"speak: {action.text}"
            if action.kind == "wait":
                import time
                time.sleep(action.amount or 0.5)
                return "waited"
            return f"unknown action: {action.kind}"
        except Exception as e:
            return f"error: {type(e).__name__}: {e}"

    def _sensitive_text(self, action: Action) -> bool:
        t = (action.text or "").lower()
        target = (action.extra.get("target") or "").lower()
        return any(k in t or k in target for k in SENSITIVE) or action.sensitive