"""Action decoder: model output -> mouse/keyboard/draw actions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE = "type"
    KEY = "key"
    SCROLL = "scroll"
    MOVE = "move"
    DRAW = "draw"
    SPEAK = "speak"
    WAIT = "wait"


@dataclass
class Action:
    type: ActionType
    x: int | None = None
    y: int | None = None
    text: str | None = None
    key: str | None = None
    dx: int | None = None
    dy: int | None = None
    duration_ms: int | None = None
    points: list[tuple[int, int]] | None = None

    def to_json(self) -> str:
        d = {"type": self.type.value}
        for k in ("x", "y", "text", "key", "dx", "dy", "duration_ms", "points"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return json.dumps(d)

    @classmethod
    def from_json(cls, s: str) -> "Action":
        d = json.loads(s)
        return cls(type=ActionType(d["type"]), **{k: v for k, v in d.items() if k != "type"})


def parse_actions(text: str) -> list[Action]:
    """Parse model output text into a list of actions."""
    actions = []
    # Look for JSON action blocks in model output
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("{") and "type" in line:
            try:
                actions.append(Action.from_json(line))
            except (json.JSONDecodeError, ValueError):
                continue
    return actions
