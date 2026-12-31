"""Cross-platform, low-latency input control for Vector.

No pyautogui: it breaks on Wayland, injects artificial pauses, and only does
absolute moves. Instead we use kernel-level uinput on Linux (works on X11 and
Wayland, supports real relative deltas) and SendInput on Windows.
"""
from __future__ import annotations

import os
import platform
import sys
import time

_IS_LINUX = sys.platform.startswith("linux")
_IS_WINDOWS = sys.platform.startswith("win")

# --- Linux: uinput via evdev (kernel-level, Wayland-safe, relative deltas) ---
_HAS_UINPUT = False
if _IS_LINUX:
    try:
        import evdev
        from evdev import UInput, ecodes as e
        _HAS_UINPUT = True
    except Exception:
        _HAS_UINPUT = False

# --- Windows: SendInput via ctypes ---
_HAS_SENDINPUT = False
if _IS_WINDOWS:
    try:
        import ctypes
        from ctypes import wintypes
        _HAS_SENDINPUT = True
    except Exception:
        _HAS_SENDINPUT = False


SENSITIVE_KEYWORDS = ("send", "delete", "submit", "publish", "pay", "confirm", "remove", "trash")


class InputController:
    def __init__(self, safety_pause: bool = True):
        self.safety_pause = safety_pause
        self._platform = "linux-uinput" if _HAS_UINPUT else ("windows-sendinput" if _HAS_SENDINPUT else "none")
        if self._platform == "none":
            raise RuntimeError(
                "No input backend available. Linux: pip install evdev. Windows: built-in ctypes (should work)."
            )
        self._ui = None
        if _HAS_UINPUT:
            self._init_uinput()

    def _init_uinput(self):
        import evdev
        from evdev import UInput, ecodes as e
        cap = {
            e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE,
                        e.KEY_A, e.KEY_B, e.KEY_C, e.KEY_D, e.KEY_E, e.KEY_F,
                        e.KEY_G, e.KEY_H, e.KEY_I, e.KEY_J, e.KEY_K, e.KEY_L,
                        e.KEY_M, e.KEY_N, e.KEY_O, e.KEY_P, e.KEY_Q, e.KEY_R,
                        e.KEY_S, e.KEY_T, e.KEY_U, e.KEY_V, e.KEY_W, e.KEY_X,
                        e.KEY_Y, e.KEY_Z, e.KEY_0, e.KEY_1, e.KEY_2, e.KEY_3,
                        e.KEY_4, e.KEY_5, e.KEY_6, e.KEY_7, e.KEY_8, e.KEY_9,
                        e.KEY_SPACE, e.KEY_ENTER, e.KEY_BACKSPACE, e.KEY_TAB,
                        e.KEY_ESC, e.KEY_LEFTCTRL, e.KEY_LEFTSHIFT],
            e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL],
            e.EV_ABS: [],
        }
        self._ui = UInput(cap, name="wok-vector-virtual", version=0x3)
        self._ecodes = e

    # ---------- absolute move ----------
    def move(self, x: int, y: int, duration: float = 0.0):
        # Convert absolute target to relative deltas from current position.
        cx, cy = self._current_pos()
        dx, dy = x - cx, y - cy
        self.move_relative(dx, dy)

    def move_relative(self, dx: int, dy: int, steps: int = 1):
        if _HAS_UINPUT:
            e = self._ecodes
            # Smooth in small steps for natural motion.
            for i in range(max(1, steps)):
                self._ui.write(e.EV_REL, e.REL_X, int(dx / steps))
                self._ui.write(e.EV_REL, e.REL_Y, int(dy / steps))
                self._ui.syn()
                if steps > 1:
                    time.sleep(0.005)
        elif _HAS_SENDINPUT:
            self._sendinput_relative(dx, dy)

    def _current_pos(self):
        if _IS_LINUX:
            try:
                # Read from /proc or evdev? Use xdotool if available.
                import subprocess
                out = subprocess.check_output(["xdotool", "getmouselocation", "--shell"], text=True, stderr=subprocess.DEVNULL)
                vals = dict(line.split("=", 1) for line in out.split() if "=" in line)
                return int(vals.get("X", 0)), int(vals.get("Y", 0))
            except Exception:
                return 0, 0
        if _IS_WINDOWS:
            import ctypes
            pt = ctypes.wintypes.POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return pt.x, pt.y
        return 0, 0

    def _sendinput_relative(self, dx, dy):
        import ctypes
        from ctypes import wintypes
        MOUSEEVENTF_MOVE = 0x0001
        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG))]
        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]
        inp = INPUT(type=0, mi=MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=MOUSEEVENTF_MOVE, time=0, dwExtraInfo=None))
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def click(self, x=None, y=None, button: str = "left", double: bool = False):
        if x is not None and y is not None:
            cx, cy = self._current_pos()
            self.move_relative(x - cx, y - cy)
        btn_map_linux = {"left": 272, "right": 273, "middle": 274}  # BTN_LEFT etc
        if _HAS_UINPUT:
            e = self._ecodes
            code = { "left": e.BTN_LEFT, "right": e.BTN_RIGHT, "middle": e.BTN_MIDDLE }[button]
            for _ in range(2 if double else 1):
                self._ui.write(e.EV_KEY, code, 1); self._ui.syn()
                self._ui.write(e.EV_KEY, code, 0); self._ui.syn()
        elif _HAS_SENDINPUT:
            import ctypes
            flags = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}[button]
            down, up = flags
            for _ in range(2 if double else 1):
                self._send_mouse(down); self._send_mouse(up)

    def _send_mouse(self, flag):
        import ctypes
        from ctypes import wintypes
        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG))]
        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("mi", MOUSEINPUT)]
        inp = INPUT(type=0, mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=None))
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def type_text(self, text: str, interval: float = 0.0):
        if _HAS_UINPUT:
            # Minimal: emit via uinput keys for ASCII. Full unicode needs XTest/IBus; fall back to xdotool.
            try:
                import subprocess, shlex
                subprocess.run(["xdotool", "type", "--delay", str(int(interval * 1000)), text], check=True)
                return
            except Exception:
                pass
        if _IS_WINDOWS:
            import ctypes
            for ch in text:
                # Use SendInput with KEYEVENTF_UNICODE
                KEYEVENTF_UNICODE = 0x0004
                KEYEVENTF_KEYUP = 0x0002
                class KEYBDINPUT(ctypes.Structure):
                    _fields_ = [("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort),
                                ("dwFlags", ctypes.c_uint), ("time", ctypes.c_uint),
                                ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]
                class INPUT(ctypes.Structure):
                    _fields_ = [("type", ctypes.c_uint), ("ki", KEYBDINPUT)]
                for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                    inp = INPUT(type=1, ki=KEYBDINPUT(wVk=0, wScan=ord(ch), dwFlags=flags, time=0, dwExtraInfo=None))
                    ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))
                if interval:
                    time.sleep(interval)
            return
        raise RuntimeError("type_text not available on this platform")

    def press(self, key: str):
        if _HAS_UINPUT:
            try:
                import subprocess
                subprocess.run(["xdotool", "key", key], check=True)
                return
            except Exception:
                pass
        raise RuntimeError("press not available")

    def scroll(self, clicks: int):
        if _HAS_UINPUT:
            e = self._ecodes
            self._ui.write(e.EV_REL, e.REL_WHEEL, clicks)
            self._ui.syn()
        elif _HAS_SENDINPUT:
            self._send_mouse(0x0800 if clicks > 0 else 0x1000)  # MOUSEEVENTF_WHEEL up/down approx

    def close(self):
        if self._ui is not None:
            self._ui.close()
            self._ui = None

    @staticmethod
    def available() -> bool:
        return _HAS_UINPUT or _HAS_SENDINPUT