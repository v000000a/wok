"""Credential storage via libsecret (secret-tool). Works with KWallet, GNOME Keyring, etc."""
from __future__ import annotations

import subprocess


def store(key: str, value: str) -> bool:
    try:
        p = subprocess.run(
            ["secret-tool", "store", "--label", f"wok-vector:{key}", "wok", key],
            input=value.encode(), capture_output=True, timeout=10)
        return p.returncode == 0
    except Exception:
        return False


def load(key: str) -> str:
    try:
        p = subprocess.run(
            ["secret-tool", "lookup", "wok", key],
            capture_output=True, timeout=10)
        if p.returncode == 0:
            return p.stdout.decode().strip()
    except Exception:
        pass
    return ""


def delete(key: str) -> bool:
    try:
        p = subprocess.run(
            ["secret-tool", "clear", "wok", key],
            capture_output=True, timeout=10)
        return p.returncode == 0
    except Exception:
        return False
