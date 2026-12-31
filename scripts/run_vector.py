"""Launch the Vector real-time layer."""
from __future__ import annotations

import argparse
import math
import sys
import time

sys.path.insert(0, ".")

from wok.vector import VectorConfig, VectorLoop, Action
from wok.vector.providers import create as create_provider


def synthetic_step(frame, audio):
    cx, cy = (frame.cursor or (640, 360))
    r = 60
    t = time.time()
    x = int(cx + r * math.cos(t))
    y = int(cy + r * math.sin(t))
    return [Action(kind="highlight", bbox=(x - 20, y - 20, 40, 40))]


def main():
    p = argparse.ArgumentParser(description="Run the Vector real-time layer")
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--rounds", type=int, default=0, help="Max rounds (0 = unlimited)")
    p.add_argument("--dry-run", action="store_true", help="Use synthetic model step")
    p.add_argument("--provider", default="wok", choices=["wok","openai","gemini","openrouter"])
    p.add_argument("--model", default="", help="Model name for the provider")
    p.add_argument("--api-key", default="", help="API key for the provider")
    p.add_argument("--no-overlay", action="store_true")
    args = p.parse_args()

    cfg = VectorConfig(fps=args.fps, overlay_enabled=not args.no_overlay)
    provider = create_provider(args.provider, model=args.model, api_key=args.api_key)

    def model_step(frame, audio):
        if args.dry_run:
            return synthetic_step(frame, audio)
        # Real model step: capture frame → encode → provider → actions
        # (wired up when wok-realtime model ships)
        return []

    loop = VectorLoop(cfg, model_step=model_step)
    if loop.overlay is not None:
        loop.overlay.on_text = lambda text: loop.overlay.log("user", text)
    print(f"[vector] starting (fps={cfg.fps}, provider={args.provider}, dry_run={args.dry_run}).")
    print("[vector] Press Ctrl+C to stop. Move mouse to top-left for pyautogui failsafe (if using uinput, use Ctrl+C).")
    try:
        loop.run(max_rounds=args.rounds if args.rounds > 0 else None)
    except KeyboardInterrupt:
        loop.stop()
        print("\n[vector] stopped")


if __name__ == "__main__":
    main()
