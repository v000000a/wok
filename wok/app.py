"""One-command local launcher: quantized CPU model + browser chat UI."""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser

from .serve import Handler, ServerState
from .infer import load_model
from .tokenizer import DEFAULT_SYSTEM


def find_checkpoint(root: str | None = None) -> str:
    candidates = []
    if root:
        candidates.append(root)
    candidates += [
        os.path.join(os.getcwd(), "ckpt"),
        os.path.join(os.path.expanduser("~"), ".wok", "ckpt"),
        os.path.join(os.getcwd(), "model.pt"),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.path.isfile(os.path.join(c, "model.pt")):
            return c
        if os.path.isfile(c) and c.endswith("model.pt"):
            return c
    raise FileNotFoundError("No checkpoint found. Pass --ckpt PATH (need model.pt + tokenizer/tokenizer.json).")


def main():
    p = argparse.ArgumentParser(description="Launch wok locally for chat & coding")
    p.add_argument("--ckpt", default=None, help="Checkpoint dir (auto-detected if omitted)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tools", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    ckpt = find_checkpoint(args.ckpt)
    print(f"[wok] loading {ckpt} (int8={args.quantize}) ...", flush=True)
    t0 = time.time()
    model, tok, dev = load_model(ckpt, device="cpu", quantize=args.quantize, threads=args.threads)
    print(f"[wok] ready in {time.time() - t0:.1f}s | {model.n_params():,} params | tools={args.tools}", flush=True)

    serve_args = argparse.Namespace(
        system=DEFAULT_SYSTEM, tools=args.tools, max_tool_rounds=3,
        max_new_tokens=512, temperature=0.7, top_p=0.9,
    )
    Handler.state = ServerState(model, tok, dev, serve_args)
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[wok] open {url}  (Ctrl+C to quit)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[wok] bye", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
