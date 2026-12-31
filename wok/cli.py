"""Ollama-style CLI for wok: `wok chat`, `wok run`, `wok pull`, `wok list`."""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DEFAULT = os.path.join(ROOT, "ckpt", "model.pt")


def _resolve_ckpt(ckpt_arg=None):
    if ckpt_arg and os.path.isfile(ckpt_arg):
        return ckpt_arg
    if os.path.isfile(CKPT_DEFAULT):
        return CKPT_DEFAULT
    # search nearby
    for c in ["./ckpt/model.pt", "./model.pt", os.path.expanduser("~/.wok/model.pt")]:
        if os.path.isfile(c):
            return c
    print("No checkpoint found. Run `wok pull` to download one.", file=sys.stderr)
    sys.exit(1)


def cmd_chat(args):
    sys.argv = ["wok.infer", "--ckpt", _resolve_ckpt(args.ckpt),
                "--chat", "--quantize", "--tools",
                "--temperature", str(args.temperature),
                "--max-new-tokens", str(args.max_new_tokens)]
    if args.prompt:
        sys.argv += ["--prompt", args.prompt]
    from .infer import main
    main()


def cmd_run(args):
    sys.argv = ["wok.infer", "--ckpt", _resolve_ckpt(args.ckpt),
                "--quantize", "--prompt", args.prompt,
                "--temperature", str(args.temperature),
                "--max-new-tokens", str(args.max_new_tokens)]
    from .infer import main
    main()


def cmd_pull(args):
    import subprocess
    dest = os.path.dirname(_resolve_ckpt(None)) if os.path.isfile(CKPT_DEFAULT) else os.path.join(ROOT, "ckpt")
    os.makedirs(dest, exist_ok=True)
    os.makedirs(os.path.join(dest, "tokenizer"), exist_ok=True)
    colab = os.path.expanduser("~/.local/bin/colab")
    for remote, local in [
        ("/content/runs/pretrain/latest/model.pt", os.path.join(dest, "model.pt")),
        ("/content/runs/pretrain/latest/train_state.pt", os.path.join(dest, "train_state.pt")),
        ("/content/data/tokenizer/tokenizer.json", os.path.join(dest, "tokenizer", "tokenizer.json")),
    ]:
        print(f"pulling {remote} -> {local}")
        subprocess.run([colab, "download", remote, local], check=True)
    print("done.")


def cmd_list(args):
    ckpt = _resolve_ckpt(None) if os.path.isfile(CKPT_DEFAULT) else None
    if ckpt:
        import torch
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        ts_path = os.path.join(os.path.dirname(ckpt), "train_state.pt")
        step, tokens = "?", "?"
        if os.path.isfile(ts_path):
            ts = torch.load(ts_path, map_location="cpu", weights_only=False)
            step = ts.get("step", "?")
            tokens = ts.get("tokens", "?")
        print(f"{ckpt}  step={step}  tokens={tokens}  params={sum(v.numel() for v in c['model'].values()):,}")
    else:
        print("no checkpoint")


def main():
    p = argparse.ArgumentParser(prog="wok", description="wok — local chat + code LLM")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("chat", help="interactive chat (default)")
    c.add_argument("prompt", nargs="?", default=None)
    c.add_argument("--ckpt", default=None)
    c.add_argument("--temperature", type=float, default=0.7)
    c.add_argument("--max-new-tokens", type=int, default=256)
    r = sub.add_parser("run", help="single prompt")
    r.add_argument("prompt")
    r.add_argument("--ckpt", default=None)
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--max-new-tokens", type=int, default=256)
    sub.add_parser("pull", help="download latest checkpoint from Colab")
    sub.add_parser("list", help="show checkpoint info")
    args = p.parse_args()
    if args.cmd is None or args.cmd == "chat":
        if not hasattr(args, "prompt"):
            args.prompt = None
            args.ckpt = None
            args.temperature = 0.7
            args.max_new_tokens = 256
        cmd_chat(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "pull":
        cmd_pull(args)
    elif args.cmd == "list":
        cmd_list(args)


if __name__ == "__main__":
    main()
