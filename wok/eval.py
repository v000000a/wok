"""Held-out perplexity + chat/code smoke evaluation."""
from __future__ import annotations

import argparse
import math
import torch

from .infer import generate, load_model


@torch.no_grad()
def perplexity(model, data_dir: str, batch_size: int, max_batches: int = 50):
    from .data import PackedDataset
    ds = PackedDataset(data_dir, model.cfg.max_seq_len, split="val")
    dev = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    tot, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        loss = model.forward_loss(x.to(dev), y.to(dev), chunk_size=1024).item()
        tot += loss
        n += 1
    return tot / max(1, n)


PROMPTS = [
    "Explain what a Python decorator is in three sentences.",
    "Write a Python function that reverses a linked list.",
    "What is the difference between a process and a thread?",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", default=None, help="Pretrain data dir for validation perplexity")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-batches", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    model, tok, dev = load_model(args.ckpt, device=args.device, quantize=args.quantize)
    if args.data_dir:
        loss = perplexity(model, args.data_dir, args.batch_size, args.max_batches)
        print(f"[eval] val_loss={loss:.4f} ppl={math.exp(min(loss, 20.0)):.2f}", flush=True)
    if args.smoke:
        for prompt in PROMPTS:
            ids = tok.encode(tok.format_chat([{"role": "user", "content": prompt}]), bos=True)
            out, stats = generate(model, tok, ids, max_new_tokens=160,
                                  stop_ids=(tok.im_end_id, tok.eos_id))
            print(f"\n--- {prompt}\n{tok.decode(out)}\n[{stats['decode_tok_s']} tok/s]", flush=True)


if __name__ == "__main__":
    main()
