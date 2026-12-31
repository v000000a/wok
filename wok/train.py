"""Unified pretraining / SFT loop: AMP, grad accumulation, resume, time budget."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time

# Threading env vars must be set before torch import to take effect.
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "6")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "6")

import numpy as np
import torch

from .config import ModelConfig, get_model_config
from .data import make_loader
from .model import WokModel


def configure_threads(n: int) -> None:
    # Use physical P-cores only; hyperthreading hurts matmul throughput.
    n = min(n, 6)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(min(2, n))
    except RuntimeError:
        pass
    try:
        torch.set_flush_denormal(True)
    except Exception:
        pass
    try:
        torch.backends.mkldnn.enabled = True
        torch.backends.mkldnn.matmul.fp32_precision = "bf16" if False else "fp32"
    except Exception:
        pass


def lr_lambda(step: int, warmup: int, total: int, min_ratio: float):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(out_dir: str, model: WokModel, opt, scaler, step: int,
                    tokens: int, tok_path: str | None, gen_state, numbered: bool = False):
    latest = os.path.join(out_dir, "latest")
    os.makedirs(latest, exist_ok=True)
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict()},
               os.path.join(latest, "model.pt"))
    torch.save({
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step, "tokens": tokens,
        "rng_py": random.getstate(), "rng_np": np.random.get_state(),
        "rng_torch": torch.get_rng_state(), "gen_state": gen_state,
    }, os.path.join(latest, "train_state.pt"))
    if tok_path and os.path.isfile(tok_path):
        tdir = os.path.join(out_dir, "tokenizer")
        os.makedirs(tdir, exist_ok=True)
        dst = os.path.join(tdir, "tokenizer.json")
        if not os.path.exists(dst):
            shutil.copyfile(tok_path, dst)
    if numbered:
        snap = os.path.join(out_dir, f"step_{step:07d}")
        os.makedirs(snap, exist_ok=True)
        shutil.copyfile(os.path.join(latest, "model.pt"), os.path.join(snap, "model.pt"))
        # Keep only the last 3 numbered snapshots to avoid filling the VM disk.
        snaps = sorted(d for d in os.listdir(out_dir) if d.startswith("step_"))
        for old in snaps[:-3]:
            shutil.rmtree(os.path.join(out_dir, old), ignore_errors=True)
    print(f"[ckpt] saved step {step} ({tokens:,} tokens) -> {latest}", flush=True)


def load_weights(model: WokModel, path: str, device: torch.device):
    if os.path.isdir(path):
        path = os.path.join(path, "model.pt")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    print(f"[init] loaded weights from {path}", flush=True)


@torch.no_grad()
def eval_val(model: WokModel, data_dir: str, seq_len: int, batch_size: int,
             device: torch.device, amp_dtype, sdpa_guard=None, max_batches: int = 20):
    from .data import PackedDataset
    try:
        ds = PackedDataset(data_dir, seq_len, split="val")
    except (AssertionError, FileNotFoundError):
        return None
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    model.eval()
    tot_loss, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            with sdpa_guard():
                loss = model.forward_loss(x, y, chunk_size=1024)
        tot_loss += loss.item()
        n += 1
    model.train()
    if not n:
        return None
    loss = tot_loss / n
    return {"loss": loss, "ppl": math.exp(min(loss, 20.0))}


def main():
    p = argparse.ArgumentParser(description="Train wok from scratch")
    p.add_argument("--config", default="tiny", help="tiny|small|medium or path to config JSON")
    p.add_argument("--data-dir", required=True, help="Directory with meta.json (pretrain or SFT shards)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tokenizer", default=None, help="Path to tokenizer.json")
    p.add_argument("--init-from", default=None, help="Checkpoint dir/model.pt to initialize weights from")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=0, help="Stop and save after N seconds (Colab sessions)")
    p.add_argument("--batch-size", type=int, default=8, help="Micro-batch size")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--loss-chunk", type=int, default=1024)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=0, help="CPU intra-op threads (0 = auto)")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    threads = args.threads or (min(12, os.cpu_count() or 4) if not torch.cuda.is_available() else 2)
    configure_threads(threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} threads={torch.get_num_threads()} cuda={torch.cuda.is_available()}", flush=True)

    with open(os.path.join(args.data_dir, "meta.json")) as f:
        data_meta = json.load(f)
    kind = data_meta["kind"]

    # seq_len comes from the checkpoint/config for training; packed data is built for that seq_len.
    cfg = get_model_config(args.config, vocab_size=data_meta["vocab_size"])
    if os.path.isdir(args.out_dir) and os.path.isfile(os.path.join(args.out_dir, "latest", "model.pt")) and not args.init_from and not args.no_resume:
        cfg = ModelConfig.from_dict(torch.load(os.path.join(args.out_dir, "latest", "model.pt"),
                                               map_location="cpu", weights_only=False)["config"])
    seq_len = cfg.max_seq_len
    if kind == "sft":
        assert data_meta["seq_len"] == seq_len, f"SFT seq_len {data_meta['seq_len']} != model max_seq_len {seq_len}"

    model = WokModel(cfg).to(device)
    print(f"[model] {cfg} -> {model.n_params():,} params", flush=True)
    if args.init_from:
        load_weights(model, args.init_from, device)
    if args.compile:
        model = torch.compile(model)

    amp_dtype = None
    scaler = None
    use_efficient_sdpa = False
    if device.type == "cuda":
        # cuDNN autotune picks fastest conv/attention kernels for fixed shapes.
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        # Enable all SDPA backends (flash + mem-efficient + math).
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass
        # Harmless on T4 (TF32 unavailable there); helps on Ampere+ if ever used.
        try:
            torch.set_float32_matmul_precision("medium")
        except Exception:
            pass
        # sm75 (T4): efficient SDPA kernel requires fp16, and math fallback OOMs at seq=2048.
        sm = torch.cuda.get_device_capability(device)[0]
        if sm >= 8 and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
            print("[amp] bf16 autocast", flush=True)
        else:
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")
            use_efficient_sdpa = True
            print("[amp] fp16 autocast + GradScaler + efficient SDPA (sm<80)", flush=True)
    else:
        print("[amp] fp32 on CPU", flush=True)

    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa_guard():
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]) if use_efficient_sdpa else nullcontext()

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )
    tok_path = args.tokenizer or (os.path.join(args.out_dir, "tokenizer", "tokenizer.json")
                                  if os.path.isfile(os.path.join(args.out_dir, "tokenizer", "tokenizer.json")) else None)

    loader, ds = make_loader(args.data_dir, seq_len, args.batch_size, args.workers, seed=args.seed, pin_memory=(device.type == "cuda"))
    gen_state = loader.generator.get_state()
    step, tokens_seen = 0, 0

    state_path = os.path.join(args.out_dir, "latest", "train_state.pt")
    if os.path.isfile(state_path) and not args.no_resume and not args.init_from:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        step, tokens_seen = st["step"], st["tokens"]
        opt.load_state_dict(st["optimizer"])
        if scaler is not None and st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        if st.get("rng_py") is not None: random.setstate(st["rng_py"])
        if st.get("rng_np") is not None: np.random.set_state(st["rng_np"])
        if st.get("rng_torch") is not None: torch.set_rng_state(st["rng_torch"])
        if st.get("gen_state") is not None: loader.generator.set_state(st["gen_state"])
        print(f"[resume] from step {step}, {tokens_seen:,} tokens", flush=True)

    # Estimate total steps for cosine schedule if max_steps / max_tokens given.
    token_per_opt_step = args.batch_size * args.grad_accum * seq_len
    total_steps = args.max_steps or 0
    if not total_steps and args.max_tokens:
        total_steps = max(1, args.max_tokens // token_per_opt_step)
    if not total_steps:
        total_steps = max(1000, len(ds) // (args.batch_size * args.grad_accum))
    print(f"[train] kind={kind} samples={len(ds):,} target_steps={total_steps:,} "
          f"tokens/opt_step={token_per_opt_step:,}", flush=True)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, args.warmup_steps, total_steps, args.min_lr_ratio)
    )
    import signal as _signal
    stop_requested = {"v": False}

    def _request_stop(signum, frame):
        stop_requested["v"] = True
        print(f"[train] received signal {signum}, will checkpoint and stop", flush=True)

    _signal.signal(_signal.SIGTERM, _request_stop)
    _signal.signal(_signal.SIGINT, _request_stop)

    model.train()
    loader_iter = iter(loader)
    t0 = time.time()
    window_loss, window_tok, window_t = 0.0, 0, time.time()
    logf = open(os.path.join(args.out_dir, "log.jsonl"), "a")

    def cleanup_and_exit(reason: str):
        save_checkpoint(args.out_dir, model, opt, scaler, step, tokens_seen,
                        tok_path, loader.generator.get_state())
        logf.close()
        print(f"[done] {reason} in {(time.time()-t0)/60:.1f} min", flush=True)

    try:
        while True:
            if args.max_steps and step >= args.max_steps:
                cleanup_and_exit("max_steps reached")
                break
            if args.max_tokens and tokens_seen >= args.max_tokens:
                cleanup_and_exit("max_tokens reached")
                break
            if args.time_budget and (time.time() - t0) >= args.time_budget:
                cleanup_and_exit("time budget reached")
                break
            if stop_requested["v"]:
                cleanup_and_exit("signal received")
                break

            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_tokens = 0
            for _ in range(args.grad_accum):
                try:
                    x, y = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(loader)
                    x, y = next(loader_iter)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    with sdpa_guard():
                        loss = model.forward_loss(x, y, chunk_size=args.loss_chunk)
                scaled = loss / args.grad_accum
                (scaler.scale(scaled) if scaler is not None else scaled).backward()
                accum_loss += loss.item() / args.grad_accum
                step_tokens += x.numel()
                tokens_seen += x.numel()

            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            step += 1
            window_loss += accum_loss
            window_tok += step_tokens

            if step % args.log_every == 0:
                dt = max(1e-6, time.time() - window_t)
                avg = window_loss / args.log_every
                rec = {
                    "step": step, "tokens": tokens_seen, "loss": round(avg, 4),
                    "ppl": round(math.exp(min(avg, 20.0)), 3),
                    "tok_s": round(window_tok / dt), "lr": sched.get_last_lr()[0],
                    "elapsed_min": round((time.time() - t0) / 60, 2),
                }
                print("[train] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                window_loss, window_tok, window_t = 0.0, 0, time.time()

            if args.eval_every and step % args.eval_every == 0 and kind == "pretrain":
                ev = eval_val(model, args.data_dir, seq_len, args.batch_size, device, amp_dtype, sdpa_guard)
                if ev:
                    print(f"[eval] loss={ev['loss']:.4f} ppl={ev['ppl']:.2f}", flush=True)
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(args.out_dir, model, opt, scaler, step, tokens_seen,
                                tok_path, loader.generator.get_state(), numbered=True)
    except KeyboardInterrupt:
        cleanup_and_exit("interrupted")


if __name__ == "__main__":
    main()
