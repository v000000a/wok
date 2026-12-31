"""Multithreaded KV-cache inference, sampling, CPU int8 quantization, chat CLI."""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import warnings
warnings.filterwarnings('ignore', message='.*quantize_per_tensor.*')
import torch.nn as nn

from .config import ModelConfig
from .model import WokModel
from .tokenizer import WokTokenizer, DEFAULT_SYSTEM, TOOL_SYSTEM
from .tools import parse_calls, run_tool


def find_tokenizer(ckpt_dir: str, explicit: str | None = None) -> str:
    candidates = [
        explicit,
        os.path.join(ckpt_dir, "tokenizer", "tokenizer.json"),
        os.path.join(ckpt_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), "tokenizer", "tokenizer.json"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Could not find tokenizer.json near {ckpt_dir}")


def load_model(ckpt_dir: str, device: str = "auto", quantize: bool = False,
               threads: int | None = None):
    if quantize or device == "cpu":
        torch.set_num_threads(threads or min(12, os.cpu_count() or 4))
    dev = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    model_path = ckpt_dir if ckpt_dir.endswith("model.pt") else os.path.join(ckpt_dir, "model.pt")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = WokModel(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    if quantize:
        if dev.type != "cpu":
            raise ValueError("--quantize is for CPU inference only")
        model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        print("[infer] int8 dynamic quantization enabled", flush=True)
    model.to(dev)
    tok = WokTokenizer(find_tokenizer(ckpt_dir))
    return model, tok, dev


def sample(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> int:
    logits = logits.float().reshape(-1)
    if temperature <= 0:
        return int(logits.argmax().item())
    logits = logits / temperature
    if top_k > 0 and top_k < logits.numel():
        vals, _ = torch.topk(logits, top_k)
        logits[logits < vals[-1]] = float("-inf")
    if 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum - probs >= top_p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf"))
        logits[sorted_idx] = sorted_logits
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1).item())


@torch.inference_mode()
def generate(
    model: WokModel,
    tok: WokTokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    stop_ids: tuple[int, ...] = (),
    stream_cb=None,
):
    dev = next(model.parameters()).device
    max_len = model.cfg.max_seq_len
    if len(prompt_ids) >= max_len:
        prompt_ids = prompt_ids[-(max_len - 1):]
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    cache = model.new_kv_cache(1, dev, next(model.parameters()).dtype)

    t0 = time.time()
    logits = model(ids, start_pos=0, kv_cache=cache)[:, -1, :]
    prefill_t = time.time() - t0
    generated: list[int] = []
    t1 = time.time()

    for pos in range(len(prompt_ids), len(prompt_ids) + max_new_tokens):
        nxt = sample(logits, temperature, top_p, top_k)
        if nxt in stop_ids:
            break
        generated.append(nxt)
        if stream_cb is not None:
            stream_cb(nxt, tok.decode([nxt]))
        if pos + 1 >= max_len:
            break
        logits = model(torch.tensor([[nxt]], dtype=torch.long, device=dev),
                       start_pos=pos, kv_cache=cache)[:, -1, :]

    decode_t = max(1e-6, time.time() - t1)
    stats = {
        "prefill_tok_s": round(len(prompt_ids) / max(1e-6, prefill_t), 1),
        "decode_tok_s": round(len(generated) / decode_t, 1),
        "new_tokens": len(generated),
    }
    return generated, stats


def _trim_history(tok, history: list[dict[str, str]], system: str, max_prompt: int) -> list[dict[str, str]]:
    """Drop oldest whole turns until the formatted prompt fits the context window."""
    h = list(history)
    while h and len(tok.encode(tok.format_chat(h, system=system), bos=True)) > max_prompt:
        # Drop the oldest user+assistant pair (or single oldest message).
        if len(h) >= 2 and h[0]["role"] == "user" and h[1]["role"] in ("assistant", "tool"):
            del h[:2]
        else:
            h.pop(0)
    return h


def chat_turn(model, tok, history: list[dict[str, str]], args, stream_cb=None):
    """Generate one assistant reply, optionally executing tool calls and continuing."""
    stop = (tok.im_end_id, tok.eos_id)
    system = args.system
    if getattr(args, "tools", False) and system == DEFAULT_SYSTEM:
        system = TOOL_SYSTEM
    max_prompt = model.cfg.max_seq_len - min(args.max_new_tokens, 512)
    total_stats = {"decode_tok_s": 0.0, "new_tokens": 0}
    for _ in range(getattr(args, "max_tool_rounds", 3)):
        if len(tok.encode(tok.format_chat(history, system=system), bos=True)) > max_prompt:
            history = _trim_history(tok, history, system, max_prompt)
        prompt = tok.format_chat(history, system=system)
        prompt_ids = tok.encode(prompt, bos=True)
        out, stats = generate(
            model, tok, prompt_ids, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
            stop_ids=stop, stream_cb=stream_cb,
        )
        total_stats["new_tokens"] += stats["new_tokens"]
        total_stats["decode_tok_s"] = stats["decode_tok_s"]
        answer = tok.decode(out)
        calls = parse_calls(answer) if getattr(args, "tools", False) else []
        if not calls:
            return answer, total_stats, history + [{"role": "assistant", "content": answer}]
        history = history + [{"role": "assistant", "content": answer}]
        for name, tool_args in calls:
            result = run_tool(name, tool_args)
            if stream_cb is not None:
                stream_cb(None, f"\n[tool: {name} -> {result}]\n")
            history.append({"role": "tool", "content": result})
    return "", total_stats, history


def interactive(ckpt_dir: str, args):
    model, tok, dev = load_model(ckpt_dir, device=args.device, quantize=args.quantize, threads=args.threads)
    print(f"[wok] {model.n_params():,} params on {dev} | /quit to exit", flush=True)
    history: list[dict[str, str]] = []

    def respond(user_text: str):
        nonlocal history
        if args.chat:
            history.append({"role": "user", "content": user_text})
        else:
            prompt = user_text
        sys.stdout.write("wok> ")
        sys.stdout.flush()

        def cb(_tid, piece):
            sys.stdout.write(piece)
            sys.stdout.flush()

        if args.chat:
            text, stats, history = chat_turn(model, tok, history, args, stream_cb=cb)
        else:
            out, stats = generate(
                model, tok, tok.encode(prompt, bos=True), max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                stop_ids=(tok.im_end_id, tok.eos_id), stream_cb=cb,
            )
            text = tok.decode(out)
        print(f"\n[{stats['decode_tok_s']} tok/s, {stats['new_tokens']} tokens]", flush=True)
        if args.chat and len(history) > 16:
            del history[:-16]

    if args.prompt:
        respond(args.prompt)
        return

    print("[wok] type a message:", flush=True)
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/clear":
            history.clear()
            continue
        respond(line)


def main():
    p = argparse.ArgumentParser(description="Run wok locally")
    p.add_argument("--ckpt", required=True, help="Checkpoint dir or model.pt path")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--quantize", action="store_true", default=True, help="int8 dynamic quantization for CPU speed (default on CPU)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--chat", action="store_true", help="Use the chat template (recommended after SFT)")
    p.add_argument("--tools", action="store_true", help="Enable local tool execution (calc, python, time, echo)")
    p.add_argument("--max-tool-rounds", type=int, default=3)
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--prompt", default=None, help="Single prompt instead of REPL")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    args = p.parse_args()
    interactive(args.ckpt, args)


if __name__ == "__main__":
    main()
