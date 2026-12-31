# wok — a from-scratch PyTorch chat + code model

[![GitHub](https://img.shields.io/badge/GitHub-v000000a%2Fwok-blue)](https://github.com/v000000a/wok)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

No pretrained weights, no pretrained tokenizer, no base model. Everything is trained from scratch in PyTorch on public datasets. Built to **train on a free Colab T4** and **run fast on a 12-core CPU** (int8 quantized, ~90 tok/s for the 100M model).

## Architecture

Decoder-only transformer with RMSNorm, RoPE, SwiGLU, grouped-query attention (GQA), tied embeddings, chunked cross-entropy, and a KV cache for inference.

| Preset | Params | Dim | Layers | Heads (KV) | Context |
|---|---|---|---|---|---|
| `tiny` | 4.4M | 128 | 2 | 4 (2) | 256 |
| `small` | 100M | 768 | 12 | 12 (4) | 2048 |
| `medium` | 215M | 1024 | 16 | 16 (4) | 2048 |

`small` is the sweet spot: good enough for chat + Python, and ~100 MB at int8 so CPU decoding stays fast.

## Data (public, no model-derived weights)

- Pretrain: `HuggingFaceFW/fineweb-edu` (55%) + `codeparrot/codeparrot-clean` (45%)
- SFT: `HuggingFaceTB/smoltalk`, `ise-uiuc/Magicoder-OSS-Instruct-75K`, `glaiveai/glaive-function-calling-v2` (tool calls), plus `data/tool_examples.jsonl` (local tool examples)
- Byte-level BPE tokenizer trained from scratch on those streams (32k vocab + 7 special chat/tool tokens)

### Tool calling

Tool turns use `<|tool_call|>{"name": "...", "arguments": {...}}<|tool_end|>` followed by a `tool` role response:

```
<|im_start|>system
... Available tools: calc, python, time, echo ...
<|im_end|>
<|im_start|>user
What is 17 * 23 + 9?
<|im_end|>
<|im_start|>assistant
<|tool_call|>{"name": "calc", "arguments": {"expression": "17 * 23 + 9"}}<|tool_end|>
<|im_end|>
<|im_start|>tool
400
<|im_end|>
<|im_start|>assistant
17 * 23 + 9 = 400.
<|im_end|>
```

Loss during SFT is applied to *every* assistant message (including tool calls), not just the final answer. At inference, `--tools` enables local execution of `calc` (AST-safe arithmetic), `python` (5s subprocess), `time`, and `echo`, then feeds the result back for another generation round (`--max-tool-rounds 3`).

## Local CPU requirements

```bash
python3 -m venv --system-site-packages /tmp/opencode/venv
/tmp/opencode/venv/bin/pip install tokenizers==0.23.3 datasets
```

## Colab workflow (T4)

Upload the code to `/content` using the `colab` CLI, then run:

```python
import sys, subprocess
sys.path.insert(0, "/content")
from scripts.colab_job import launch

# 1. Tokenizer + data shards (~1-2 GB per 1B tokens)
launch("prep", [sys.executable, "-m", "scripts.prepare_data",
                "--tokenizer-out", "/content/data/tokenizer",
                "--pretrain-out", "/content/data/pretrain",
                "--sft-out", "/content/data/sft",
                "--pretrain-tokens", "500_000_000",
                "--sft-samples", "60000"])
```

Monitor with `from scripts.colab_status import status; status()`.

```python
# 2. Pretrain (resumable; use --time-budget to save cleanly before a session ends)
launch("pretrain", [sys.executable, "-m", "wok.train",
                    "--config", "small",
                    "--data-dir", "/content/data/pretrain",
                    "--tokenizer", "/content/data/tokenizer/tokenizer.json",
                    "--out-dir", "/content/runs/pretrain",
                    "--batch-size", "4", "--grad-accum", "4",
                    "--lr", "3e-4", "--time-budget", "4800"])
```

T4 throughput for `small`: **~14–17k tokens/s** (fp16 + memory-efficient SDPA).
So 500M tokens ≈ 9 hours, spread over a few Colab sessions. Each `colab exec` resumes from `/content/runs/pretrain/latest`.

```python
# 3. Supervised chat/code tuning
launch("sft", [sys.executable, "-m", "wok.train",
               "--config", "/content/runs/pretrain/latest/model.pt",
               "--init-from", "/content/runs/pretrain/latest/model.pt",
               "--data-dir", "/content/data/sft",
               "--tokenizer", "/content/data/tokenizer/tokenizer.json",
               "--out-dir", "/content/runs/sft",
               "--batch-size", "4", "--grad-accum", "8",
               "--lr", "2e-5", "--max-steps", "1200"])
```

Download the final checkpoint + tokenizer to your machine:

```bash
colab download /content/runs/sft/latest/model.pt ./model.pt
colab download /content/runs/sft/latest/tokenizer/tokenizer.json ./tokenizer.json
```

## Run locally on CPU

```bash
python -m wok.infer --ckpt ./ckpt --quantize --chat
python -m wok.infer --ckpt ./ckpt --quantize --chat --tools   # enable tool calls
python -m wok.serve --ckpt ./ckpt --quantize --port 8000 --tools
```

`--quantize` applies int8 dynamic quantization to all linear layers: ~2.5× faster decoding on CPU with minimal quality loss. The chat UI is at `http://127.0.0.1:8000/` and there is an OpenAI-compatible endpoint at `/v1/chat/completions`.

Multithreading: `train.py` uses `torch.set_num_threads` + `DataLoader(num_workers)`; `infer.py` defaults to `min(12, cpu_count)` intra-op threads and `serve.py` uses `ThreadingHTTPServer` with serialized GPU/CPU generation.

## CLI (ollama-style)

```bash
wok list                       # show checkpoint info
wok pull                       # download latest checkpoint from Colab
wok chat                       # interactive chat (auto-finds ckpt)
wok chat "explain quicksort"   # single prompt then REPL
wok run "def fib(n):"          # one-shot generation
```

Defaults: `--chat --quantize --tools` (int8 CPU, tool calling enabled).

## Checkpoint backup (local + cloud)

Hourly sync (PID in `/tmp/opencode/sync_ckpt.log`) keeps the last 4 snapshots in `ckpt/snapshots/`. For cloud backup:

```bash
sudo pacman -S rclone
rclone config          # add a remote (e.g. Google Drive)
export RCLONE_REMOTE="gdrive:wok-ckpts"   # add to ~/.bashrc
```

Each hourly run then uploads the new snapshot to that remote. Without `RCLONE_REMOTE` set, backups stay local only.

## Evaluation

LLM-as-judge evaluation (uses a larger model to rate wok's outputs):

```bash
python scripts/eval_llm_judge.py --ckpt ckpt/model.pt --provider openai --api-key sk-... --n-prompts 10
python scripts/eval_gui.py                # GUI version (requires pywebview)
```

Supports OpenAI, Gemini, and OpenRouter as judge. Includes a clear warning that wok is a 100M-param model.

## Safety & Responsibility

wok is trained on public data with no content filters, refusal training, or RLHF censorship. It is uncensored by design — it answers what you ask.

> "With great power comes great responsibility."

**Disclaimer:** wok has no guardrails. If you tell it to run `sudo rm -rf /* --no-preserve-root`, it'll generate that command. If you tell it to delete `C:\Windows\System32`, it'll generate that too. The model does not refuse harmful requests. You are responsible for what you do with its output. Do not give it access to systems you don't own, and do not execute its suggestions without review.
You own the model and control its usage. No corporate policy is enforced on you, but you bear full responsibility for how it's used.

## Vector real-time layer (preview)

`wok/vector/` is the cross-platform real-time layer (audio + video + computer use) that will back **wok-realtime**. It runs on any Linux and Windows 10+.

Optional dependencies (install for full functionality):
```bash
pip install mss sounddevice                 # screen capture, audio
# Linux input control (Wayland-safe, relative deltas): pip install evdev
# Windows input control: built-in (ctypes/SendInput), no install needed
pip install pywebview                       # Skydive-style transparent HTML overlay (preferred)
pip install PyQt5                           # fallback overlay backend
```

Run a dry-run demo (synthetic model step, no model required):
```bash
python scripts/run_vector.py --dry-run            # demo (synthetic model step)
python scripts/run_vector.py --provider openai --api-key sk-...   # use ChatGPT
python scripts/run_vector.py --provider gemini --api-key AIza...  # use Gemini
```

Target OSes: any Linux (X11/Wayland via mss) and Windows 10+. macOS is not a target.
