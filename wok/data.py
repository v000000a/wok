"""Streaming internet datasets -> packed token shards (multithreaded, resumable)."""
from __future__ import annotations

import gc
import json
import os
import random
import re
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# HF datasets can cache downloaded parquet files in memory; clear periodically.
try:
    import datasets as _hf_datasets
    _hf_datasets.disable_caching()
except Exception:
    _hf_datasets = None


def _clear_hf_cache() -> None:
    """Clear HF datasets internal caches to bound memory growth."""
    if _hf_datasets is None:
        return
    try:
        _hf_datasets.config.HF_DATASETS_CACHE
    except Exception:
        pass
    try:
        import shutil
        cache_root = os.path.expanduser("~/.cache/huggingface/datasets")
        if os.path.isdir(cache_root):
            for entry in os.listdir(cache_root):
                p = os.path.join(cache_root, entry)
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        os.remove(p)
                    except Exception:
                        pass
    except Exception:
        pass

# Memory safety: abort data prep if available RAM drops below this fraction.
# Prevents unbounded leaks from HF datasets / tokenizers from triggering OOM killer.
MAX_MEM_FRACTION = 0.55


def _check_memory(tag: str = "") -> None:
    """Periodic memory check; abort if we're approaching the OOM zone."""
    try:
        with open("/proc/meminfo") as f:
            info = {}
            for line in f:
                k, v = line.split(":")
                info[k.strip()] = int(v.split()[0])  # kB
        total = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        if total > 0 and avail / total < (1.0 - MAX_MEM_FRACTION):
            raise RuntimeError(
                f"[data] MEMORY CEILING: available {avail // 1024} MiB / "
                f"{total // 1024} MiB ({100 * avail / total:.0f}% free) "
                f"{tag}. Aborting before OOM kill."
            )
    except RuntimeError:
        raise
    except Exception:
        pass

# Public datasets (no pretrained model weights). Adjust weights/sources via --sources.
PRETRAIN_SOURCES: dict[str, dict] = {
    "fineweb_edu": {
        "load": {"path": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
        "field": "text", "weight": 0.55,
    },
    "codeparrot": {
        "load": {"path": "codeparrot/codeparrot-clean", "split": "train"},
        "field": "content", "weight": 0.30,
    },
    "starcoder": {
        "load": {"path": "bigcode/starcoderdata", "split": "train"},
        "field": "content", "weight": 0.25,
        "filter_lang": None,
    },
    "code_contests": {
        "load": {"path": "code_contests", "split": "train"},
        "field": "solutions", "weight": 0.05,
    },
    "wikipedia": {
        "load": {"path": "wikimedia/wikipedia", "name": "20231101.en", "split": "train"},
        "field": "text", "weight": 0.20,
    },
    "openwebmath": {
        "load": {"path": "open-web-math/open-web-math", "split": "train"},
        "field": "text", "weight": 0.15,
    },
    "gsm8k_pretrain": {
        "load": {"path": "openai/gsm8k", "name": "main", "split": "train"},
        "field": "question", "weight": 0.08,
    },
    "competition_math": {
        "load": {"path": "hendrycks/competition_math", "split": "train"},
        "field": "problem", "weight": 0.08,
    },
    "numina_math": {
        "load": {"path": "AI-MO/NuminaMath-CoT", "split": "train"},
        "field": "problem", "weight": 0.10,
    },
    "mathqa": {
        "load": {"path": "math_qa", "split": "train"},
        "field": "Problem", "weight": 0.08,
    },
    "aquarat": {
        "load": {"path": "deepmind/aqua_rat", "split": "train"},
        "field": "question", "weight": 0.05,
    },
    "apps": {
        "load": {"path": "codeparrot/apps", "split": "train"},
        "field": "question", "weight": 0.08,
    },
    "the_stack_v2_js": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/javascript", "split": "train"},
        "field": "content", "weight": 0.10,
    },
    "the_stack_v2_cpp": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/cpp", "split": "train"},
        "field": "content", "weight": 0.08,
    },
    "the_stack_v2_rust": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/rust", "split": "train"},
        "field": "content", "weight": 0.06,
    },
    "the_stack_v2_go": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/go", "split": "train"},
        "field": "content", "weight": 0.06,
    },
    "the_stack_v2_java": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/java", "split": "train"},
        "field": "content", "weight": 0.08,
    },
    "the_stack_v2_typescript": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/typescript", "split": "train"},
        "field": "content", "weight": 0.08,
    },
    "the_stack_v2": {
        "load": {"path": "bigcode/the-stack-v2-dedup", "data_dir": "data/python", "split": "train"},
        "field": "content", "weight": 0.15,
    },
}

SFT_SOURCES: dict[str, dict] = {
    "smoltalk": {
        "load": {"path": "HuggingFaceTB/smoltalk", "name": "all", "split": "train"},
        "field": "messages", "weight": 0.30,
    },
    "magicoder": {
        "load": {"path": "ise-uiuc/Magicoder-OSS-Instruct-75K", "split": "train"},
        "field": "problem", "weight": 0.30,
    },
    "glaive_tools": {
        "load": {"path": "glaiveai/glaive-function-calling-v2", "split": "train"},
        "field": "chat", "weight": 0.30,
    },
    "local_tools": {
        "load": None, "field": "messages", "weight": 0.10,
    },
    "mbpp": {
        "load": {"path": "mbpp", "split": "train"},
        "field": "code", "weight": 0.10,
    },
    "openhermes": {
        "load": {"path": "teknium/OpenHermes-2.5", "split": "train"},
        "field": "conversations", "weight": 0.25,
    },
    "metamath": {
        "load": {"path": "meta-math/MetaMathQA", "split": "train"},
        "field": "query", "weight": 0.15,
    },
    "gsm8k_sft": {
        "load": {"path": "openai/gsm8k", "name": "main", "split": "train"},
        "field": "question", "weight": 0.10,
    },
    "competition_math_sft": {
        "load": {"path": "hendrycks/competition_math", "split": "train"},
        "field": "problem", "weight": 0.10,
    },
    "numina_math_sft": {
        "load": {"path": "AI-MO/NuminaMath-CoT", "split": "train"},
        "field": "problem", "weight": 0.10,
    },
    "sharegpt": {
        "load": {"path": "anon8231489123/ShareGPT_Vicuna_unfiltered", "split": "train"},
        "field": "conversations", "weight": 0.20,
    },
    "ultrachat": {
        "load": {"path": "HuggingFaceH4/ultrachat_200k", "split": "train_sft"},
        "field": "messages", "weight": 0.20,
    },
    "mathqa_sft": {
        "load": {"path": "math_qa", "split": "train"},
        "field": "Problem", "weight": 0.08,
    },
    "aquarat_sft": {
        "load": {"path": "deepmind/aqua_rat", "split": "train"},
        "field": "question", "weight": 0.05,
    },
    "apps_sft": {
        "load": {"path": "codeparrot/apps", "split": "train"},
        "field": "question", "weight": 0.08,
    },
    "openmathinstruct": {
        "load": {"path": "nvidia/OpenMathInstruct-1", "split": "train_1M", "streaming": True},
        "field": "problem", "weight": 0.15,
    },
    "codealpaca": {
        "load": {"path": "sahil2801/CodeAlpaca-20k", "split": "train"},
        "field": "instruction", "weight": 0.10,
    },
    "openthoughts": {
        "load": {"path": "open-thoughts/OpenThoughts-114k", "split": "train"},
        "field": "conversations", "weight": 0.20,
    },
}

_TOOL_EXAMPLES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tool_examples.jsonl"
)


def _load_stream(spec: dict):
    if spec.get("load") is None:
        def local_lines():
            with open(_TOOL_EXAMPLES_PATH, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        return local_lines()
    from datasets import load_dataset
    try:
        return load_dataset(streaming=True, **spec["load"])
    except Exception as e:
        print(f"[data] WARNING: failed to load {spec['load'].get('path', '?')}: {e}", flush=True)
        print(f"[data] HINT: some datasets require HF authentication. Run: huggingface-cli login", flush=True)
        raise


def _weighted_streams(specs: list[dict], seed: int) -> Iterable[tuple[str, dict]]:
    """Yield (source_name, record) by sampling sources proportionally to weight."""
    rng = random.Random(seed)
    iters = []
    for s in specs:
        try:
            it = iter(_load_stream(s["cfg"]))
            iters.append((s["name"], it, s["cfg"]["weight"]))
        except Exception:
            print(f"[data] skipping source {s['name']} (failed to load)", flush=True)
    if not iters:
        raise RuntimeError("No data sources could be loaded. Check HF authentication.")
    weights = [s[2] for s in iters]
    names = [s[0] for s in iters]
    streams = [s[1] for s in iters]
    while True:
        idx = rng.choices(range(len(streams)), weights=weights, k=1)[0]
        try:
            rec = next(streams[idx])
        except StopIteration:
            # Re-open exhausted stream once (rare with streaming datasets).
            streams[idx] = iter(_load_stream(specs[idx]["cfg"]))
            try:
                rec = next(streams[idx])
            except StopIteration:
                continue
        except Exception as e:
            print(f"[data] warning: source {names[idx]} failed: {e}")
            continue
        yield names[idx], rec


def _resolve_sources(names: list[str], table: dict[str, dict]) -> list[dict]:
    out = []
    for name in names:
        if name not in table:
            raise ValueError(f"Unknown source '{name}'. Available: {list(table)}")
        out.append({"name": name, "cfg": dict(table[name])})
    return out


def _text_from_record(rec: dict, source: str) -> str | None:
    if source in PRETRAIN_SOURCES:
        val = rec.get(PRETRAIN_SOURCES[source]["field"])
    elif source in SFT_SOURCES:
        val = rec.get(SFT_SOURCES[source]["field"])
    else:
        val = rec.get("text")
    if isinstance(val, list):
        val = "\n".join(str(v) for v in val if v)
    return val.strip() if isinstance(val, str) and val.strip() else None


def iter_token_batches(
    source_names: list[str],
    tok,
    seed: int = 42,
    batch_size: int = 512,
    max_docs: int | None = None,
    sft: bool = False,
) -> Iterable[tuple[str, str]]:
    """Yield (source_name, text) batches from weighted streaming sources."""
    table = SFT_SOURCES if sft else PRETRAIN_SOURCES
    specs = _resolve_sources(source_names, table)
    buf: list[tuple[str, str]] = []
    docs = 0
    for name, rec in _weighted_streams(specs, seed):
        if sft:
            text = _messages_to_text(name, rec)
        else:
            text = _text_from_record(rec, name)
        if text:
            buf.append((name, text))
            docs += 1
        if len(buf) >= batch_size:
            yield buf
            buf = []
        if max_docs is not None and docs >= max_docs:
            break
    if buf:
        yield buf


def _messages_to_text(source: str, rec: dict) -> str | None:
    """Normalize SFT records into a single chat transcript string (for tokenizer training)."""
    msgs = _record_to_messages(source, rec)
    if msgs:
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
    return None


def _glaive_to_messages(chat: str, system_text: str = "", max_rounds: int = 2) -> list[dict[str, str]] | None:
    """Convert glaive-function-calling-v2 chat text to our tool-call chat format."""
    import ast as _ast
    from .tokenizer import TOOL_SYSTEM

    # Split into role-tagged segments.
    pattern = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE): ")
    parts = pattern.split(chat)
    turns: list[tuple[str, str]] = []
    for i in range(1, len(parts) - 1, 2):
        role = parts[i].lower()
        content = parts[i + 1].replace("<|endoftext|>", "").strip()
        if role == "function response":
            turns.append(("tool", content))
        else:
            turns.append((role, content))

    out: list[dict[str, str]] = []
    calls, responses = 0, 0
    for role, content in turns:
        if role == "assistant" and "<functioncall>" in content:
            raw = content.split("<functioncall>", 1)[1].strip().rstrip("<|endoftext|>").strip()
            try:
                obj = _ast.literal_eval(raw)  # glaive uses Python dict literals with single quotes
                if not isinstance(obj, dict) or "name" not in obj:
                    return None
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = _ast.literal_eval(args)
                call = {"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}}
                content = "<|tool_call|>" + json.dumps(call, ensure_ascii=False) + "<|tool_end|>"
            except Exception:
                return None
            calls += 1
        if role == "tool":
            responses += 1
        if content:
            out.append({"role": role, "content": content})
    if calls == 0 or responses < calls or out[-1]["role"] != "assistant" or "<|tool_call|>" in out[-1]["content"]:
        return None
    if calls > max_rounds:
        return None
    # Require clean user/assistant/tool alternation ending with a final answer.
    if out[0]["role"] != "user":
        return None
    funcs = system_text.replace("SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -", "").strip()
    system = TOOL_SYSTEM
    if funcs:
        system += "\n\nAvailable functions:\n" + funcs[:1800]
    return [{"role": "system", "content": system}] + out


def _record_to_messages(source: str, rec: dict) -> list[dict[str, str]] | None:
    """Return full chat messages for a record, or None if unusable."""
    if source == "glaive_tools":
        return _glaive_to_messages(rec.get("chat", ""), rec.get("system", ""))
    if source == "local_tools":
        msgs = rec.get("messages")
        if isinstance(msgs, list) and msgs and all(isinstance(m, dict) and "role" in m and "content" in m for m in msgs):
            return msgs
        return None
    if source == "magicoder":
        problem = rec.get("problem", "").strip()
        solution = rec.get("solution", "").strip()
        if not problem or not solution:
            return None
        return [{"role": "user", "content": problem}, {"role": "assistant", "content": solution}]
    if source == "openhermes":
        convs = rec.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None
        msgs = []
        for c in convs:
            role = "user" if c.get("from") in ("human", "user") else "assistant"
            val = c.get("value", "").strip()
            if val:
                msgs.append({"role": role, "content": val})
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            return None
        return msgs
    if source == "metamath":
        q = rec.get("query", "").strip()
        a = rec.get("response", "").strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if source == "codealpaca":
        instr = rec.get("instruction", "").strip()
        output = rec.get("output", "").strip()
        if not instr or not output:
            return None
        inp = rec.get("input", "").strip()
        user = f"{instr}\n\n{inp}" if inp else instr
        return [{"role": "user", "content": user}, {"role": "assistant", "content": output}]
    if source in ("gsm8k_sft",):
        q = rec.get("question", "").strip()
        a = rec.get("answer", "").strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if source in ("competition_math_sft",):
        problem = rec.get("problem", "").strip()
        solution = rec.get("solution", "").strip()
        if not problem or not solution:
            return None
        return [{"role": "user", "content": problem}, {"role": "assistant", "content": solution}]
    if source in ("numina_math_sft",):
        problem = rec.get("problem", "").strip()
        solution = rec.get("solution", "").strip()
        if not problem or not solution:
            return None
        return [{"role": "user", "content": problem}, {"role": "assistant", "content": solution}]
    if source == "sharegpt":
        convs = rec.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None
        msgs = []
        for c in convs:
            role = "user" if c.get("from") in ("human", "user") else "assistant"
            val = c.get("value", "").strip()
            if val:
                msgs.append({"role": role, "content": val})
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            return None
        return msgs
    if source == "ultrachat":
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return None
        out = []
        for m in msgs:
            role = m.get("role", "")
            content = m.get("content", "").strip()
            if role in ("user", "assistant") and content:
                out.append({"role": role, "content": content})
        if len(out) < 2 or out[0]["role"] != "user":
            return None
        return out
    if source in ("gsm8k_sft",):
        q = rec.get("question", "").strip()
        a = rec.get("answer", "").strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if source in ("mathqa_sft", "aquarat_sft"):
        q = rec.get("Problem", rec.get("question", "")).strip()
        a = rec.get("Rationale", rec.get("answer", "")).strip()
        if not q or not a:
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if source in ("apps_sft",):
        q = rec.get("question", "").strip()
        sols = rec.get("solutions", [])
        if not q or not sols:
            return None
        sol = sols[0] if isinstance(sols, list) else str(sols)
        if not sol.strip():
            return None
        return [{"role": "user", "content": q}, {"role": "assistant", "content": sol.strip()}]
    if source in ("openmathinstruct",):
        problem = rec.get("problem", "").strip()
        solution = rec.get("generated_solution", rec.get("solution", "")).strip()
        if not problem or not solution:
            return None
        return [{"role": "user", "content": problem}, {"role": "assistant", "content": solution}]
    if source == "openthoughts":
        convs = rec.get("conversations")
        if not isinstance(convs, list) or len(convs) < 2:
            return None
        msgs = []
        for c in convs:
            role = "user" if c.get("from") in ("human", "user") else "assistant"
            val = c.get("value", "").strip()
            if val:
                msgs.append({"role": role, "content": val})
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            return None
        return msgs
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        user = next((m["content"].strip() for m in msgs if m.get("role") == "user" and m.get("content")), None)
        asst = next((m["content"].strip() for m in msgs if m.get("role") == "assistant" and m.get("content")), None)
        if user and asst:
            return [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]
    return None


def _write_shard(out_dir: str, idx: int, tokens: np.ndarray, dtype: np.dtype, meta: dict) -> dict:
    fname = f"shard_{idx:05d}.bin"
    tokens.astype(dtype).tofile(os.path.join(out_dir, fname))
    return {"file": fname, "tokens": int(tokens.size)}


def build_pretrain_shards(
    tok,
    out_dir: str,
    source_names: list[str],
    shard_tokens: int = 20_000_000,
    max_tokens: int | None = None,
    seed: int = 42,
    val_tokens: int = 1_000_000,
    max_docs: int | None = None,
) -> dict:
    """Stream, tokenize (Rust threads), pack with BOS/EOS, write resumable memmap shards."""
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "val"), exist_ok=True)
    dtype = np.dtype(np.uint16 if tok.vocab_size <= 65535 else np.int32)
    batch_size = 512
    buf: list[int] = []
    shards: list[dict] = []
    val_shards: list[dict] = []
    written = 0
    shard_idx = 0
    val_started = False
    val_written = 0
    target_val_shards = max(1, int(np.ceil(val_tokens / shard_tokens)))
    meta_path = os.path.join(out_dir, "meta.json")

    # Resume from existing complete shards if present.
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            old = json.load(f)
        if old.get("kind") == "pretrain" and old.get("dtype") == dtype.name:
            shards = [s for s in old["shards"] if os.path.isfile(os.path.join(out_dir, s["file"]))]
            val_shards = [s for s in old["val_shards"]
                          if os.path.isfile(os.path.join(out_dir, "val", s["file"]))]
            written = sum(s["tokens"] for s in shards)
            val_written = sum(s["tokens"] for s in val_shards)
            shard_idx = len(shards)
            val_started = val_written >= val_tokens or written >= val_tokens * 4
            print(f"[data] resuming pretrain shards: {written:,} train / {val_written:,} val tokens", flush=True)

    def save_meta():
        meta = {"kind": "pretrain", "dtype": dtype.name, "shards": shards,
                "val_shards": val_shards, "total_tokens": written,
                "val_tokens": val_written, "vocab_size": tok.vocab_size}
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, meta_path)
        return meta

    def flush():
        nonlocal buf, shards, val_shards, shard_idx, written, val_written, val_started
        if not buf:
            return
        arr = np.asarray(buf, dtype=dtype)
        buf = []
        if val_started and len(val_shards) < target_val_shards:
            val_shards.append(_write_shard(os.path.join(out_dir, "val"), len(val_shards), arr, dtype, {}))
            val_written += arr.size
        else:
            shards.append(_write_shard(out_dir, shard_idx, arr, dtype, {}))
            shard_idx += 1
            written += arr.size
        if written >= val_tokens * 4 and not val_started:
            val_started = True
        save_meta()
        print(f"[data] pretrain shards: {written:,} train / {val_written:,} val tokens", flush=True)

    for batch in iter_token_batches(source_names, tok, seed=seed, batch_size=batch_size, max_docs=max_docs):
        texts = [t for _, t in batch]
        for ids in tok.encode_batch(texts, bos=True, eos=True):
            buf.extend(ids)
            if len(buf) >= shard_tokens:
                flush()
            if max_tokens is not None and written + len(buf) >= max_tokens:
                flush()
                return save_meta()
    flush()
    return save_meta()


def build_sft_shards(
    tok,
    out_dir: str,
    source_names: list[str],
    seq_len: int,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict:
    """Build masked SFT shards. Negative int32 values encode prompt (label=-100) tokens.

    Processes sources SEQUENTIALLY (one at a time) instead of interleaved, so only
    one HF streaming dataset is active at a time. HF cache is cleared between sources,
    keeping memory bounded regardless of how many sources we process. Writes tokens
    incrementally to disk (append mode, resumable) — never accumulates all samples in RAM.
    """
    os.makedirs(out_dir, exist_ok=True)
    token_path = os.path.join(out_dir, "sft_tokens.bin")
    offsets_path = os.path.join(out_dir, "sft_offsets.bin")
    progress_path = os.path.join(out_dir, ".progress")

    # Resume: if we have partial output, skip already-written samples.
    start_count = 0
    start_tokens = 0
    if os.path.exists(offsets_path):
        existing = np.memmap(offsets_path, dtype=np.int64, mode="r")
        start_count = len(existing) - 1
        start_tokens = int(existing[-1]) if len(existing) > 0 else 0
        del existing

    offsets: list[int] = [0]
    count = start_count
    total_tokens = start_tokens
    table = SFT_SOURCES
    specs = _resolve_sources(source_names, table)

    # Distribute max_samples across sources by weight.
    total_weight = sum(s["cfg"]["weight"] for s in specs)
    per_source_budget = {}
    if max_samples is not None and total_weight > 0:
        for s in specs:
            per_source_budget[s["name"]] = max(1, int(max_samples * s["cfg"]["weight"] / total_weight))

    mode = "ab" if start_count > 0 else "wb"
    token_f = open(token_path, mode)

    try:
        for spec in specs:
            source_name = spec["name"]
            cfg = spec["cfg"]
            budget = per_source_budget.get(source_name, max_samples or 1000000)

            print(f"[data] SFT source: {source_name} (budget ~{budget} samples)", flush=True)

            it = iter(_load_stream(cfg))
            source_count = 0
            source_reads = 0
            max_source_reads = budget * 40

            while source_count < budget:
                try:
                    rec = next(it)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"[data] warning: {source_name} failed: {e}", flush=True)
                    break
                source_reads += 1
                if source_reads > max_source_reads:
                    print(f"[data] warning: hit max_reads for {source_name}", flush=True)
                    break

                messages = _record_to_messages(source_name, rec)
                if not messages:
                    continue
                ids, labels = tok.chat_labels(messages)
                ids.append(tok.eos_id)
                labels.append(tok.eos_id)
                if len(ids) > seq_len or sum(1 for l in labels if l != -100) < 2:
                    continue
                # Skip already-written samples on resume.
                if count < start_count:
                    count += 1
                    source_count += 1
                    continue
                # Encode and write immediately — never accumulate all samples in RAM.
                encoded = [-(tid + 1) if lab == -100 else tid for tid, lab in zip(ids, labels)]
                arr = np.asarray(encoded, dtype=np.int32)
                arr.tofile(token_f)
                total_tokens += len(encoded)
                offsets.append(total_tokens)
                count += 1
                source_count += 1

                # Periodic memory safety: GC every 100 reads, HF cache clear + ceiling every 1000.
                if source_reads % 100 == 0:
                    gc.collect()
                if source_reads % 1000 == 0:
                    _clear_hf_cache()
                    _check_memory(f"({source_name} sample {source_count})")

            # Clear HF cache between sources to bound memory growth.
            _clear_hf_cache()
            gc.collect()
            print(f"[data] {source_name}: {source_count} samples written", flush=True)

            if max_samples is not None and count >= max_samples:
                break
    finally:
        token_f.close()

    np.asarray(offsets, dtype=np.int64).tofile(offsets_path)
    meta = {"kind": "sft", "seq_len": seq_len, "n_samples": count,
            "tokens": total_tokens, "vocab_size": tok.vocab_size, "pad_id": tok.pad_id}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    # Cleanup progress file on success.
    if os.path.exists(progress_path):
        os.remove(progress_path)
    return meta


class PackedDataset(Dataset):
    """Memory-mapped packed pretraining corpus; no padding, zero-copy workers."""

    def __init__(self, data_dir: str, seq_len: int, split: str = "train"):
        with open(os.path.join(data_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.dtype = np.dtype(self.meta["dtype"])
        self.seq_len = seq_len
        sub = "val" if split == "val" else ""
        listing = self.meta["val_shards"] if split == "val" else self.meta["shards"]
        self.paths = [os.path.join(data_dir, sub, s["file"]) for s in listing]
        self.shard_lens = [s["tokens"] for s in listing]
        self.n_per_shard = [n // (seq_len + 1) for n in self.shard_lens]
        self.cum = np.cumsum([0] + self.n_per_shard)
        self.length = int(self.cum[-1])
        assert self.length > 0, f"No samples in {data_dir} ({split}) for seq_len={seq_len}"
        self._mmaps: list[np.memmap] | None = None
        self._pid: int | None = None

    def _ensure(self):
        pid = os.getpid()
        if self._pid != pid or self._mmaps is None:
            self._mmaps = [np.memmap(p, dtype=self.dtype, mode="r") for p in self.paths]
            self._pid = pid

    def __len__(self):
        return self.length

    def __getitem__(self, i: int):
        self._ensure()
        shard = int(np.searchsorted(self.cum, i, side="right") - 1)
        local = i - self.cum[shard]
        start = local * (self.seq_len + 1)
        chunk = self._mmaps[shard][start : start + self.seq_len + 1].astype(np.int64)
        x = torch.from_numpy(chunk[: self.seq_len].copy())
        y = torch.from_numpy(chunk[1 : self.seq_len + 1].copy())
        return x, y


class SFTDataset(Dataset):
    """Memory-mapped SFT samples with prompt-token loss masking."""

    def __init__(self, data_dir: str):
        self._dir = data_dir
        with open(os.path.join(data_dir, "meta.json")) as f:
            self.meta = json.load(f)
        assert self.meta["kind"] == "sft"
        self.seq_len = self.meta["seq_len"]
        self.length = self.meta["n_samples"]
        self._data = None
        self._offs = None
        self._pid = None

    def _ensure(self):
        pid = os.getpid()
        if self._pid != pid or self._data is None:
            self._data = np.memmap(os.path.join(self._dir, "sft_tokens.bin"), dtype=np.int32, mode="r")
            self._offs = np.memmap(os.path.join(self._dir, "sft_offsets.bin"), dtype=np.int64, mode="r")
            self._pid = pid

    def __len__(self):
        return self.length

    def __getitem__(self, i: int):
        self._ensure()
        raw = self._data[self._offs[i] : self._offs[i + 1]].astype(np.int64)
        x = np.where(raw < 0, -raw - 1, raw)
        labels = np.where(raw < 0, -100, raw)
        return torch.from_numpy(x.copy()), torch.from_numpy(labels.copy())


class _BucketBatchSampler(torch.utils.data.Sampler):
    """Group variable-length SFT samples into low-padding batches."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 42, mega: int = 64):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega = mega * batch_size

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        idx = torch.randperm(len(self.lengths), generator=g).tolist()
        batches = []
        for start in range(0, len(idx), self.mega):
            chunk = sorted(idx[start : start + self.mega], key=lambda j: self.lengths[j])
            for k in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                batches.append(chunk[k : k + self.batch_size])
        rng = random.Random(self.seed)
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.lengths) // self.batch_size


def make_loader(data_dir: str, seq_len: int, batch_size: int, num_workers: int,
                split: str = "train", seed: int = 42, pin_memory: bool = False) -> tuple[DataLoader, Dataset]:
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    kind = meta["kind"]
    if kind == "sft":
        ds = SFTDataset(data_dir)
        pad_id = meta["pad_id"]
        offs = np.memmap(os.path.join(data_dir, "sft_offsets.bin"), dtype=np.int64, mode="r")
        lengths = (offs[1:] - offs[:-1]).tolist()

        def collate(batch):
            m = max(len(x) for x, _ in batch)
            xs = torch.full((len(batch), m), pad_id, dtype=torch.long)
            ys = torch.full((len(batch), m), -100, dtype=torch.long)
            for i, (x, y) in enumerate(batch):
                xs[i, : len(x)] = x
                ys[i, : len(y)] = y
            return xs, ys

        loader = DataLoader(
            ds, batch_sampler=_BucketBatchSampler(lengths, batch_size, seed),
            collate_fn=collate, num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory,
            worker_init_fn=lambda _: np.random.seed(seed),
        )
        return loader, ds

    ds = PackedDataset(data_dir, seq_len, split=split)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        generator=g, worker_init_fn=lambda _: np.random.seed(seed),
    )
    return loader, ds
