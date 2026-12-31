"""Byte-level BPE trained from scratch (no pretrained tokenizer / vocab)."""
from __future__ import annotations

import os
from typing import Iterable

import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>",
    "<|tool_call|>", "<|tool_end|>",
]

TOOL_TOKENS = ["<|tool_call|>", "<|tool_end|>"]

DEFAULT_SYSTEM = "You are a helpful assistant."
TOOL_SYSTEM = ("You are a helpful assistant with access to the following functions. Use them if required -\n"
               "{functions}")


def train_tokenizer(
    text_iter: Iterable[str],
    out_dir: str,
    vocab_size: int = 32000,
    max_examples: int = 30000,
) -> "WokTokenizer":
    """Train a BPE tokenizer from scratch on text_iter."""
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    from tokenizers import trainers
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )
    texts = list(text_iter)[:max_examples]
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(os.path.join(out_dir, "tokenizer.json"))
    return WokTokenizer(os.path.join(out_dir, "tokenizer.json"))


class WokTokenizer:
    """Small wrapper around our from-scratch tokenizer + chat template."""

    def __init__(self, path: str):
        self.path = path
        self.tok = Tokenizer.from_file(path)
        if hasattr(tokenizers, "CompiledTokenizer"):
            self.compiled = self.tok.compile()
        else:
            self.compiled = self.tok
        self._special = {t: self.compiled.token_to_id(t) for t in SPECIAL_TOKENS}
        for t in SPECIAL_TOKENS[:5]:
            assert self._special[t] is not None, f"Missing special token {t}"

    def _recompile(self):
        if hasattr(tokenizers, "CompiledTokenizer"):
            self.compiled = self.tok.compile()
        else:
            self.compiled = self.tok

    @property
    def vocab_size(self) -> int:
        return self.compiled.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._special["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self._special["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self._special["<|eos|>"]

    @property
    def im_start_id(self) -> int:
        return self._special["<|im_start|>"]

    @property
    def im_end_id(self) -> int:
        return self._special["<|im_end|>"]

    @property
    def tool_call_id(self) -> int:
        return self._special["<|tool_call|>"]

    @property
    def tool_end_id(self) -> int:
        return self._special["<|tool_end|>"]

    def ensure_tool_tokens(self) -> bool:
        """Add tool special tokens to an existing trained tokenizer; returns True if added."""
        from tokenizers import AddedToken
        missing = [t for t in TOOL_TOKENS if self._special.get(t) is None]
        if not missing:
            return False
        self.tok.add_special_tokens([AddedToken(t, special=True) for t in missing])
        self.tok.save(self.path)
        self._recompile()
        self._special = {t: self.compiled.token_to_id(t) for t in SPECIAL_TOKENS}
        for t in TOOL_TOKENS:
            assert self._special[t] is not None
        return True

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        _enc = self.compiled.encode(text, add_special_tokens=False)
        ids = _enc.ids if hasattr(_enc, "ids") else _enc
        if bos:
            ids = [self.bos_id] + ids
        if eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: list[str], bos: bool = False, eos: bool = False) -> list[list[int]]:
        out = self.compiled.encode_batch(texts, add_special_tokens=False)
        ids_list = [e.ids if hasattr(e, "ids") else e for e in out]
        if bos or eos:
            ids_list = [([self.bos_id] if bos else []) + ids + ([self.eos_id] if eos else [])
                        for ids in ids_list]
        return ids_list

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        return self.compiled.decode(ids, skip_special_tokens=skip_special)

    def chat_template(self, messages: list[dict]) -> str:
        """Format messages into chat template string."""
        parts = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(parts)

    def chat_labels(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """Tokenize chat messages, return (ids, labels) with -100 for prompt tokens."""
        ids: list[int] = []
        labels: list[int] = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            # Encode the role header as prompt (no loss)
            header = f"<|im_start|>{role}\n"
            header_ids = self.encode(header)
            ids.extend(header_ids)
            labels.extend([-100] * len(header_ids))
            # Encode content
            content_ids = self.encode(content)
            ids.extend(content_ids)
            if role == "assistant":
                labels.extend(content_ids)
            else:
                labels.extend([-100] * len(content_ids))
            # Encode end token
            end_ids = self.encode("<|im_end|>")
            ids.extend(end_ids)
            if role == "assistant":
                labels.extend(end_ids)
            else:
                labels.extend([-100] * len(end_ids))
            ids.append(self.eos_id) if False else None
        # Remove the None from the append hack
        ids = [x for x in ids if x is not None]
        labels = [x for x in labels if x is not None]
        return ids, labels
