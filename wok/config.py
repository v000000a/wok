"""Model and training configurations, plus presets for CPU and Colab T4."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0

    def validate(self) -> None:
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.hidden_dim > 0 and self.max_seq_len > 0 and self.vocab_size > 0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def n_params(self) -> int:
        """Approximate parameter count (excluding buffers)."""
        head_dim = self.head_dim
        qkv = self.dim * (self.dim + 2 * self.n_kv_heads * head_dim)
        out = self.dim * self.dim
        ffn = 3 * self.dim * self.hidden_dim
        norms = 2 * self.dim
        per_layer = qkv + out + ffn + norms
        emb = self.vocab_size * self.dim
        head = 0 if self.tie_embeddings else self.vocab_size * self.dim
        return self.n_layers * per_layer + emb + head + self.dim

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


PRESETS: dict[str, ModelConfig] = {
    # Tiny: CPU smoke test / unit tests (a few seconds per step on 12 threads).
    "tiny": ModelConfig(
        dim=128, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=256,
        max_seq_len=256, vocab_size=32000,
    ),
    # Small: ~100M params. Realistic from-scratch target on a free Colab T4.
    "small": ModelConfig(
        dim=768, n_layers=12, n_heads=12, n_kv_heads=4, hidden_dim=2048,
        max_seq_len=2048, vocab_size=32000,
    ),
    # Medium: ~215M params. Needs more Colab sessions / GPU memory care.
    "medium": ModelConfig(
        dim=1024, n_layers=16, n_heads=16, n_kv_heads=4, hidden_dim=2816,
        max_seq_len=2048, vocab_size=32000,
    ),
}


def get_model_config(spec: str, vocab_size: int | None = None) -> ModelConfig:
    """Resolve a preset name or path to a config JSON file."""
    if os.path.isfile(spec):
        cfg = ModelConfig.load(spec)
    elif spec in PRESETS:
        cfg = replace(PRESETS[spec])
    else:
        raise ValueError(f"Unknown config '{spec}'. Choose from {list(PRESETS)} or pass a JSON path.")
    if vocab_size is not None:
        cfg.vocab_size = vocab_size
    cfg.validate()
    return cfg
