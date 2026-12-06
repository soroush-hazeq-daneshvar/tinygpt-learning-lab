"""Central configuration dataclasses for MiniGPT training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class MiniGPTConfig:
    """Architecture hyperparameters for the from-scratch GPT."""

    vocab_size: int = 256          # default: byte / char level
    block_size: int = 128          # context length
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = True              # use bias in Linear / LayerNorm

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.n_layer <= 0:
            raise ValueError("n_layer must be positive")
        if self.n_head <= 0:
            raise ValueError("n_head must be positive")
        if self.n_embd <= 0:
            raise ValueError("n_embd must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MiniGPTConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TrainConfig:
    """Optimization and runtime settings."""

    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    max_iters: int = 2000
    warmup_iters: int = 100
    min_lr: float = 3e-5
    eval_interval: int = 200
    eval_iters: int = 50
    grad_clip: float = 1.0
    device: str = "cpu"            # "cpu" | "cuda" | "mps"
    dtype: str = "float32"         # "float32" | "bfloat16" | "float16"
    seed: int = 42
    out_dir: str = "checkpoints"
    log_interval: int = 50
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.max_iters <= 0:
            raise ValueError("max_iters must be positive")
        if self.warmup_iters < 0:
            raise ValueError("warmup_iters must be non-negative")
        if self.warmup_iters > self.max_iters:
            raise ValueError("warmup_iters must not exceed max_iters")
        if self.eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        if self.eval_iters <= 0:
            raise ValueError("eval_iters must be positive")
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be non-negative")
        if len(self.betas) != 2 or not all(0.0 <= beta < 1.0 for beta in self.betas):
            raise ValueError("betas must contain two values in [0, 1)")
        if self.min_lr < 0:
            raise ValueError("min_lr must be non-negative")
        if self.min_lr > self.learning_rate:
            raise ValueError("min_lr must not exceed learning_rate")
        if self.device not in {"cpu", "cuda", "mps", "auto"}:
            raise ValueError("device must be cpu, cuda, mps, or auto")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("dtype must be float32, bfloat16, or float16")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
