"""Shared training helpers: LR schedule, eval, checkpointing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer

from .config import MiniGPTConfig, TrainConfig
from .data import get_batch
from .model import MiniGPT


def seed_everything(seed: int) -> None:
    """Seed Python-independent PyTorch random sources used by training."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_torch_dtype(dtype: str) -> torch.dtype:
    values = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if dtype not in values:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return values[dtype]


def get_lr(it: int, cfg: TrainConfig) -> float:
    """Linear warmup then cosine decay to min_lr."""
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / max(1, cfg.warmup_iters)
    if it >= cfg.max_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    cfg: TrainConfig,
    block_size: int,
) -> Dict[str, float]:
    """Average cross-entropy over a few random batches for train and val."""
    previous_mode = model.training
    model.eval()
    out: Dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.batch_size, block_size, cfg.device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train(previous_mode)
    return out


def train_one_epoch(
    model: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    optimizer: Optimizer,
    cfg: TrainConfig,
    block_size: int,
    start_iter: int = 0,
    on_step: Optional[Callable[[int, float, float], None]] = None,
) -> Dict[str, Any]:
    """Run a fixed number of optimization steps (cfg.max_iters)."""
    model.train()
    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val = float("inf")

    for it in range(start_iter, cfg.max_iters):
        lr = get_lr(it, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, cfg.batch_size, block_size, cfg.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if it % cfg.log_interval == 0 or it == cfg.max_iters - 1:
            history["train_loss"].append((it, loss.item()))
            history["lr"].append((it, lr))
            print(f"iter {it:5d} | loss {loss.item():.4f} | lr {lr:.2e}")
            if on_step is not None:
                on_step(it, loss.item(), lr)

        if it % cfg.eval_interval == 0 or it == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg, block_size)
            history["val_loss"].append((it, losses["val"]))
            print(
                f"  eval  | train {losses['train']:.4f} | val {losses['val']:.4f}"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                history["best_val"] = best_val

    return history


def save_checkpoint(
    path: str | Path,
    model: MiniGPT,
    optimizer: Optional[Optimizer] = None,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    print(f"Saved checkpoint → {path}")


def load_checkpoint(
    path: str | Path,
    device: str = "cpu",
    optimizer: Optional[Optimizer] = None,
) -> MiniGPT:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = MiniGPTConfig.from_dict(ckpt["model_config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return model


def pick_device(preferred: str = "auto") -> str:
    """Choose cuda → mps → cpu unless an explicit device is given."""
    if preferred != "auto":
        if preferred == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if preferred == "mps" and not (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested but is not available")
        if preferred not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps")
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
