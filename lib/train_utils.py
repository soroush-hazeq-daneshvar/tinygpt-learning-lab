"""Shared training helpers: LR schedule, eval, checkpointing."""

from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer

from .config import MiniGPTConfig, TrainConfig
from .data import get_batch
from .model import MiniGPT


CHECKPOINT_FORMAT_VERSION = 1


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch random sources used by the tutorial demos."""
    random.seed(seed)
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
    try:
        out: Dict[str, float] = {}
        for split, data in (("train", train_data), ("val", val_data)):
            losses = torch.empty(cfg.eval_iters)
            for k in range(cfg.eval_iters):
                x, y = get_batch(data, cfg.batch_size, block_size, cfg.device)
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("evaluation model must return a loss when targets are given")
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        return out
    finally:
        model.train(previous_mode)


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
        if loss is None:
            raise RuntimeError("training model must return a loss when targets are given")
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {it}")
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
    training_state: Optional[dict[str, Any]] = None,
) -> None:
    """Save model weights and optional optimizer/resume state.

    The payload contains tensors and plain Python containers only.  It can
    therefore be loaded with PyTorch's safer ``weights_only=True`` mode.
    Checkpoints should still be treated as untrusted data until their source
    and contents have been reviewed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "extra": extra or {},
        "training_state": training_state or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    print(f"Saved checkpoint → {path}")


def _read_checkpoint(path: str | Path, device: str | torch.device) -> dict[str, Any]:
    """Read a tutorial checkpoint without allowing arbitrary code execution."""
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as exc:
        raise ValueError(
            f"Could not safely load checkpoint {path!s}. Load checkpoints only from "
            "trusted sources and ensure they use this project's tensor-only format."
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    required = {"model_config", "model_state"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"checkpoint is missing required fields: {sorted(missing)}")
    if not isinstance(payload["model_config"], dict):
        raise ValueError("checkpoint model_config must be a dictionary")
    if not isinstance(payload["model_state"], dict):
        raise ValueError("checkpoint model_state must be a dictionary")
    if not isinstance(payload.get("extra", {}), dict):
        raise ValueError("checkpoint extra must be a dictionary")
    if not isinstance(payload.get("training_state", {}), dict):
        raise ValueError("checkpoint training_state must be a dictionary")
    return payload


def checkpoint_metadata(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Return non-model checkpoint metadata using safe tensor-only loading."""
    payload = _read_checkpoint(path, device)
    return {
        "format_version": payload.get("format_version", 0),
        "extra": payload.get("extra", {}),
        "training_state": payload.get("training_state", {}),
    }


def _restore_payload(
    payload: dict[str, Any],
    model: MiniGPT,
    optimizer: Optional[Optimizer] = None,
) -> dict[str, Any]:
    saved_config = MiniGPTConfig.from_dict(payload["model_config"])
    if model.config != saved_config:
        raise ValueError(
            "checkpoint model configuration does not match the provided model; "
            "construct the model from the saved configuration instead"
        )
    model.load_state_dict(payload["model_state"])
    if optimizer is not None and "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    return {
        "format_version": payload.get("format_version", 0),
        "extra": payload.get("extra", {}),
        "training_state": payload.get("training_state", {}),
    }


def restore_checkpoint(
    path: str | Path,
    model: MiniGPT,
    optimizer: Optional[Optimizer] = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore weights and optional optimizer state into an existing model.

    This is the resume-training API: construct the model and optimizer first,
    call this function, then continue from ``training_state`` (for example its
    saved ``step``).  The configuration check prevents accidentally resuming
    into a different architecture.
    """
    payload = _read_checkpoint(path, device)
    model.to(device)
    return _restore_payload(payload, model, optimizer)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> MiniGPT:
    """Build and load a MiniGPT from a trusted tensor-only checkpoint.

    Use :func:`restore_checkpoint` to resume an optimizer: an optimizer is
    bound to the parameters of an already constructed model, so it cannot be
    correctly restored by this convenience constructor.
    """
    ckpt = _read_checkpoint(path, device)
    config = MiniGPTConfig.from_dict(ckpt["model_config"])
    model = MiniGPT(config).to(device)
    _restore_payload(ckpt, model)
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
