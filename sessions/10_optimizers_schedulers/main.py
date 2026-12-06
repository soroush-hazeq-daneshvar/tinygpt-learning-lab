"""Session 10 — Optimizers & Schedulers

Run from repo root:
    python sessions/10_optimizers_schedulers/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig, TrainConfig
from lib.model import MiniGPT
from lib.train_utils import get_lr


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def configure_optimizers(model: nn.Module, weight_decay: float, lr: float, betas=(0.9, 0.95)):
    """AdamW with decay on 2D mats only (Karpathy-style)."""
    decay, no_decay = set(), set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.add(name)
        else:
            no_decay.add(name)

    param_dict = {n: p for n, p in model.named_parameters() if p.requires_grad}
    groups = [
        {"params": [param_dict[n] for n in sorted(decay)], "weight_decay": weight_decay},
        {"params": [param_dict[n] for n in sorted(no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr, betas=betas)
    return opt, decay, no_decay


def demo_lr_schedule() -> None:
    section("1. Warmup + cosine LR curve")
    cfg = TrainConfig(
        learning_rate=3e-4,
        min_lr=3e-5,
        max_iters=1000,
        warmup_iters=100,
    )
    checkpoints = [0, 50, 100, 250, 500, 750, 999]
    for it in checkpoints:
        print(f"iter {it:4d} → lr {get_lr(it, cfg):.6e}")


def demo_param_groups() -> None:
    section("2. Decay vs no-decay parameter groups")
    model = MiniGPT(MiniGPTConfig(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_embd=64))
    opt, decay, no_decay = configure_optimizers(model, weight_decay=0.1, lr=3e-4)
    print(f"decay tensors: {len(decay)} | no_decay: {len(no_decay)}")
    print("sample decay:", list(sorted(decay))[:5])
    print("sample no_decay:", list(sorted(no_decay))[:5])
    print("param groups:", len(opt.param_groups),
          "| wd=", [g["weight_decay"] for g in opt.param_groups])


def demo_clipping() -> None:
    section("3. Gradient clipping effect")
    model = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    y = torch.randn(4, 16)
    loss = ((model(x) - y) ** 2).mean() * 1000  # large loss → large grads
    loss.backward()
    # Measure raw norm without modifying grads
    pre = torch.sqrt(sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None))
    clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    print(f"grad norm before clip: {pre:.2f}")
    print(f"grad norm after max_norm=1.0: {clipped:.2f}")


def demo_short_train() -> None:
    section("4. MiniGPT few steps with scheduled LR")
    torch.manual_seed(0)
    device = "cpu"
    cfg_m = MiniGPTConfig(vocab_size=50, block_size=16, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    cfg_t = TrainConfig(learning_rate=1e-2, min_lr=1e-3, max_iters=60, warmup_iters=10, device=device)
    model = MiniGPT(cfg_m).to(device)
    opt, _, _ = configure_optimizers(model, 0.1, cfg_t.learning_rate)

    data = torch.randint(0, 50, (2000,), dtype=torch.long)
    for it in range(cfg_t.max_iters):
        lr = get_lr(it, cfg_t)
        for pg in opt.param_groups:
            pg["lr"] = lr
        i = torch.randint(0, len(data) - 17, (8,))
        x = torch.stack([data[j : j + 16] for j in i])
        y = torch.stack([data[j + 1 : j + 17] for j in i])
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 15 == 0:
            print(f"iter {it:3d} | loss {loss.item():.4f} | lr {lr:.2e}")


if __name__ == "__main__":
    print("Session 10 — Optimizers & Schedulers")
    demo_lr_schedule()
    demo_param_groups()
    demo_clipping()
    demo_short_train()
    print("\nDone. Continue to Session 11.")
