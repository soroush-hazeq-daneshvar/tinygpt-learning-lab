"""Session 06 — Transformer Block

Run:
    python main.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing sibling-style demos without the shared lib yet
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm decoder block."""

    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BlockStack(nn.Module):
    def __init__(self, n_layer: int, d_model: int, n_head: int, block_size: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def demo_block() -> None:
    section("1. Single TransformerBlock shape check")
    blk = TransformerBlock(d_model=64, n_head=4, block_size=32)
    x = torch.randn(2, 16, 64)
    y = blk(x)
    print("in :", tuple(x.shape))
    print("out:", tuple(y.shape), "(same shape — residual stream)")
    print("params: attn", count(blk.attn), "| mlp", count(blk.mlp))


def demo_stack() -> None:
    section("2. Stack of 4 blocks")
    stack = BlockStack(n_layer=4, d_model=64, n_head=4, block_size=32)
    x = torch.randn(2, 16, 64)
    y = stack(x)
    print("out:", tuple(y.shape))
    print("total params:", count(stack))


def demo_residual_gradient() -> None:
    section("3. Residuals help gradient flow (toy)")
    torch.manual_seed(0)
    deep = BlockStack(n_layer=8, d_model=32, n_head=4, block_size=16)
    x = torch.randn(1, 8, 32, requires_grad=True)
    y = deep(x).sum()
    y.backward()
    print("grad norm at input:", x.grad.norm().item(), "(non-zero thanks to residuals)")


if __name__ == "__main__":
    print("Session 06 — Transformer Block")
    demo_block()
    demo_stack()
    demo_residual_gradient()
    print("\nDone. Continue to Session 07.")
