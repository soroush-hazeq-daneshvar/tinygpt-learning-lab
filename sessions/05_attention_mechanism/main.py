"""Session 05 — Attention Mechanism

Run:
    python main.py
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    q, k, v: (B, H, T, d_k)
    returns: out (B, H, T, d_k), weights (B, H, T, T)
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape (batch, heads, sequence, channels)")
    if q.shape[:-1] != k.shape[:-1] or q.shape[:-1] != v.shape[:-1]:
        raise ValueError("q, k, and v must agree on batch, heads, and sequence length")
    if q.size(-1) != k.size(-1):
        raise ValueError("query and key dimensions must match")
    d_k = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    if causal:
        T = scores.size(-1)
        mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, causal: bool = True):
        super().__init__()
        if d_model <= 0 or n_head <= 0 or d_model % n_head != 0:
            raise ValueError("d_model must be positive and divisible by n_head")
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.causal = causal
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.size(-1) != self.n_head * self.d_k:
            raise ValueError("x must have shape (batch, sequence, d_model)")
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, d_k)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out, weights = scaled_dot_product_attention(q, k, v, causal=self.causal)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out)), weights


def demo_single_head() -> None:
    section("1. Single-head causal attention")
    torch.manual_seed(0)
    B, T, d = 1, 5, 8
    q = k = v = torch.randn(B, 1, T, d)
    out, w = scaled_dot_product_attention(q, k, v, causal=True)
    print("out shape:", tuple(out.shape))
    print("attention weights (head 0):\n", w[0, 0].detach().numpy().round(3))
    # Each row should sum to 1; upper triangle ~ 0
    print("row sums:", w[0, 0].sum(-1).tolist())


def demo_multi_head() -> None:
    section("2. Multi-head module")
    mha = MultiHeadAttention(d_model=32, n_head=4, causal=True)
    x = torch.randn(2, 10, 32)
    y, w = mha(x)
    print("input :", tuple(x.shape))
    print("output:", tuple(y.shape))
    print("weights:", tuple(w.shape), "  # (B, H, T, T)")


def demo_future_leak() -> None:
    section("3. Causal vs non-causal (future leak)")
    torch.manual_seed(1)
    B, H, T, d = 1, 1, 4, 8
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, H, T, d)
    v = torch.arange(T).float().view(1, 1, T, 1).expand(B, H, T, d)

    _, w_causal = scaled_dot_product_attention(q, k, v, causal=True)
    _, w_full = scaled_dot_product_attention(q, k, v, causal=False)

    print("causal w[0] (pos0 can only see itself):", w_causal[0, 0, 0].detach().round(decimals=3).tolist())
    print("full   w[0] (pos0 can see future):    ", w_full[0, 0, 0].detach().round(decimals=3).tolist())


if __name__ == "__main__":
    print("Session 05 — Attention Mechanism")
    demo_single_head()
    demo_multi_head()
    demo_future_leak()
    print("\nDone. Continue to Session 06.")
