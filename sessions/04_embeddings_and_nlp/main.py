"""Session 04 — Embeddings & NLP Basics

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


def sinusoidal_positions(T: int, d_model: int) -> torch.Tensor:
    """Classic Transformer sinusoidal positional encoding. Returns (T, d)."""
    if T <= 0 or d_model <= 0:
        raise ValueError("T and d_model must be positive")
    pe = torch.zeros(T, d_model)
    position = torch.arange(0, T, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div)
    # Odd widths have one more sine than cosine column.
    pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
    return pe


class EmbeddingStack(nn.Module):
    """Token + learned position embeddings (GPT style)."""

    def __init__(self, vocab_size: int, block_size: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.block_size = block_size

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.ndim != 2 or idx.dtype != torch.long:
            raise ValueError("idx must be a 2-D torch.long token tensor")
        _, T = idx.shape
        if T == 0 or T > self.block_size:
            raise ValueError("sequence length must be between 1 and block_size")
        pos = torch.arange(T, device=idx.device)
        return self.drop(self.wte(idx) + self.wpe(pos))


def demo_token_embedding() -> None:
    section("1. Token embedding lookup")
    vocab, d = 50, 16
    emb = nn.Embedding(vocab, d)
    ids = torch.tensor([[1, 5, 5, 9]])  # batch of 1, length 4
    out = emb(ids)
    print("ids:", ids.tolist())
    print("embedded shape:", tuple(out.shape))
    print("same id → same vector:", torch.allclose(out[0, 1], out[0, 2]))


def demo_positions() -> None:
    section("2. Learned vs sinusoidal positions")
    T, d = 8, 16
    learned = nn.Embedding(T, d)
    sin = sinusoidal_positions(T, d)

    pos = torch.arange(T)
    print("learned pe shape:", tuple(learned(pos).shape))
    print("sinusoidal pe shape:", tuple(sin.shape))
    # Nearby positions in sinusoidal space are smoothly related
    diff_01 = (sin[0] - sin[1]).norm().item()
    diff_07 = (sin[0] - sin[7]).norm().item()
    print(f"sin |p0-p1|={diff_01:.3f}  |p0-p7|={diff_07:.3f}  (farther → larger)")


def demo_embedding_stack() -> None:
    section("3. Full embedding stack + tiny train step")
    torch.manual_seed(0)
    vocab, block, d = 32, 16, 32
    stack = EmbeddingStack(vocab, block, d)
    head = nn.Linear(d, vocab)

    # Fake next-token batch
    x = torch.randint(0, vocab, (4, block))
    y = torch.randint(0, vocab, (4, block))

    opt = torch.optim.AdamW(list(stack.parameters()) + list(head.parameters()), lr=1e-2)
    for step in range(50):
        h = stack(x)
        logits = head(h)
        loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"step {step:3d} | loss {loss.item():.4f}")

    print("output hidden shape:", tuple(h.shape))


def demo_similarity() -> None:
    section("4. Cosine similarity between embeddings")
    emb = nn.Embedding(10, 8)
    # Force two rows to be close
    with torch.no_grad():
        emb.weight[1] = emb.weight[0] + 0.01
        emb.weight[2] = torch.randn(8)

    def cos(i, j):
        a, b = emb.weight[i], emb.weight[j]
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

    print(f"cos(0,1)≈{cos(0,1):.3f} (near)  cos(0,2)≈{cos(0,2):.3f} (random)")


if __name__ == "__main__":
    print("Session 04 — Embeddings & NLP Basics")
    demo_token_embedding()
    demo_positions()
    demo_embedding_stack()
    demo_similarity()
    print("\nDone. Continue to Session 05.")
