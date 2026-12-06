"""Session 02 — Neural Networks with nn.Module

Run:
    python main.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class TinyMLP(nn.Module):
    """A small feed-forward net — the 'MLP' inside every transformer block."""

    def __init__(self, d_model: int = 64, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d_model)
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TinyClassifier(nn.Module):
    """End-to-end example: embed → pool → classify."""

    def __init__(self, vocab_size: int, d_model: int, n_classes: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.mlp = TinyMLP(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, T)
        x = self.embed(token_ids)       # (B, T, d)
        x = self.mlp(self.norm(x))
        x = x.mean(dim=1)               # mean pool over time
        return self.head(x)             # (B, n_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def demo_modules() -> None:
    section("1. Inspect TinyMLP")
    mlp = TinyMLP(d_model=32, d_ff=128)
    x = torch.randn(4, 10, 32)  # batch=4, seq=10
    y = mlp(x)
    print("input :", tuple(x.shape))
    print("output:", tuple(y.shape))
    print("params:", count_params(mlp))
    for name, p in mlp.named_parameters():
        print(f"  {name:20s} {tuple(p.shape)}")


def demo_classifier() -> None:
    section("2. TinyClassifier forward + loss")
    model = TinyClassifier(vocab_size=100, d_model=32, n_classes=3)
    tokens = torch.randint(0, 100, (8, 16))  # fake token ids
    logits = model(tokens)
    labels = torch.randint(0, 3, (8,))
    loss = F.cross_entropy(logits, labels)
    print("logits:", tuple(logits.shape), "| loss:", f"{loss.item():.4f}")
    print("total params:", count_params(model))


def demo_train_eval_modes() -> None:
    section("3. train() vs eval() (dropout)")
    model = TinyMLP(d_model=16, d_ff=32, dropout=0.5)
    x = torch.ones(1, 16)

    model.train()
    outs_train = torch.stack([model(x) for _ in range(3)])
    model.eval()
    outs_eval = torch.stack([model(x) for _ in range(3)])

    print("train outputs differ (dropout on):",
          not torch.allclose(outs_train[0], outs_train[1]))
    print("eval outputs identical (dropout off):",
          torch.allclose(outs_eval[0], outs_eval[1]))


def demo_state_dict() -> None:
    section("4. Save / load state_dict")
    model = TinyMLP(d_model=8, d_ff=16)
    path = "/tmp/tinymlp.pt"
    torch.save(model.state_dict(), path)

    fresh = TinyMLP(d_model=8, d_ff=16)
    fresh.load_state_dict(torch.load(path, weights_only=True))
    x = torch.randn(2, 8)
    model.eval()
    fresh.eval()
    match = torch.allclose(model(x), fresh(x))
    print(f"reloaded weights match: {match}")


if __name__ == "__main__":
    print("Session 02 — Neural Networks")
    demo_modules()
    demo_classifier()
    demo_train_eval_modes()
    demo_state_dict()
    print("\nDone. Continue to Session 03.")
