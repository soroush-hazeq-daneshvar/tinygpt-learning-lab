"""Session 03 — The Training Loop

Run:
    python main.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class Regressor(nn.Module):
    def __init__(self, d_in: int = 8, d_hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_regressor(steps: int = 300) -> None:
    section("1. Classic supervised training loop")
    torch.manual_seed(0)
    # Synthetic: y = sum(x) + noise
    X = torch.randn(512, 8)
    y = X.sum(dim=1) + 0.1 * torch.randn(512)
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

    model = Regressor()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    step = 0
    while step < steps:
        for xb, yb in loader:
            pred = model(xb)
            loss = F.mse_loss(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 50 == 0:
                print(f"step {step:4d} | mse {loss.item():.4f}")
            step += 1
            if step >= steps:
                break

    model.eval()
    with torch.no_grad():
        val_loss = F.mse_loss(model(X), y).item()
    print(f"final full-set MSE: {val_loss:.4f}")


class TinyLM(nn.Module):
    """Character-level bag-of-context predictor (not a transformer — just the loop)."""

    def __init__(self, vocab: int, d: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.fc = nn.Linear(d, vocab)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) → mean-pool → logits (B, vocab)
        return self.fc(self.embed(idx).mean(dim=1))


def train_mini_lm(steps: int = 200) -> None:
    section("2. Mini language-modeling loop (cross-entropy)")
    torch.manual_seed(1)
    text = "hello world! language models predict the next token. " * 20
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    block, vocab = 8, len(chars)
    model = TinyLM(vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def get_batch(bs: int = 32):
        ix = torch.randint(0, len(data) - block - 1, (bs,))
        x = torch.stack([data[i : i + block] for i in ix])
        # Target = character right after the window
        y = torch.stack([data[i + block] for i in ix])
        return x, y

    model.train()
    for step in range(steps):
        x, y = get_batch()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 40 == 0:
            print(f"step {step:4d} | ce {loss.item():.4f}")

    print("vocab size:", vocab, "| params:",
          sum(p.numel() for p in model.parameters()))


def demo_grad_accumulation() -> None:
    section("3. Gradient accumulation (simulate large batch)")
    model = Regressor()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    accum = 4
    X = torch.randn(16, 8)
    y = X.sum(1)

    opt.zero_grad(set_to_none=True)
    for i in range(accum):
        xb = X[i * 4 : (i + 1) * 4]
        yb = y[i * 4 : (i + 1) * 4]
        loss = F.mse_loss(model(xb), yb) / accum  # scale loss
        loss.backward()  # grads accumulate
    opt.step()
    print("accumulated grads over", accum, "micro-batches — one optimizer step")


if __name__ == "__main__":
    print("Session 03 — Training Loop")
    train_regressor()
    train_mini_lm()
    demo_grad_accumulation()
    print("\nDone. Continue to Session 04.")
