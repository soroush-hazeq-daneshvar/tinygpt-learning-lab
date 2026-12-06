"""Session 00 - Training Basics

Run:
    python sessions/00_training_basics/main.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


@torch.no_grad()
def evaluate(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    loss = nn.functional.mse_loss(model(inputs), targets)
    return loss.item()


def main() -> None:
    torch.manual_seed(42)
    print("Session 00 - Training Basics")

    section("1. Create train and validation data")
    # y = 3x + 2 + small noise
    train_x = torch.linspace(-2, 2, 80).reshape(-1, 1)
    train_y = 3 * train_x + 2 + 0.15 * torch.randn(train_x.shape)

    val_x = torch.linspace(-2, 2, 40).reshape(-1, 1)
    val_y = 3 * val_x + 2

    print("training examples:", tuple(train_x.shape))
    print("validation examples:", tuple(val_x.shape))

    section("2. Model, loss, and optimizer")
    model = nn.Linear(1, 1)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    print("model:", model)
    print("loss: mean squared error")
    print("optimizer: stochastic gradient descent")

    section("3. The repeated training loop")
    for step in range(100):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        predictions = model(train_x)
        loss = loss_function(predictions, train_y)
        loss.backward()
        optimizer.step()

        if step in {0, 1, 9, 49, 99}:
            train_loss = loss.item()
            val_loss = evaluate(model, val_x, val_y)
            print(
                f"step {step:3d} | train loss {train_loss:.4f} "
                f"| val loss {val_loss:.4f}"
            )

    section("4. Learned values")
    weight = model.weight.item()
    bias = model.bias.item()
    print(f"learned weight ~= {weight:.3f} (target 3)")
    print(f"learned bias ~= {bias:.3f} (target 2)")
    print("model.train() enables training behavior; model.eval() disables it.")
    print("torch.no_grad() prevents validation from building a gradient graph.")

    print("\nDone. Continue to Session 01.")


if __name__ == "__main__":
    main()
