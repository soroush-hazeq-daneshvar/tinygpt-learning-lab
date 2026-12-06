"""Session 01 — Tensors & Autograd

Run:
    python main.py
"""

from __future__ import annotations

import torch


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def demo_tensor_basics() -> None:
    section("1. Creating tensors")

    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.zeros(2, 3)
    c = torch.randn(2, 4)  # standard normal
    d = torch.arange(0, 10, 2)

    print("a:", a)
    print("shape / dtype / device:", a.shape, a.dtype, a.device)
    print("zeros:\n", b)
    print("randn:\n", c)
    print("arange:", d)

    section("2. Indexing, reshape, broadcast")
    x = torch.arange(12).reshape(3, 4).float()
    print("x:\n", x)
    print("row 1:", x[1])
    print("col 2:", x[:, 2])
    print("reshape to (2, 6):\n", x.reshape(2, 6))

    # Broadcast: (3, 1) + (1, 4) → (3, 4)
    row = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    col = torch.tensor([[1.0], [2.0], [3.0]])
    print("broadcast sum:\n", row + col)


def demo_ops_for_llms() -> None:
    section("3. Ops you will see in transformers")

    B, T, C, H = 2, 5, 8, 2  # batch, time, channels, heads
    x = torch.randn(B, T, C)

    # Split channels into heads: (B, T, H, head_dim) → (B, H, T, head_dim)
    head_dim = C // H
    x_heads = x.view(B, T, H, head_dim).transpose(1, 2)
    print("multi-head layout:", tuple(x_heads.shape))

    # Batched matmul for attention scores: (B, H, T, d) @ (B, H, d, T)
    q = torch.randn(B, H, T, head_dim)
    k = torch.randn(B, H, T, head_dim)
    scores = q @ k.transpose(-2, -1)
    print("attention scores:", tuple(scores.shape))

    # Softmax over last dim (keys)
    probs = torch.softmax(scores / (head_dim ** 0.5), dim=-1)
    print("probs sum ~ 1:", probs[0, 0, 0].sum().item())


def demo_autograd() -> None:
    section("4. Autograd: analytic check")

    # f(x) = 3x^2 + 2x + 1  →  f'(x) = 6x + 2
    x = torch.tensor(2.0, requires_grad=True)
    y = 3 * x ** 2 + 2 * x + 1
    y.backward()
    analytic = 6 * 2 + 2
    print(f"y = {y.item():.1f}")
    print(f"autograd dy/dx = {x.grad.item():.1f}  |  analytic = {analytic}")

    section("5. Vector loss + zero_grad pattern")
    w = torch.randn(4, requires_grad=True)
    for step in range(3):
        # Pretend MSE to a target
        pred = w * 2
        target = torch.ones(4)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        print(f"step {step}: loss={loss.item():.4f}, grad={w.grad}")
        # Manual SGD update + clear grads (optimizers do this for you)
        with torch.no_grad():
            w -= 0.1 * w.grad
            w.grad.zero_()

    section("6. torch.no_grad for inference")
    with torch.no_grad():
        z = w * 3
    print("z.requires_grad:", z.requires_grad)


def demo_device() -> None:
    section("7. Device selection")
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    t = torch.randn(2, 2, device=device)
    print(f"Using device: {device} | tensor device: {t.device}")


if __name__ == "__main__":
    print("Session 01 — Tensors & Autograd")
    demo_tensor_basics()
    demo_ops_for_llms()
    demo_autograd()
    demo_device()
    print("\nDone. Continue to Session 02.")
