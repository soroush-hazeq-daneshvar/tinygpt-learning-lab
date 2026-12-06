"""Session 12 — Distributed Training concepts (single-process demo)

Run:
    python sessions/12_distributed_training/main.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def simulate_allreduce_grads() -> None:
    section("1. Simulate DDP all-reduce on gradients")
    # Pretend 3 GPUs each computed a grad for the same parameter
    grads = [
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([3.0, 2.0, 1.0]),
        torch.tensor([2.0, 2.0, 2.0]),
    ]
    print("per-rank grads:", [g.tolist() for g in grads])
    averaged = torch.stack(grads).mean(dim=0)
    print("after all-reduce mean:", averaged.tolist())
    print("Every rank then applies this same averaged grad → weights stay synced.")


def demo_manual_data_parallel() -> None:
    section("2. Manual 2-replica data parallel step (toy)")
    torch.manual_seed(0)
    model_a = nn.Linear(4, 2)
    model_b = nn.Linear(4, 2)
    model_b.load_state_dict(model_a.state_dict())  # identical copies

    xa, ya = torch.randn(8, 4), torch.randn(8, 2)
    xb, yb = torch.randn(8, 4), torch.randn(8, 2)

    loss_a = F.mse_loss(model_a(xa), ya)
    loss_b = F.mse_loss(model_b(xb), yb)
    loss_a.backward()
    loss_b.backward()

    # All-reduce grads
    with torch.no_grad():
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            avg = 0.5 * (pa.grad + pb.grad)
            pa.grad.copy_(avg)
            pb.grad.copy_(avg)

    opt_a = torch.optim.SGD(model_a.parameters(), lr=0.1)
    opt_b = torch.optim.SGD(model_b.parameters(), lr=0.1)
    opt_a.step()
    opt_b.step()

    same = all(
        torch.allclose(pa, pb)
        for pa, pb in zip(model_a.parameters(), model_b.parameters())
    )
    print("replicas still identical after synced step:", same)


def print_launch_help() -> None:
    section("3. How to launch real DDP")
    print(
        """
Use torchrun (PyTorch 1.9+):

  torchrun --standalone --nproc_per_node=2 \\
      sessions/12_distributed_training/ddp_train.py

Environment variables set by torchrun:
  RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT

Backend:
  - NVIDIA GPUs: nccl
  - CPU / macOS demo: gloo
""".strip()
    )


if __name__ == "__main__":
    print("Session 12 — Distributed Training Concepts")
    simulate_allreduce_grads()
    demo_manual_data_parallel()
    print_launch_help()
    print("\nDone. Continue to Session 13 (or try ddp_train.py with torchrun).")
