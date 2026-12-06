"""Minimal DDP training script for MiniGPT.

Launch:
    torchrun --standalone --nproc_per_node=2 sessions/12_distributed_training/ddp_train.py

Works with gloo (CPU) or nccl (CUDA).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig
from lib.data import CharDataset, make_demo_corpus
from lib.model import MiniGPT


def setup() -> tuple[int, int, torch.device]:
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    if any(name not in os.environ for name in required):
        raise RuntimeError(
            "DDP must be launched with torchrun. "
            "Example: torchrun --standalone --nproc_per_node=2 "
            "sessions/12_distributed_training/ddp_train.py"
        )
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))

    if torch.cuda.is_available():
        backend = "nccl"
        device = torch.device(f"cuda:{local}")
        torch.cuda.set_device(device)
    else:
        backend = "gloo"
        device = torch.device("cpu")

    dist.init_process_group(backend=backend)
    return rank, world, device


def cleanup() -> None:
    """Destroy a process group only if setup completed successfully."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    rank, world, device = setup()
    try:
        if rank == 0:
            print(f"DDP world_size={world} device={device}")

        text = make_demo_corpus(repeats=40)
        ds = CharDataset(text, block_size=32)
        # Build a fixed set of (x, y) pairs for the sampler.
        xs, ys = [], []
        data = ds.data
        for i in range(0, len(data) - 33, 32):
            xs.append(data[i : i + 32])
            ys.append(data[i + 1 : i + 33])
        dataset = TensorDataset(torch.stack(xs), torch.stack(ys))
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler)

        cfg = MiniGPTConfig(
            vocab_size=ds.vocab_size,
            block_size=32,
            n_layer=2,
            n_head=2,
            n_embd=64,
            dropout=0.0,
        )
        model = MiniGPT(cfg).to(device)
        if device.type == "cuda":
            model = DDP(model, device_ids=[device.index])
        else:
            model = DDP(model)

        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

        for epoch in range(2):
            sampler.set_epoch(epoch)
            total = 0.0
            n = 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item()
                n += 1

            # A rank-0-only local mean is misleading when samplers have
            # uneven final batches, so aggregate sum and count across ranks.
            metrics = torch.tensor([total, n], dtype=torch.float64, device=device)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            if rank == 0:
                print(f"epoch {epoch} | global mean loss {metrics[0].item() / max(metrics[1].item(), 1):.4f}")
    finally:
        cleanup()


if __name__ == "__main__":
    main()
