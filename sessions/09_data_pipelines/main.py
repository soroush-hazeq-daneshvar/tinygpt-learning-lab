"""Session 09 — Data Pipelines for LLMs

Run from repo root:
    python sessions/09_data_pipelines/main.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.data import CharDataset, make_demo_corpus, train_val_split


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class PackedLMDataset(Dataset):
    """Non-overlapping packed blocks from a 1-D token tensor."""

    def __init__(self, data: torch.Tensor, block_size: int):
        if data.ndim != 1 or data.dtype != torch.long:
            raise ValueError("data must be a 1-D torch.long token tensor")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        # Drop remainder so every block is full
        n = ((len(data) - 1) // block_size) * block_size
        self.data = data[: n + 1]

    def __len__(self) -> int:
        return (len(self.data) - 1) // self.block_size

    def __getitem__(self, idx: int):
        start = idx * self.block_size
        chunk = self.data[start : start + self.block_size + 1]
        return chunk[:-1], chunk[1:]


class RandomCropLMDataset(Dataset):
    """Random-access crop dataset (one virtual length)."""

    def __init__(self, data: torch.Tensor, block_size: int, virtual_len: int = 10_000):
        if data.ndim != 1 or data.dtype != torch.long:
            raise ValueError("data must be a 1-D torch.long token tensor")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if len(data) < block_size + 1:
            raise ValueError("data needs at least block_size + 1 tokens")
        if virtual_len <= 0:
            raise ValueError("virtual_len must be positive")
        self.data = data
        self.block_size = block_size
        self.virtual_len = virtual_len

    def __len__(self) -> int:
        return self.virtual_len

    def __getitem__(self, _idx: int):
        max_start = len(self.data) - self.block_size - 1
        i = torch.randint(0, max_start + 1, (1,)).item()
        chunk = self.data[i : i + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def demo_split_and_shapes() -> None:
    section("1. Train/val split + batch shapes")
    text = make_demo_corpus(repeats=30)
    ds = CharDataset(text, block_size=32)
    train, val = train_val_split(ds.data, 0.9)
    print(f"tokens total={len(ds.data)} train={len(train)} val={len(val)} vocab={ds.vocab_size}")

    packed = PackedLMDataset(train, block_size=32)
    loader = DataLoader(packed, batch_size=8, shuffle=True)
    x, y = next(iter(loader))
    print("batch x:", tuple(x.shape), "| y:", tuple(y.shape))
    print("y is x shifted:", torch.equal(x[0, 1:], y[0, :-1]))


def demo_packing_vs_crop() -> None:
    section("2. Packed vs random-crop dataset sizes")
    text = make_demo_corpus(repeats=50)
    data = CharDataset(text, block_size=64).data
    packed = PackedLMDataset(data, 64)
    crop = RandomCropLMDataset(data, 64, virtual_len=1000)
    print(f"packed len (epochs cover corpus once): {len(packed)}")
    print(f"random-crop virtual len: {len(crop)}")


def demo_dataloader_speed() -> None:
    section("3. DataLoader throughput smoke test")
    text = make_demo_corpus(repeats=80)
    data = CharDataset(text, block_size=64).data
    ds = PackedLMDataset(data, 64)

    def bench(num_workers: int) -> float:
        loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=num_workers)
        t0 = time.perf_counter()
        n = 0
        for i, (x, y) in enumerate(loader):
            n += x.size(0)
            if i >= 20:
                break
        return n / (time.perf_counter() - t0)

    # num_workers>0 can be flaky in some sandbox environments — still try 0
    r0 = bench(0)
    print(f"num_workers=0  ~ {r0:.0f} samples/s")
    try:
        r2 = bench(2)
        print(f"num_workers=2  ~ {r2:.0f} samples/s")
    except Exception as e:
        print(f"num_workers=2 skipped ({e})")


def demo_document_packing() -> None:
    section("4. Multi-document packing with EOS")
    docs = [
        "First document about cats.",
        "Second document about dogs.",
        "Third document about transformers.",
    ]
    eos = "⏎"
    corpus = eos.join(docs) + eos
    chars = sorted(set(corpus))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)
    print("packed stream:", corpus)
    print("token ids:", ids.tolist())
    print("EOS id:", stoi[eos])


if __name__ == "__main__":
    print("Session 09 — Data Pipelines")
    demo_split_and_shapes()
    demo_packing_vs_crop()
    demo_dataloader_speed()
    demo_document_packing()
    print("\nDone. Continue to Session 10.")
