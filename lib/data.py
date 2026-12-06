"""Dataset helpers for character-level and file-based LM training."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset


class CharDataset(Dataset):
    """Character-level dataset built from a raw string.

    Maps every unique character to an integer id.
    Each sample is a (block_size,) input window and matching next-char targets.
    """

    def __init__(self, text: str, block_size: int) -> None:
        if not isinstance(block_size, int) or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if not text:
            raise ValueError("text must contain at least one character")
        self.block_size = block_size
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)

    def encode(self, s: str) -> torch.Tensor:
        unknown = sorted(set(s).difference(self.stoi))
        if unknown:
            preview = "".join(repr(ch) for ch in unknown[:5])
            raise ValueError(f"Text contains characters not in the vocabulary: {preview}")
        return torch.tensor([self.stoi[c] for c in s], dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        try:
            return "".join(self.itos[int(i)] for i in ids.flatten().tolist())
        except (KeyError, TypeError) as exc:
            raise ValueError("decode received an ID outside the vocabulary") from exc

    def __len__(self) -> int:
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(idx, int) or not 0 <= idx < len(self):
            raise IndexError(f"sample index {idx!r} is outside [0, {len(self)})")
        chunk = self.data[idx : idx + self.block_size + 1]
        return chunk[:-1], chunk[1:]


class TextFileDataset(CharDataset):
    """Load a UTF-8 text file and wrap it as a CharDataset."""

    def __init__(self, path: str | Path, block_size: int) -> None:
        text = Path(path).read_text(encoding="utf-8")
        super().__init__(text, block_size)


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample next-token windows from a one-dimensional ``torch.long`` stream.

    A stream of exactly ``block_size + 1`` tokens has one valid window, so it is
    intentionally accepted.  Indexing is vectorized and happens on the token
    stream's device before the finished batch is moved to ``device``.
    """
    if not isinstance(data, torch.Tensor) or data.ndim != 1:
        raise ValueError("data must be a 1-D token tensor")
    if data.dtype != torch.long:
        raise ValueError("data must use torch.long token IDs")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    max_start = data.numel() - block_size - 1
    if max_start < 0:
        raise ValueError("Not enough tokens for the requested block_size.")
    starts = torch.randint(0, max_start + 1, (batch_size,), device=data.device)
    offsets = torch.arange(block_size, device=data.device)
    positions = starts[:, None] + offsets[None, :]
    x = data[positions]
    y = data[positions + 1]
    return x.to(device), y.to(device)


def train_val_split(
    data: torch.Tensor,
    frac: float = 0.9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split a 1-D token tensor into train / val contiguous parts."""
    if not isinstance(data, torch.Tensor) or data.ndim != 1:
        raise ValueError("data must be a 1-D token tensor")
    if len(data) == 0:
        raise ValueError("Cannot split an empty tensor")
    if not 0.0 < frac < 1.0:
        raise ValueError("frac must be between 0 and 1")
    n = int(len(data) * frac)
    return data[:n], data[n:]


SAMPLE_CORPUS = """
Once upon a time, in a land of tensors and gradients, a curious student
learned to train language models from scratch. Words became numbers,
numbers became embeddings, and embeddings danced through layers of
attention. The model predicted the next token, then the next, until
stories emerged from probability distributions.

Deep learning is not magic. It is matrix multiplication, non-linear
activations, and careful optimization. With patience and practice,
anyone can build a small GPT and watch it learn patterns in text.

The quick brown fox jumps over the lazy dog. Pack my box with five dozen
liquor jugs. Sphinx of black quartz, judge my vow.
""".strip()


def make_demo_corpus(path: Optional[str | Path] = None, repeats: int = 40) -> str:
    """Create a tiny repeated corpus suitable for CPU demos."""
    text = (SAMPLE_CORPUS + "\n\n") * repeats
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text
