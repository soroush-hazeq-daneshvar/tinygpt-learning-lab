"""Session 13 — Evaluation Metrics

Run from repo root:
    python sessions/13_evaluation_metrics/main.py
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig, TrainConfig
from lib.data import CharDataset, get_batch, make_demo_corpus, train_val_split
from lib.model import MiniGPT
from lib.train_utils import estimate_loss, pick_device


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def perplexity(ce: float) -> float:
    return math.exp(ce)


def repetition_stats(text: str, n: int = 3) -> dict:
    tokens = list(text)
    if len(tokens) < n:
        return {"unique_ngrams": 0, "total_ngrams": 0, "repetition_ratio": 0.0}
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    total = len(ngrams)
    uniq = len(counts)
    # fraction of ngrams that appear more than once
    repeated = sum(c for c in counts.values() if c > 1) / total
    return {
        "unique_ngrams": uniq,
        "total_ngrams": total,
        "repetition_ratio": repeated,
    }


@torch.no_grad()
def mean_token_entropy(model: MiniGPT, idx: torch.Tensor) -> float:
    """Average entropy of next-token distributions along a sequence."""
    model.eval()
    logits, _ = model(idx)
    # use all positions except we can score teacher-forced positions
    probs = F.softmax(logits, dim=-1)
    logp = torch.log(probs.clamp_min(1e-12))
    ent = -(probs * logp).sum(dim=-1)  # (B, T)
    return ent.mean().item()


def main() -> None:
    print("Session 13 — Evaluation Metrics")
    device = pick_device("auto")
    text = make_demo_corpus(repeats=50)
    block = 64
    ds = CharDataset(text, block)
    train_data, val_data = train_val_split(ds.data, 0.9)

    cfg = MiniGPTConfig(
        vocab_size=ds.vocab_size,
        block_size=block,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
    )
    model = MiniGPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tcfg = TrainConfig(batch_size=16, eval_iters=20, device=device)

    section("1. Before training")
    losses0 = estimate_loss(model, train_data, val_data, tcfg, block)
    print(f"val CE={losses0['val']:.4f} | PPL={perplexity(losses0['val']):.2f}")

    section("2. Quick train")
    model.train()
    for it in range(300):
        x, y = get_batch(train_data, 16, block, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 100 == 0:
            print(f"iter {it} | loss {loss.item():.4f}")

    section("3. After training")
    losses1 = estimate_loss(model, train_data, val_data, tcfg, block)
    print(f"train CE={losses1['train']:.4f} | PPL={perplexity(losses1['train']):.2f}")
    print(f"val   CE={losses1['val']:.4f} | PPL={perplexity(losses1['val']):.2f}")
    print(f"Δ val CE = {losses0['val'] - losses1['val']:+.4f} (positive = improved)")

    section("4. Generation quality smoke checks")
    model.eval()
    prompt = ds.encode("Once upon").unsqueeze(0).to(device)
    out = model.generate(prompt, max_new_tokens=100, temperature=0.9, top_k=30)[0]
    gen = ds.decode(out.cpu())
    print("--- sample ---")
    print(gen)
    print("--------------")
    stats = repetition_stats(gen, n=3)
    print("trigram repetition_ratio:", round(stats["repetition_ratio"], 3))
    print("mean token entropy:", round(mean_token_entropy(model, out.unsqueeze(0).to(device)[:, :block]), 3))

    print("\nDone. Continue to Session 14.")


if __name__ == "__main__":
    main()
