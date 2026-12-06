"""Session 11 — LoRA Fine-tuning (from scratch)

Run from repo root:
    python sessions/11_lora_finetuning/main.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig
from lib.data import CharDataset, make_demo_corpus
from lib.model import MiniGPT
from lib.train_utils import pick_device


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class LoRALinear(nn.Module):
    """Wrap an existing nn.Linear with a low-rank adapter."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, dropout: float = 0.0):
        super().__init__()
        assert r > 0
        self.base = base
        self.r = r
        self.scaling = alpha / r
        # Freeze base
        for p in self.base.parameters():
            p.requires_grad = False

        in_f, out_f = base.in_features, base.out_features
        device = base.weight.device
        dtype = base.weight.dtype
        # A: (r, in), B: (out, r)  — B starts at 0 so adapter is no-op at init
        self.A = nn.Parameter(
            torch.randn(r, in_f, device=device, dtype=dtype) * (1 / math.sqrt(r))
        )
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=dtype))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.drop(x) @ self.A.t() @ self.B.t() * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Return a new Linear with W = W0 + scale * B @ A."""
        merged = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        merged.weight.copy_(self.base.weight + self.scaling * (self.B @ self.A))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def apply_lora_to_minigpt(model: MiniGPT, r: int = 4, alpha: float = 8.0) -> int:
    """Replace attention Linear layers with LoRALinear. Returns trainable count."""
    for block in model.transformer.h:
        block.attn.c_attn = LoRALinear(block.attn.c_attn, r=r, alpha=alpha)
        block.attn.c_proj = LoRALinear(block.attn.c_proj, r=r, alpha=alpha)
        block.mlp.fc = LoRALinear(block.mlp.fc, r=r, alpha=alpha)
        block.mlp.proj = LoRALinear(block.mlp.proj, r=r, alpha=alpha)

    # Freeze embeddings + head + norms by default; only LoRA params train
    for name, p in model.named_parameters():
        if "A" in name or "B" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def demo_lora_math() -> None:
    section("1. LoRA wrap on a single Linear")
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    lora = LoRALinear(base, r=2, alpha=4.0)
    x = torch.randn(4, 32)
    y0 = lora(x)
    # At init B=0 → should match base
    with torch.no_grad():
        y_base = base(x)
    print("init matches base:", torch.allclose(y0, y_base, atol=1e-6))

    # Train adapter briefly
    opt = torch.optim.AdamW([lora.A, lora.B], lr=1e-2)
    target = torch.randn(4, 16)
    for _ in range(30):
        loss = F.mse_loss(lora(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("after train loss:", F.mse_loss(lora(x), target).item())

    merged = lora.merge()
    print("merged matches lora:", torch.allclose(merged(x), lora(x), atol=1e-5))


def demo_finetune_minigpt() -> None:
    section("2. LoRA fine-tune MiniGPT")
    device = pick_device("auto")
    text = make_demo_corpus(repeats=40)
    ds = CharDataset(text, block_size=64)
    cfg = MiniGPTConfig(
        vocab_size=ds.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
    )
    model = MiniGPT(cfg).to(device)

    # Pretend "pretrained": train full model a little first
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    data = ds.data.to(device)
    model.train()
    for it in range(100):
        i = torch.randint(0, len(data) - 65, (16,))
        x = torch.stack([data[j : j + 64] for j in i])
        y = torch.stack([data[j + 1 : j + 65] for j in i])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"pretrained CE: {loss.item():.4f}")
    full_params = model.count_parameters()

    trainable = apply_lora_to_minigpt(model, r=4, alpha=8.0)
    print(f"full params: {full_params:,} | LoRA trainable: {trainable:,} "
          f"({100 * trainable / full_params:.2f}%)")

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    for it in range(150):
        i = torch.randint(0, len(data) - 65, (16,))
        x = torch.stack([data[j : j + 64] for j in i])
        y = torch.stack([data[j + 1 : j + 65] for j in i])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print(f"lora iter {it:3d} | loss {loss.item():.4f}")


def demo_peft_note() -> None:
    section("3. Production note: Hugging Face PEFT")
    try:
        import peft  # noqa: F401
        print("peft is installed. For real models you would do:")
        print("  from peft import LoraConfig, get_peft_model")
        print("  model = get_peft_model(base_model, LoraConfig(r=8, target_modules=['q_proj','v_proj']))")
    except ImportError:
        print("peft not installed (optional). Our from-scratch LoRA above is enough to learn the math.")
        print("pip install peft  # when you fine-tune HF transformers models")


if __name__ == "__main__":
    print("Session 11 — LoRA Fine-tuning")
    demo_lora_math()
    demo_finetune_minigpt()
    demo_peft_note()
    print("\nDone. Continue to Session 12.")
