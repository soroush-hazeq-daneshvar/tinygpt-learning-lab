"""Session 11 — LoRA Fine-tuning (from scratch)

Run from repo root:
    python sessions/11_lora_finetuning/main.py
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig
from lib.data import CharDataset, get_batch, make_demo_corpus
from lib.model import MiniGPT
from lib.train_utils import pick_device


ADAPTER_FORMAT_VERSION = 1


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class LoRALinear(nn.Module):
    """Wrap an existing nn.Linear with a low-rank adapter."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("base must be an nn.Linear layer")
        if not isinstance(r, int) or r <= 0:
            raise ValueError("r must be a positive integer")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.base = base
        self.r = r
        self.alpha = float(alpha)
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
        """Return a new Linear with ``W = W0 + scale * B @ A``.

        Dropout is intentionally absent from a merged inference layer, so
        compare it with this wrapper in ``eval()`` mode (or use dropout=0).
        The base layer and adapter tensors are never modified.
        """
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(self.base.weight + self.scaling * (self.B @ self.A))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        merged.train(self.training)
        return merged

    def adapter_state_dict(self) -> dict[str, Any]:
        """Return portable adapter tensors without copying or changing the base."""
        return {
            "r": self.r,
            "alpha": self.alpha,
            "A": self.A.detach().cpu(),
            "B": self.B.detach().cpu(),
        }

    @torch.no_grad()
    def load_adapter_state_dict(self, state: dict[str, Any]) -> None:
        """Load a matching adapter onto this layer's current device and dtype."""
        required = {"r", "alpha", "A", "B"}
        missing = required.difference(state)
        if missing:
            raise ValueError(f"adapter state is missing fields: {sorted(missing)}")
        if state["r"] != self.r or float(state["alpha"]) != self.alpha:
            raise ValueError("adapter rank or alpha does not match the destination layer")
        if tuple(state["A"].shape) != tuple(self.A.shape) or tuple(state["B"].shape) != tuple(self.B.shape):
            raise ValueError("adapter tensor shapes do not match the destination layer")
        self.A.copy_(state["A"].to(device=self.A.device, dtype=self.A.dtype))
        self.B.copy_(state["B"].to(device=self.B.device, dtype=self.B.dtype))


def _lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }


def save_lora_adapters(model: nn.Module, path: str | Path) -> None:
    """Save only LoRA matrices in a tensor-only, portable checkpoint."""
    adapters = _lora_modules(model)
    if not adapters:
        raise ValueError("model has no LoRALinear adapters to save")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": ADAPTER_FORMAT_VERSION,
            "adapters": {name: layer.adapter_state_dict() for name, layer in adapters.items()},
        },
        path,
    )


def load_lora_adapters(model: nn.Module, path: str | Path) -> None:
    """Load adapters into an already LoRA-wrapped model using safe loading."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Could not safely load LoRA adapter checkpoint {path!s}") from exc
    adapters = _lora_modules(model)
    saved = payload.get("adapters") if isinstance(payload, dict) else None
    if not isinstance(saved, dict):
        raise ValueError("adapter checkpoint must contain an adapters dictionary")
    if set(adapters) != set(saved):
        raise ValueError("adapter checkpoint targets do not match this model")
    for name, layer in adapters.items():
        layer.load_adapter_state_dict(saved[name])


def apply_lora_to_minigpt(model: MiniGPT, r: int = 4, alpha: float = 8.0) -> int:
    """Replace attention Linear layers with LoRALinear. Returns trainable count."""
    for block in model.transformer.h:
        for parent, name in (
            (block.attn, "c_attn"),
            (block.attn, "c_proj"),
            (block.mlp, "fc"),
            (block.mlp, "proj"),
        ):
            layer = getattr(parent, name)
            if isinstance(layer, LoRALinear):
                raise ValueError("model has already been wrapped with LoRA")
            setattr(parent, name, LoRALinear(layer, r=r, alpha=alpha))

    # Freeze embeddings + head + norms by default; only LoRA params train
    for name, p in model.named_parameters():
        if name.endswith(".A") or name.endswith(".B"):
            p.requires_grad = True
        else:
            p.requires_grad = False

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def merge_lora_in_minigpt(model: MiniGPT) -> MiniGPT:
    """Copy a LoRA-wrapped MiniGPT and replace every adapter with its merge.

    The original model remains available for further adapter training or for
    saving the compact adapter checkpoint.
    """
    merged = copy.deepcopy(model)
    for block in merged.transformer.h:
        for parent, name in (
            (block.attn, "c_attn"),
            (block.attn, "c_proj"),
            (block.mlp, "fc"),
            (block.mlp, "proj"),
        ):
            layer = getattr(parent, name)
            if isinstance(layer, LoRALinear):
                setattr(parent, name, layer.merge())
    return merged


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
    data = ds.data
    model.train()
    for it in range(100):
        x, y = get_batch(data, batch_size=16, block_size=64, device=device)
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
        x, y = get_batch(data, batch_size=16, block_size=64, device=device)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print(f"lora iter {it:3d} | loss {loss.item():.4f}")

    # Merging is an inference optimization, so compare with dropout disabled.
    model.eval()
    probe = data[:64].unsqueeze(0).to(device)
    merged = merge_lora_in_minigpt(model).eval()
    wrapped_logits, _ = model(probe)
    merged_logits, _ = merged(probe)
    print("merged MiniGPT matches adapters:", torch.allclose(wrapped_logits, merged_logits, atol=1e-5))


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
