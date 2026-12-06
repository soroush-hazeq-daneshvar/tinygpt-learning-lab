"""MiniGPT — a compact decoder-only transformer for the tutorial.

Architecture (GPT-2 style):
  token + position embeddings → N × TransformerBlock → LayerNorm → LM head

Each block:
  x → LayerNorm → Causal Multi-Head Attention → residual
    → LayerNorm → MLP (GELU) → residual
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MiniGPTConfig


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (lower-triangular) mask."""

    def __init__(self, config: MiniGPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask registered as buffer (not a parameter)
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("attention input must have shape (batch, sequence, embedding)")
        B, T, C = x.shape
        if C != self.n_embd:
            raise ValueError(f"expected embedding dimension {self.n_embd}, got {C}")
        if T == 0 or T > self.mask.size(-1):
            raise ValueError("attention sequence length is outside the configured block_size")
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """Position-wise feed-forward network (expand → GELU → project)."""

    def __init__(self, config: MiniGPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-norm transformer decoder block."""

    def __init__(self, config: MiniGPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Decoder-only language model used across Sessions 07–15."""

    def __init__(self, config: MiniGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: token embedding ↔ LM head
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _validate_token_ids(
        self,
        idx: torch.Tensor,
        name: str = "idx",
        *,
        allow_longer_than_context: bool = False,
    ) -> None:
        """Raise clear errors before ``nn.Embedding`` receives invalid IDs."""
        if not isinstance(idx, torch.Tensor) or idx.ndim != 2:
            raise ValueError(f"{name} must be a 2-D tensor with shape (batch, sequence)")
        if idx.dtype != torch.long:
            raise ValueError(f"{name} must use torch.long token IDs")
        if idx.size(0) == 0 or idx.size(1) == 0:
            raise ValueError(f"{name} must contain at least one token")
        if not allow_longer_than_context and idx.size(1) > self.config.block_size:
            raise ValueError(
                f"Sequence length {idx.size(1)} exceeds block_size {self.config.block_size}"
            )
        if idx.device != self.transformer.wte.weight.device:
            raise ValueError(
                f"{name} is on {idx.device}, but the model is on "
                f"{self.transformer.wte.weight.device}"
            )
        if idx.min().item() < 0 or idx.max().item() >= self.config.vocab_size:
            raise ValueError(
                f"{name} contains token IDs outside [0, {self.config.vocab_size})"
            )

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            idx: (B, T) token indices
            targets: optional (B, T) next-token targets for loss
        Returns:
            logits (B, T, vocab), loss (scalar or None)
        """
        self._validate_token_ids(idx)
        B, T = idx.shape
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError("targets must have the same shape as idx")
            if targets.dtype != torch.long:
                raise ValueError("targets must use torch.long token IDs")
            if targets.device != idx.device:
                raise ValueError("targets and idx must be on the same device")
            if targets.min().item() < -1 or targets.max().item() >= self.config.vocab_size:
                raise ValueError(
                    f"targets must use -1 or token IDs in [0, {self.config.vocab_size})"
                )
            if not targets.ne(-1).any().item():
                raise ValueError("targets must contain at least one non-padding token")
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. idx shape: (B, T)."""
        self._validate_token_ids(idx, allow_longer_than_context=True)
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k is not None and (not isinstance(top_k, int) or top_k <= 0):
            raise ValueError("top_k must be a positive integer")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (
            p for p in self.parameters() if p.requires_grad
        )
        return sum(p.numel() for p in params)
