# Session 06 — Transformer Block

**Level:** Intermediate  
**Goal:** Assemble attention + MLP + residual connections + LayerNorm into a reusable decoder block.

## Theory

### Pre-norm vs post-norm

**Pre-norm (GPT-2 / modern LLMs):**

```
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

**Post-norm (original paper):**

```
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + MLP(x))
```

Pre-norm trains more stably for deep stacks — we use it everywhere after this session.

### MLP / FFN

Usually expands by 4×:

```
Linear(d → 4d) → GELU → Linear(4d → d) → Dropout
```

This is where a large fraction of parameters live.

### Residual connections

Residuals let gradients flow through deep nets and let each block learn a **refinement** of the representation rather than a full rewrite.

### Stacking

```
N × Block  →  final LayerNorm  →  LM head
```

## How to use

```bash
cd sessions/06_transformer_block
python main.py
```

## Exercises

1. Count parameters in Attention vs MLP for `d_model=256`, `n_head=4`.
2. Stack 6 blocks and verify output shape equals input shape.
3. Ablate residuals (comment them out) and watch training diverge later in Session 07.

## Next

→ [Session 07 — GPT from Scratch](../07_gpt_from_scratch/)
