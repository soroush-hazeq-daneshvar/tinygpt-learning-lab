# Session 05 — Attention Mechanism

**Level:** Intermediate  
**Goal:** Implement scaled dot-product attention and multi-head causal attention — the core of every GPT.

## Theory

### Scaled dot-product attention

$$\text{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

| Symbol | Shape (single head) | Meaning |
|--------|---------------------|---------|
| Q | `(B, T, d_k)` | What am I looking for? |
| K | `(B, T, d_k)` | What do I contain? |
| V | `(B, T, d_v)` | What do I pass forward? |

The $\sqrt{d_k}$ scale keeps softmax from saturating when `d_k` is large.

### Causal mask

For autoregressive LMs, position `t` may only attend to positions `≤ t`.  
Implement with a lower-triangular mask filled with `-inf` before softmax.

```
mask = tril(ones(T, T))   # 1 = allowed
scores = scores.masked_fill(mask == 0, -inf)
```

### Multi-head attention

Split `d_model` into `H` heads of size `d_k = d_model / H`. Each head learns a different relationship (syntax, coreference, …). Concatenate heads and project with `W_O`.

```
(B, T, C) → QKV → (B, H, T, d_k) → attn → concat → (B, T, C)
```

## How to use

```bash
cd sessions/05_attention_mechanism
python main.py
```

## Exercises

1. Remove the causal mask and observe that future tokens leak into the present.
2. Visualize one head’s attention matrix as a `T×T` heatmap (matplotlib).
3. Compare `d_k` scaling vs no scaling on softmax entropy.

## Next

→ [Session 06 — Transformer Block](../06_transformer_block/)
