# Session 01 — Tensors & Autograd

**Level:** Beginner  
**Goal:** Understand the two building blocks of every neural network: **tensors** (data) and **autograd** (automatic differentiation).

## Theory

### What is a tensor?

A tensor is a multi-dimensional array. Rank (ndim) examples:

| Rank | Name | Example shape | Meaning |
|------|------|---------------|---------|
| 0 | Scalar | `()` | A single number |
| 1 | Vector | `(d,)` | Embedding of one token |
| 2 | Matrix | `(B, d)` | Batch of embeddings |
| 3 | 3-D | `(B, T, d)` | Batch × sequence × features |
| 4 | 4-D | `(B, H, T, T)` | Attention scores |

In LLM training you constantly reshape between these layouts.

### Autograd in one sentence

If a tensor has `requires_grad=True`, PyTorch records every operation on it in a **computation graph**. Calling `.backward()` walks the graph backward and fills `.grad` with ∂L/∂param.

```
loss = f(params)
loss.backward()          # computes gradients
optimizer.step()         # params -= lr * grad
```

### Key ideas

1. **Broadcasting** — smaller tensors expand to match larger ones without copies when shapes are compatible.
2. **In-place ops** (`x += 1`) can break the graph — prefer out-of-place (`x = x + 1`) while learning.
3. **`torch.no_grad()`** — disables tracking (use for inference / eval).
4. **Detach** — `x.detach()` returns a tensor that shares storage but is outside the graph.

## How to use

```bash
cd sessions/01_tensors_and_autograd
python main.py
```

Expected: printed tensor demos, a tiny manual gradient check, then autograd matching the analytic derivative.

## Files

| File | Role |
|------|------|
| `main.py` | All demos for this session |
| `README.md` | This document |

## Exercises

1. Change `x` from a scalar to a vector and compute `y = (x ** 2).sum()`. Inspect `x.grad`.
2. Build `z = a @ b` for two matrices and verify shapes of gradients.
3. Wrap a forward pass in `torch.no_grad()` and confirm `.grad` stays `None`.

## Next

→ [Session 02 — Neural Networks](../02_neural_networks/)
