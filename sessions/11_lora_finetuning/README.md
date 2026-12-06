# Session 11 — LoRA Fine-tuning

**Level:** Advanced  
**Goal:** Fine-tune a language model efficiently with **Low-Rank Adaptation (LoRA)** — train tiny adapter matrices instead of all weights.

## Theory

### The problem

Full fine-tuning updates every parameter (millions–billions). That is memory-heavy and easy to overfit on small datasets.

### LoRA idea

For a frozen weight $W_0 \in \mathbb{R}^{d \times k}$, learn a low-rank update:

$$W = W_0 + \frac{\alpha}{r} BA$$

where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and $r \ll \min(d,k)$.

- Freeze $W_0$  
- Train only $A, B$ (and maybe biases / norms)  
- At inference you can **merge** $W_0 + \frac{\alpha}{r}BA$ into a single matrix  

### Where to apply

Common: attention projections (`c_attn`, `c_proj`) and sometimes MLP layers.

### Hyperparameters

| Param | Typical |
|-------|---------|
| `r` (rank) | 4–64 |
| `alpha` | often `2r` or `r` |
| `dropout` | 0.05–0.1 |
| LR | higher than full FT (e.g. 1e-3–3e-4) |

## How to use

```bash
python sessions/11_lora_finetuning/main.py
```

Trains a from-scratch LoRA wrapper around MiniGPT linear layers (no Hugging Face required). Optionally shows how `peft` would look if installed.

## Exercises

1. Change rank `r` from 2 → 8 and compare trainable param count.
2. Merge LoRA into base weights and confirm outputs match.
3. Freeze everything except LoRA on `c_attn` only.

The example's merge creates a separate `nn.Linear` on the base layer's existing
device and dtype, retains its bias behavior, and leaves the frozen base weights
unchanged. Compare a merged layer in `eval()` mode when LoRA dropout is nonzero.

## Next

→ [Session 12 — Distributed Training](../12_distributed_training/)
