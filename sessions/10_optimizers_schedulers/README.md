# Session 10 — Optimizers & Learning Rate Schedulers

**Level:** Advanced  
**Goal:** Use AdamW correctly and schedule LR with warmup + cosine decay (standard for LLMs).

## Theory

### AdamW vs Adam

AdamW **decouples** weight decay from the adaptive update. For transformers, prefer:

```python
torch.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
```

Typical GPT-ish betas: `(0.9, 0.95)` or `(0.9, 0.99)`.

### Parameter groups

Apply **weight decay to 2D weights** (matrices), not to biases / LayerNorm / embeddings:

```
decay:    Linear.weight, Embedding optional
no_decay: bias, LayerNorm.weight
```

### Warmup + cosine

1. **Warmup:** linearly ramp LR from 0 → `lr` over `W` steps (stabilizes early training)  
2. **Cosine decay:** smoothly anneal `lr` → `min_lr`  

This is implemented in `lib/train_utils.get_lr`.

### Gradient clipping

Almost always used in LLM training (`max_norm=1.0`) to prevent loss spikes.

## How to use

```bash
python sessions/10_optimizers_schedulers/main.py
```

## Exercises

1. Plot LR vs step for warmup=100, max=2000.
2. Train MiniGPT 200 steps with constant LR vs cosine — compare val loss.
3. Build decay / no_decay param groups and print which params go where.

## Next

→ [Session 11 — LoRA Fine-tuning](../11_lora_finetuning/)
