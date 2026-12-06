# Session 03 — The Training Loop

**Level:** Beginner  
**Goal:** Master the canonical PyTorch training loop used in every LLM project.

## Theory

### The five steps (memorize this)

```
1. Forward:   logits / loss = model(batch)
2. Zero grad: optimizer.zero_grad()
3. Backward:  loss.backward()
4. (Optional) clip gradients
5. Step:      optimizer.step()
```

Repeat over minibatches → epochs.

### Loss for language modeling

Next-token prediction uses **cross-entropy** between predicted logits `(B*T, V)` and target token ids `(B*T,)`.

$$\mathcal{L} = -\sum_t \log p_\theta(x_{t+1} \mid x_{\le t})$$

### Why `zero_grad`?

Gradients **accumulate** by default. If you forget to zero them, each step adds to the previous step’s grads (useful for gradient accumulation; harmful if accidental).

### Gradient clipping

Large grads → unstable updates. Clip the global L2 norm:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

## How to use

```bash
cd sessions/03_training_loop
python main.py
```

Trains a tiny MLP on a synthetic regression task, then a mini next-token demo.

## Exercises

1. Switch `SGD` to `AdamW` and compare final loss after 200 steps.
2. Implement gradient accumulation over 4 micro-batches.
3. Log train loss every N steps to a list and plot with matplotlib.

## Next

→ [Session 04 — Embeddings & NLP Basics](../04_embeddings_and_nlp/)
