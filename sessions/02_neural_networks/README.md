# Session 02 — Neural Networks with `nn.Module`

**Level:** Beginner  
**Goal:** Build models the PyTorch way: subclass `nn.Module`, stack layers, and understand parameters vs buffers.

## Theory

### `nn.Module` contract

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)
```

Calling `model(x)` runs `forward` and (in train mode) registers hooks for autograd.

### Layers you need for LLMs

| Layer | Role |
|-------|------|
| `nn.Linear` | Dense projection (Q, K, V, FFN, LM head) |
| `nn.Embedding` | Token / position lookup tables |
| `nn.LayerNorm` | Stabilize activations (pre-norm GPT) |
| `nn.Dropout` | Regularization |
| `nn.GELU` / `nn.ReLU` | Non-linearity |

### Parameters

- `model.parameters()` — tensors updated by the optimizer
- `model.named_parameters()` — same with names (`"linear.weight"`)
- `model.state_dict()` — serializable snapshot of weights (+ buffers)

### Train vs eval

```python
model.train()   # dropout active, BatchNorm uses batch stats
model.eval()    # dropout off
```

## How to use

```bash
cd sessions/02_neural_networks
python main.py
```

## Exercises

1. Add a third linear layer and print the new parameter count.
2. Replace ReLU with GELU and compare a single forward pass output norm.
3. Save `state_dict` to disk and reload into a fresh model.

## Next

→ [Session 03 — Training Loop](../03_training_loop/)
