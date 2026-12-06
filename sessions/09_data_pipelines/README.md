# Session 09 — Data Pipelines for LLMs

**Level:** Intermediate  
**Goal:** Build efficient training data: sliding windows, packing, `DataLoader` workers, and train/val splits.

## Theory

### From corpus to batches

```
raw text → tokenize → 1-D token stream → crop (x, y) windows → DataLoader → GPU
```

For causal LM, target `y` is `x` shifted by one token.

### Sliding windows vs packing

- **Sliding / random crop:** sample start index `i`, take `data[i:i+T]`  
- **Packing:** concatenate documents with `eos`, then cut into non-overlapping blocks (higher efficiency, used in large runs)

### Pitfalls

1. **Leakage:** ensure val tokens never appear in train windows  
2. **Short docs:** pad or drop; packing helps  
3. **Worker seeding:** set `worker_init_fn` for reproducibility with `num_workers > 0`  
4. **Pin memory:** `pin_memory=True` speeds host→GPU copies on CUDA  

## How to use

```bash
# From repo root
python sessions/09_data_pipelines/main.py
```

## Exercises

1. Implement non-overlapping packed blocks and compare batch diversity.
2. Time `num_workers=0` vs `2` on your machine.
3. Add a simple on-the-fly augmentation (e.g. random case) — when is that harmful for LM?

## Next

→ [Session 10 — Optimizers & Schedulers](../10_optimizers_schedulers/)
