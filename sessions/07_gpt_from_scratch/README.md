# Session 07 — GPT from Scratch

**Level:** Intermediate  
**Goal:** Train a complete **decoder-only language model** (MiniGPT) on a tiny corpus and generate text.

## Theory

### Decoder-only LM

GPT predicts $p(x_t \mid x_{<t})$ for every position in parallel during training (teacher forcing). At inference it samples one token at a time.

### Components (you already built these)

1. Token + position embeddings  
2. N × pre-norm transformer blocks (causal MHA + MLP)  
3. Final LayerNorm  
4. LM head (`Linear(d → vocab)`) with **weight tying** to token embeddings  

### Weight tying

Sharing `wte.weight` with `lm_head.weight` reduces parameters and often improves perplexity for small models.

### Generation

```
logits → / temperature → optional top-k filter → softmax → multinomial sample
```

- `temperature < 1` → sharper / more greedy  
- `temperature > 1` → more random  
- `top_k` → keep only k most likely tokens  

## How to use

```bash
# From repo root (recommended — uses shared lib/)
cd "/Users/snapp/Downloads/NuralNetwork Learning"
python sessions/07_gpt_from_scratch/main.py

# Or from the session folder
cd sessions/07_gpt_from_scratch
python main.py
```

This trains MiniGPT for a few hundred steps on the demo corpus, prints loss, then generates a sample.

## Files

| File | Role |
|------|------|
| `main.py` | Train + generate demo |
| Shared `lib/model.py` | Full MiniGPT implementation |

## Exercises

1. Increase `n_layer` / `n_embd` and compare generation quality (needs more steps).
2. Try `temperature=0.2` vs `1.5`.
3. Save a checkpoint and reload it for generation only.

## Next

→ [Session 08 — Tokenization](../08_tokenization/)
