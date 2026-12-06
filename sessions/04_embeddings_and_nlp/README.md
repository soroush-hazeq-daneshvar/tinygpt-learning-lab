# Session 04 — Embeddings & NLP Basics

**Level:** Intermediate  
**Goal:** Learn how text becomes vectors: token embeddings, positional encodings, and why they matter for transformers.

## Theory

### Token embeddings

`nn.Embedding(V, d)` is a lookup table of shape `(vocab_size, d_model)`.  
Token id `42` → row 42 → vector of length `d_model`.

These vectors are **learned**. Early in training they are random; later, similar tokens often land nearby in vector space.

### Positional information

Self-attention is permutation-invariant. Without positions, “dog bites man” ≈ “man bites dog”.

Two common approaches:

1. **Learned absolute** (GPT-2): `nn.Embedding(block_size, d_model)` indexed by `0..T-1`
2. **Sinusoidal** (original Transformer): fixed sin/cos functions of position
3. **RoPE** (LLaMA etc.): rotate Q/K by angle depending on position (advanced)

This session implements (1) and (2). MiniGPT in later sessions uses learned absolute positions.

### Combining them

```
x = token_emb(token_ids) + pos_emb(positions)
```

Shape: `(B, T, d_model)`.

## How to use

```bash
cd sessions/04_embeddings_and_nlp
python main.py
```

## Exercises

1. Visualize 2-D PCA of learned embeddings after a few training steps (optional).
2. Compare sinusoidal vs learned positions on a tiny copy task.
3. What happens if you zero out positional embeddings? Try it.

## Next

→ [Session 05 — Attention Mechanism](../05_attention_mechanism/)
