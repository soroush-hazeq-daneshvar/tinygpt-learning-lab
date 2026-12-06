# Session 08 — Tokenization

**Level:** Intermediate  
**Goal:** Understand how raw text becomes integer token ids — character level, Byte-Pair Encoding (BPE), and `tiktoken`.

## Theory

### Why not characters / words?

| Unit | Pros | Cons |
|------|------|------|
| Characters | Tiny vocab (~100) | Long sequences |
| Words | Short sequences | Huge vocab, OOV problem |
| Subwords (BPE) | Balanced | Need a trained tokenizer |

Modern LLMs use **subword** tokenizers (BPE, Unigram, WordPiece).

### Byte-Pair Encoding (intuition)

1. Start with a vocabulary of bytes / characters  
2. Repeatedly merge the most frequent adjacent pair  
3. Stop after `N` merges  

Encoding greedily applies merges; decoding expands tokens back to text.

### Special tokens

- `<|endoftext|>` / `eos` — end of document  
- `pad`, `bos`, `unk` — depending on tokenizer  

For causal LM training you often pack documents separated by `eos`.

### tiktoken

OpenAI’s fast BPE library. GPT-2 / GPT-4 encodings are available as named presets (`gpt2`, `cl100k_base`, …).

## How to use

```bash
cd sessions/08_tokenization
python main.py
```

If `tiktoken` is not installed, the script still runs the pure-Python mini-BPE demo.

```bash
pip install tiktoken   # optional but recommended
```

## Exercises

1. Train mini-BPE with more merges and inspect the longest tokens.
2. Compare character length vs BPE length on the same paragraph.
3. Encode → decode a Unicode string and assert round-trip equality.

## Next

→ [Session 09 — Data Pipelines](../09_data_pipelines/)
