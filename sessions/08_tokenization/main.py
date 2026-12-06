"""Session 08 — Tokenization (char, mini-BPE, tiktoken)

Run:
    python main.py
"""

from __future__ import annotations

import collections
from typing import Dict, List, Tuple


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ---------------------------------------------------------------------------
# Mini BPE (educational — not production-fast)
# ---------------------------------------------------------------------------

def get_stats(ids: List[int]) -> collections.Counter:
    pairs: collections.Counter = collections.Counter()
    for a, b in zip(ids, ids[1:]):
        pairs[(a, b)] += 1
    return pairs


def merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    out: List[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, num_merges: int = 50) -> tuple[List[int], Dict[Tuple[int, int], int], Dict[int, bytes]]:
    raw = text.encode("utf-8")
    ids = list(raw)
    merges: Dict[Tuple[int, int], int] = {}
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256

    for _ in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = stats.most_common(1)[0][0]
        ids = merge(ids, pair, next_id)
        merges[pair] = next_id
        vocab[next_id] = vocab[pair[0]] + vocab[pair[1]]
        next_id += 1

    return ids, merges, vocab


def encode_bpe(text: str, merges: Dict[Tuple[int, int], int]) -> List[int]:
    ids = list(text.encode("utf-8"))
    while True:
        stats = get_stats(ids)
        # Pick mergeable pair with smallest new-id (earliest merge)
        candidates = {p: merges[p] for p in stats if p in merges}
        if not candidates:
            break
        pair = min(candidates, key=candidates.get)
        ids = merge(ids, pair, merges[pair])
    return ids


def decode_bpe(ids: List[int], vocab: Dict[int, bytes]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


def demo_char() -> None:
    section("1. Character-level tokenization")
    text = "Hello LLM!"
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = [stoi[c] for c in text]
    print("text:", text)
    print("vocab:", len(chars), chars)
    print("ids:", ids)


def demo_mini_bpe() -> None:
    section("2. Mini BPE train / encode / decode")
    # Mild repetition so merges learn subwords like "er", "est", "low" — not the whole line
    corpus = (
        "low low low lower lower lowest newest newer newer new "
        "wide wider widest narrow narrower narrowest "
    ) * 5
    compressed, merges, vocab = train_bpe(corpus, num_merges=40)
    print(f"bytes in corpus: {len(corpus.encode())} → tokens after BPE train pass: {len(compressed)}")
    print(f"merges learned: {len(merges)} | vocab size: {len(vocab)}")

    sample = "newest lower"
    ids = encode_bpe(sample, merges)
    roundtrip = decode_bpe(ids, vocab)
    print(f"encode '{sample}' → {ids}  ({len(sample.encode())} bytes → {len(ids)} tokens)")
    print(f"decode → '{roundtrip}' | ok={roundtrip == sample}")

    # Show compact merged tokens (2–8 bytes) — typical subwords
    mid_tokens = sorted(
        (
            (i, tok)
            for i, tok in vocab.items()
            if 2 <= len(tok) <= 8 and tok.isascii()
        ),
        key=lambda x: -len(x[1]),
    )[:12]
    print("sample subword tokens:", [t.decode("utf-8", "replace") for _, t in mid_tokens])


def demo_tiktoken() -> None:
    section("3. tiktoken (GPT-2 encoding)")
    try:
        import tiktoken
    except ImportError:
        print("tiktoken not installed — skip.  pip install tiktoken")
        return

    enc = tiktoken.get_encoding("gpt2")
    text = "Language models predict the next token."
    ids = enc.encode(text)
    print("text:", text)
    print("n_tokens:", len(ids), "| ids:", ids)
    print("decoded:", enc.decode(ids))
    print("vocab size:", enc.n_vocab)


def compare_lengths() -> None:
    section("4. Char vs BPE length comparison")
    # Diverse text so BPE learns subwords instead of one giant token
    train_text = (
        "Attention is all you need for transformers and language models. "
        "Scaled dot product attention uses queries keys and values. "
        "Gradient descent updates weights to reduce cross entropy. "
    ) * 8
    text = "Attention is all you need for transformers and language models."
    _, merges, _ = train_bpe(train_text, num_merges=80)
    bpe_len = len(encode_bpe(text, merges))
    print(f"chars: {len(text)} | bytes: {len(text.encode())} | mini-BPE tokens: {bpe_len}")
    try:
        import tiktoken
        gpt2_len = len(tiktoken.get_encoding("gpt2").encode(text))
        print(f"gpt2 BPE tokens: {gpt2_len}")
    except ImportError:
        pass


if __name__ == "__main__":
    print("Session 08 — Tokenization")
    demo_char()
    demo_mini_bpe()
    demo_tiktoken()
    compare_lengths()
    print("\nDone. Continue to Session 09.")
