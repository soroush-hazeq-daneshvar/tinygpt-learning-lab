#!/usr/bin/env python3
"""Project-wide MiniGPT training / generation entry point.

Examples:
    python scripts/train_llm.py --max-iters 800 --device auto
    python scripts/train_llm.py --generate "Hello" --checkpoint checkpoints/minigpt_final.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig, TrainConfig
from lib.data import (
    CharDataset,
    TextFileDataset,
    get_batch,
    make_demo_corpus,
    train_val_split,
)
from lib.model import MiniGPT
from lib.train_utils import (
    estimate_loss,
    checkpoint_metadata,
    get_lr,
    get_torch_dtype,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train or sample from MiniGPT")
    p.add_argument("--corpus", type=str, default="")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-iters", type=int, default=1000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "minigpt_final.pt"),
    )
    p.add_argument("--generate", type=str, default="", help="If set, only generate with this prompt")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
    )
    return p.parse_args()


def load_corpus(args: argparse.Namespace) -> CharDataset:
    if args.corpus:
        path = Path(args.corpus)
        if not path.is_file():
            raise FileNotFoundError(path)
        return TextFileDataset(path, args.block_size)
    text = make_demo_corpus(ROOT / "data" / "demo_corpus.txt", repeats=100)
    return CharDataset(text, args.block_size)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = pick_device(args.device)
    dtype = get_torch_dtype(args.dtype)
    print(f"[train_llm] device={device} dtype={args.dtype}")
    ds = load_corpus(args)
    train_data, val_data = train_val_split(ds.data, 0.9)
    if len(train_data) <= args.block_size or len(val_data) <= args.block_size:
        raise ValueError(
            "Training corpus is too short for block_size. "
            "Add more text or reduce --block-size."
        )

    model_cfg = MiniGPTConfig(
        vocab_size=ds.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        min_lr=args.lr / 10,
        max_iters=args.max_iters,
        warmup_iters=min(max(50, args.max_iters // 20), args.max_iters),
        eval_interval=max(100, args.max_iters // 10),
        eval_iters=50,
        log_interval=50,
        device=device,
        dtype=args.dtype,
        seed=args.seed,
        out_dir=str(Path(args.checkpoint).parent),
    )

    model = MiniGPT(model_cfg).to(device=device, dtype=dtype)
    print(f"[train_llm] params={model.count_parameters():,} vocab={ds.vocab_size}")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=train_cfg.betas,
        weight_decay=train_cfg.weight_decay,
    )

    best_val = float("inf")
    model.train()
    for it in range(train_cfg.max_iters):
        lr = get_lr(it, train_cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = get_batch(
            train_data,
            train_cfg.batch_size,
            args.block_size,
            device,
        )

        _, loss = model(x, y)
        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at step {it}; reduce learning rate or gradient clip."
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        opt.step()

        if it % train_cfg.log_interval == 0 or it == train_cfg.max_iters - 1:
            print(f"iter {it:5d} | loss {loss.item():.4f} | lr {lr:.2e}")

        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, train_cfg, args.block_size)
            print(
                f"  eval | train {losses['train']:.4f} (ppl {math.exp(losses['train']):.2f}) "
                f"| val {losses['val']:.4f} (ppl {math.exp(losses['val']):.2f})"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(
                    args.checkpoint,
                    model,
                    opt,
                    extra={
                        "itos": ds.itos,
                        "stoi": ds.stoi,
                        "best_val": best_val,
                        "step": it,
                        "train_config": train_cfg.to_dict(),
                    },
                    training_state={"step": it},
                )

    # Generate from the best validation checkpoint, not the final noisy state.
    best_model = load_checkpoint(args.checkpoint, device=device)
    ckpt = checkpoint_metadata(args.checkpoint, device=device)
    _generate(
        best_model,
        ckpt["extra"]["stoi"],
        {int(k): v for k, v in ckpt["extra"]["itos"].items()},
        "Once upon a time",
        args,
        device,
    )


def _generate(model, stoi, itos, prompt, args, device) -> None:
    model.eval()
    ids = [stoi[c] for c in prompt if c in stoi] or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )[0]
    try:
        text = "".join(itos[int(i)] for i in out.cpu().tolist())
    except KeyError as exc:
        raise ValueError(
            f"Checkpoint vocabulary is missing token id {exc.args[0]}"
        ) from exc
    print("\n========== GENERATION ==========")
    print(text)
    print("================================\n")


def generate_only(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = checkpoint_metadata(ckpt_path, device=device)
    model = load_checkpoint(ckpt_path, device=device)
    stoi = ckpt["extra"]["stoi"]
    itos = {int(k): v for k, v in ckpt["extra"]["itos"].items()}
    _generate(model, stoi, itos, args.generate, args, device)


def main() -> None:
    args = parse_args()
    if args.generate:
        generate_only(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
