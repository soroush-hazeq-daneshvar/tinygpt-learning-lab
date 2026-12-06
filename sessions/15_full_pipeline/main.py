"""Session 15 — Full Pipeline Capstone

Train → evaluate → generate → checkpoint.

Examples:
    python sessions/15_full_pipeline/main.py --max-iters 500
    python sessions/15_full_pipeline/main.py --generate-only --checkpoint checkpoints/capstone.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig, TrainConfig
from lib.data import CharDataset, TextFileDataset, get_batch, make_demo_corpus, train_val_split
from lib.model import MiniGPT
from lib.train_utils import (
    estimate_loss,
    checkpoint_metadata,
    get_torch_dtype,
    get_lr,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Session 15 — MiniGPT full pipeline")
    p.add_argument("--corpus", type=str, default="", help="Optional UTF-8 text file")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-iters", type=int, default=600)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints" / "capstone.pt"))
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--prompt", type=str, default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    return p.parse_args()


def build_dataset(args: argparse.Namespace) -> CharDataset:
    if args.corpus:
        return TextFileDataset(args.corpus, args.block_size)
    text = make_demo_corpus(ROOT / "data" / "demo_corpus.txt", repeats=80)
    return CharDataset(text, args.block_size)


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = pick_device(args.device)
    dtype = get_torch_dtype(args.dtype)
    print(f"device: {device} | dtype: {args.dtype}")
    ds = build_dataset(args)
    train_data, val_data = train_val_split(ds.data, 0.9)
    if len(train_data) <= args.block_size or len(val_data) <= args.block_size:
        raise ValueError("Corpus is too short for block_size")

    model_cfg = MiniGPTConfig(
        vocab_size=ds.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=0.1,
    )
    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_lr=args.lr / 10,
        max_iters=args.max_iters,
        warmup_iters=min(max(20, args.max_iters // 20), args.max_iters),
        eval_interval=max(50, args.max_iters // 10),
        eval_iters=30,
        log_interval=25,
        device=device,
        dtype=args.dtype,
        seed=args.seed,
        out_dir=str(Path(args.checkpoint).parent),
    )

    model = MiniGPT(model_cfg).to(device=device, dtype=dtype)
    print(f"vocab={ds.vocab_size} | params={model.count_parameters():,}")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=train_cfg.betas,
        weight_decay=train_cfg.weight_decay,
    )

    model.train()
    best_val = float("inf")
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
                        "prompt_default": args.prompt,
                        "best_val": best_val,
                    },
                    training_state={"step": it},
                )

    best_model = load_checkpoint(args.checkpoint, device=device)
    generate_from_model(best_model, ds, args, device)


def generate_from_model(model: MiniGPT, ds: CharDataset, args: argparse.Namespace, device: str) -> None:
    model.eval()
    # Prompt may contain chars unseen if custom corpus — filter safely
    ids = []
    for ch in args.prompt:
        if ch in ds.stoi:
            ids.append(ds.stoi[ch])
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=args.max_new_tokens, temperature=0.8, top_k=40)[0]
    print("\n========== GENERATION ==========")
    print(ds.decode(out.cpu()))
    print("================================\n")


def generate_only(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    model = load_checkpoint(args.checkpoint, device=device)
    ckpt = checkpoint_metadata(args.checkpoint, device=device)
    itos = {int(k): v for k, v in ckpt["extra"]["itos"].items()}
    stoi = ckpt["extra"]["stoi"]

    class _DS:
        pass

    ds = _DS()
    ds.itos = itos
    ds.stoi = stoi
    ds.decode = lambda ids: "".join(itos[int(i)] for i in ids.tolist())
    generate_from_model(model, ds, args, device)  # type: ignore[arg-type]


def main() -> None:
    args = parse_args()
    print("Session 15 — Full Pipeline Capstone\n")
    if args.generate_only:
        generate_only(args)
    else:
        train(args)
    print("Capstone complete. Use scripts/train_llm.py for the project-wide entry point.")


if __name__ == "__main__":
    main()
