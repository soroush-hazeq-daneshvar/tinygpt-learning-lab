"""Session 07 — GPT from Scratch (MiniGPT train + generate)

Run from repo root:
    python sessions/07_gpt_from_scratch/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import MiniGPTConfig, TrainConfig
from lib.data import CharDataset, get_batch, make_demo_corpus, train_val_split
from lib.model import MiniGPT
from lib.train_utils import estimate_loss, get_lr, pick_device, save_checkpoint, seed_everything


def main() -> None:
    print("Session 07 — GPT from Scratch\n")
    seed_everything(42)
    device = pick_device("auto")
    print(f"device: {device}")

    text = make_demo_corpus(ROOT / "data" / "demo_corpus.txt", repeats=60)
    block_size = 64
    ds = CharDataset(text, block_size=block_size)
    data = ds.data
    train_data, val_data = train_val_split(data, 0.9)

    model_cfg = MiniGPTConfig(
        vocab_size=ds.vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
    )
    train_cfg = TrainConfig(
        batch_size=16,
        learning_rate=3e-3,
        max_iters=400,
        warmup_iters=20,
        min_lr=3e-4,
        eval_interval=100,
        eval_iters=20,
        log_interval=50,
        device=device,
        out_dir=str(ROOT / "checkpoints"),
    )

    model = MiniGPT(model_cfg).to(device)
    print(f"params: {model.count_parameters():,}")
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, betas=train_cfg.betas)

    model.train()
    for it in range(train_cfg.max_iters):
        lr = get_lr(it, train_cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, train_cfg.batch_size, block_size, device)

        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        opt.step()

        if it % train_cfg.log_interval == 0 or it == train_cfg.max_iters - 1:
            print(f"iter {it:4d} | loss {loss.item():.4f} | lr {lr:.2e}")

        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, train_cfg, block_size)
            print(f"  eval | train {losses['train']:.4f} | val {losses['val']:.4f}")

    ckpt = Path(train_cfg.out_dir) / "session07_minigpt.pt"
    save_checkpoint(ckpt, model, opt, extra={"itos": ds.itos, "stoi": ds.stoi})

    # Generate
    model.eval()
    prompt = "Once upon a time"
    idx = ds.encode(prompt).unsqueeze(0).to(device)
    out = model.generate(idx, max_new_tokens=120, temperature=0.8, top_k=20)[0]
    print("\n--- generation ---")
    print(ds.decode(out.cpu()))
    print("------------------")
    print("\nDone. Continue to Session 08.")


if __name__ == "__main__":
    main()
