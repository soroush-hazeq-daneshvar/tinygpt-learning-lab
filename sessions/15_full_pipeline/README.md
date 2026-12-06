# Session 15 — Full Pipeline Capstone

**Level:** Capstone  
**Goal:** Run an **end-to-end LLM mini-project**: prepare data → train MiniGPT → evaluate → generate → save/load checkpoint.

## What this session ties together

| Stage | From session |
|-------|----------------|
| Model | 05–07 |
| Data | 08–09 |
| Optim & schedule | 10 |
| Metrics | 13 |
| Checkpointing | `lib/train_utils` |

Optional extensions you already know how to add: LoRA (11), DDP (12), preference tuning (14).

## How to use

### Option A — session script

```bash
# From repo root
python sessions/15_full_pipeline/main.py --max-iters 300
python sessions/15_full_pipeline/main.py --generate-only --checkpoint checkpoints/capstone.pt --prompt "Once upon a time"
```

### Option B — project entry point

```bash
python scripts/train_llm.py --max-iters 800 --device auto
python scripts/train_llm.py --generate "Once upon a time" --checkpoint checkpoints/minigpt_final.pt
```

### Useful flags

| Flag | Meaning |
|------|---------|
| `--device` | `auto` / `cpu` / `cuda` / `mps` |
| `--n-layer` | Transformer depth |
| `--n-embd` | Model width |
| `--block-size` | Context length |
| `--max-iters` | Optimization steps |
| `--corpus` | Path to a UTF-8 text file (optional) |

## Expected outputs

1. Training logs with loss + LR  
2. Checkpoint under `checkpoints/`  
3. Val CE / perplexity  
4. A generated sample printed to the terminal  

## Exercises (capstone)

1. Point `--corpus` at a book (Project Gutenberg `.txt`) and train longer.  
2. Sweep `n_embd ∈ {64,128,256}` and plot val PPL.  
3. Add LoRA after a pretrained checkpoint (Session 11).  
4. Export a short write-up of hyperparameters that worked on your machine.

## Congratulations

You now have a **complete mental model + codebase** for how modern LLM training works — from tensors to transformers to fine-tuning ideas. Keep scaling compute, data quality, and evaluation rigor from here.
