# TinyGPT Learning Lab

**An interactive, beginner-to-advanced PyTorch course that teaches the ideas behind language-model training by building a tiny GPT from scratch.**

> This is an educational project. The character-level MiniGPT is intentionally small and is **not** a production LLM. You will understand how modern language models work — not ship the next ChatGPT.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)

**New here?** Start with the complete [User Guide](docs/USER_GUIDE.md) — setup, notebooks, training, generation, tests, troubleshooting, and publishing tips.

---

## What you will build

By the end of the 16 sessions you will have:

- A solid PyTorch foundation (tensors, autograd, `nn.Module`, training loops)
- A **GPT-style decoder-only transformer** written from scratch
- Character-level tokenization, data pipelines, optimizers, and learning-rate schedules
- **LoRA** fine-tuning and an introduction to distributed training (DDP)
- Evaluation metrics (perplexity, etc.), a simple RLHF / preference-learning sketch
- A complete end-to-end train → evaluate → generate → checkpoint pipeline

---

## Quick start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install core dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional: tests & linting
python -m pip install -r requirements-dev.txt

# Optional: tiktoken, PEFT, Hugging Face, plotting, experiment tracking
python -m pip install -r requirements-optional.txt

# 3. Run the first lesson
python sessions/00_training_basics/main.py

# Or open the interactive notebook
jupyter notebook sessions/00_training_basics/lesson.ipynb

# 4. Smoke-test a tiny training run on CPU
python scripts/train_llm.py --max-iters 100 --device cpu
```

CPU is enough for every lesson. CUDA or Apple MPS speeds up the larger experiments.  
See `python scripts/train_llm.py --help` for all training and generation options.

---

## Curriculum map

| #  | Session                        | Level        | Core topics                              |
|----|--------------------------------|--------------|------------------------------------------|
| 00 | [Training Basics](sessions/00_training_basics) | Beginner     | Loss, gradients, train / validation      |
| 01 | [Tensors & Autograd](sessions/01_tensors_and_autograd) | Beginner     | Tensors, ops, gradients                  |
| 02 | [Neural Networks](sessions/02_neural_networks) | Beginner     | `nn.Module`, layers, activations         |
| 03 | [Training Loop](sessions/03_training_loop) | Beginner     | Optimizers, backprop loop                |
| 04 | [Embeddings & NLP](sessions/04_embeddings_and_nlp) | Intermediate | Word & positional embeddings             |
| 05 | [Attention](sessions/05_attention_mechanism) | Intermediate | Scaled dot-product, multi-head, causal   |
| 06 | [Transformer Block](sessions/06_transformer_block) | Intermediate | FFN, residual, LayerNorm                 |
| 07 | [GPT from Scratch](sessions/07_gpt_from_scratch) | Intermediate | Full decoder-only language model         |
| 08 | [Tokenization](sessions/08_tokenization) | Intermediate | Character, BPE, vocab                    |
| 09 | [Data Pipelines](sessions/09_data_pipelines) | Intermediate | Datasets, packing, loaders               |
| 10 | [Optimizers & Schedulers](sessions/10_optimizers_schedulers) | Advanced     | AdamW, warmup, cosine decay              |
| 11 | [LoRA Fine-tuning](sessions/11_lora_finetuning) | Advanced     | Parameter-efficient fine-tuning          |
| 12 | [Distributed Training](sessions/12_distributed_training) | Advanced     | DDP concepts & demo                      |
| 13 | [Evaluation](sessions/13_evaluation_metrics) | Advanced     | Perplexity, generation quality           |
| 14 | [RLHF Basics](sessions/14_rlhf_basics) | Advanced     | Reward model, preference loss            |
| 15 | [Full Pipeline](sessions/15_full_pipeline) | Capstone     | Train → eval → generate                  |

**Recommended order:** 00 → 15. Session 00 introduces the basic training loop; sessions 07+ assume the transformer pieces from 05–06.

### Suggested study pace

- **Week 1:** Sessions 00–04 (training basics + PyTorch + embeddings)
- **Week 2:** Sessions 05–08 (attention → GPT → tokens)
- **Week 3:** Sessions 09–12 (data, optimizers, LoRA, distributed)
- **Week 4:** Sessions 13–15 (evaluation, RLHF sketch, full pipeline)

Each session folder contains:
1. `README.md` — goals, theory, exercises
2. `main.py` — runnable lesson code
3. `lesson.ipynb` — interactive notebook with concept checks, TODOs, and a project prompt

Project ideas for every session are collected in [PROJECTS.md](PROJECTS.md).

---

## Project layout

```
.
├── README.md
├── PROJECTS.md
├── docs/
│   └── USER_GUIDE.md          # Full setup, training, troubleshooting & publishing guide
├── lib/                       # Shared building blocks
│   ├── config.py              # MiniGPTConfig, TrainConfig
│   ├── model.py               # MiniGPT (GPT-2 style)
│   ├── data.py                # CharDataset, batching helpers
│   └── train_utils.py         # LR schedule, checkpointing, device helpers
├── scripts/
│   └── train_llm.py           # One-command train / generate entry point
├── sessions/                  # 16 self-contained lessons
├── data/                      # Sample / demo corpora
├── checkpoints/               # Saved model weights
├── tests/                     # Unit & regression tests
└── tools/                     # Notebook builder, etc.
```

---

## Hardware notes

| Setup              | What works well                                      |
|--------------------|------------------------------------------------------|
| CPU only           | All demos; keep model tiny (`n_embd=64–128`, few steps) |
| Apple Silicon (MPS)| Sessions 07–15 at moderate size                      |
| NVIDIA GPU         | Full pipeline + LoRA at comfortable speed            |

---

## License & intent

**MIT License** — see [LICENSE](LICENSE).

You may use, copy, modify, and distribute the project freely under the terms of the MIT License.  
Datasets, model checkpoints, and third-party materials may have separate terms — always check their sources before redistributing.

This repository exists to help people **understand** how language models are trained.  
It is deliberately small, transparent, and educational.

---

## Contributing / next steps

- Run the test suite: `python -m pytest -q`
- Lint: `python -m ruff check .`
- Rebuild notebooks after changing the builder: `python tools/build_notebooks.py`

Questions, issues, or improvements are welcome. Happy learning!
