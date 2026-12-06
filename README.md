# TinyGPT Learning Lab

An interactive, beginner-to-advanced PyTorch course that teaches the ideas behind language-model training by building a tiny GPT from scratch.

> **Learning project:** this repository is for education and small experiments. Its character-level MiniGPT is intentionally small and is not a production LLM.

**New here?** Start with the [complete user manual](docs/USER_GUIDE.md), covering setup, notebooks, sessions, training, generation, tests, troubleshooting, and publishing to GitHub.

## What you will build

By the end you will have:

- A solid PyTorch foundation (tensors, autograd, `nn.Module`, training loops)
- A **GPT-style transformer** written from scratch
- Tokenization, data pipelines, optimizers, and schedulers
- **LoRA** fine-tuning and an intro to distributed training
- Evaluation metrics, a simple RLHF sketch, and a **full end-to-end training program**

## Quick start

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the core lessons + notebooks
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional: install test/lint tools for contributing
python -m pip install -r requirements-dev.txt

# 3. Run the first lesson from the repository root
python sessions/00_training_basics/main.py

# Or open its interactive notebook
jupyter notebook sessions/00_training_basics/lesson.ipynb

# 4. Run a small CPU training test
python scripts/train_llm.py --max-iters 100 --device cpu
```

For available training and generation options, run `python scripts/train_llm.py --help`.
CPU works for every lesson; CUDA or Apple MPS can speed up larger experiments.
The core requirements deliberately stay small. Optional tokenizer, PEFT, Hugging Face,
and experiment-tracking integrations live in `requirements-optional.txt`.

## Curriculum map

| #   | Session                                                       | Level        | Topics                           |
| --- | ------------------------------------------------------------- | ------------ | -------------------------------- |
| 00  | [Training Basics](sessions/00_training_basics/)               | Beginner     | Loss, gradients, train/validation |
| 01  | [Tensors & Autograd](sessions/01_tensors_and_autograd/)       | Beginner     | Tensors, ops, gradients          |
| 02  | [Neural Networks](sessions/02_neural_networks/)               | Beginner     | `nn.Module`, layers, activations |
| 03  | [Training Loop](sessions/03_training_loop/)                   | Beginner     | Loss, optimizers, backprop loop  |
| 04  | [Embeddings & NLP](sessions/04_embeddings_and_nlp/)           | Intermediate | Word / positional embeddings     |
| 05  | [Attention](sessions/05_attention_mechanism/)                 | Intermediate | Scaled dot-product, multi-head   |
| 06  | [Transformer Block](sessions/06_transformer_block/)           | Intermediate | FFN, residual, LayerNorm         |
| 07  | [GPT from Scratch](sessions/07_gpt_from_scratch/)             | Intermediate | Full decoder-only LM             |
| 08  | [Tokenization](sessions/08_tokenization/)                     | Intermediate | BPE, tiktoken, vocab             |
| 09  | [Data Pipelines](sessions/09_data_pipelines/)                 | Intermediate | Datasets, packing, loaders       |
| 10  | [Optimizers & Schedulers](sessions/10_optimizers_schedulers/) | Advanced     | AdamW, warmup, cosine decay      |
| 11  | [LoRA Fine-tuning](sessions/11_lora_finetuning/)              | Advanced     | Parameter-efficient FT           |
| 12  | [Distributed Training](sessions/12_distributed_training/)     | Advanced     | DDP concepts & demo              |
| 13  | [Evaluation](sessions/13_evaluation_metrics/)                 | Advanced     | Perplexity, generation quality   |
| 14  | [RLHF Basics](sessions/14_rlhf_basics/)                       | Advanced     | Reward model, preference loss    |
| 15  | [Full Pipeline](sessions/15_full_pipeline/)                   | Capstone     | Train → eval → generate          |

## Project layout

```
.
├── README.md
├── requirements.txt
├── lib/                    # Shared building blocks reused by later sessions
│   ├── config.py
│   ├── model.py            # MiniGPT
│   ├── data.py
│   └── train_utils.py
├── scripts/
│   └── train_llm.py        # One-command training entry point
├── sessions/               # 16 self-contained lessons
├── data/                   # Sample / downloaded corpora
└── checkpoints/            # Saved model weights
```

## How each session is organized

Every session folder contains:

1. **`README.md`** — goals, theory, diagrams in text, “How to use”
2. **`main.py`** (or focused modules) — runnable lesson code with comments
3. Optional helpers / configs for that session only

Each session also includes `lesson.ipynb`, an interactive notebook with runnable lesson code,
concept checks, TODO exercises, and a final project prompt. Project descriptions are
collected in [PROJECTS.md](PROJECTS.md).

Recommended order: **00 → 15**. Session 00 introduces the training loop and terminology; Sessions 07+ assume the transformer pieces from 05–06.

## Suggested study pace

- **Week 1:** Sessions 00–04 (training basics + PyTorch + embeddings)
- **Week 2:** Sessions 05–08 (attention → GPT → tokens)
- **Week 3:** Sessions 09–12 (scale & fine-tune)
- **Week 4:** Sessions 13–15 (eval, RLHF, full pipeline)

## Hardware notes

| Setup | What works well |
|-------|-----------------|
| CPU only | All demos; keep model tiny (`n_embd=128`, few steps) |
| Apple Silicon (MPS) | Sessions 07–15 with moderate size |
| NVIDIA GPU | Full pipeline + LoRA at comfortable speed |

## License & intent

**Project name:** TinyGPT Learning Lab  
**Suggested GitHub repository name:** `tinygpt-learning-lab`

This project is released under the [MIT License](LICENSE). You may use, copy,
modify, and distribute the project in accordance with its terms. The license
applies to this repository's software and documentation; datasets, model
checkpoints, and other third-party materials may have separate terms. Check
their sources and permissions before reusing or redistributing them. See the
[GitHub publishing guide](docs/USER_GUIDE.md#publishing-this-project-to-github).
