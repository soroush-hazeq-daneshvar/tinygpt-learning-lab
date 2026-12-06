"""Build one interactive Jupyter notebook for every curriculum session."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "sessions"

LESSONS = [
    ("00_training_basics", "Training Basics", "Understand the optimization loop, loss, gradients, and train/validation."),
    ("01_tensors_and_autograd", "Tensors & Autograd", "Use tensors, shapes, broadcasting, and automatic differentiation."),
    ("02_neural_networks", "Neural Networks", "Build modules, train a classifier, and use train/eval modes."),
    ("03_training_loop", "Training Loop", "Practice supervised loops, mini language models, and gradient accumulation."),
    ("04_embeddings_and_nlp", "Embeddings & NLP", "Learn token and positional representations and cosine similarity."),
    ("05_attention_mechanism", "Attention Mechanism", "Implement scaled dot-product and causal multi-head attention."),
    ("06_transformer_block", "Transformer Block", "Combine residual paths, attention, normalization, and feed-forward layers."),
    ("07_gpt_from_scratch", "GPT from Scratch", "Train and sample from a compact decoder-only language model."),
    ("08_tokenization", "Tokenization", "Compare character tokenization, mini-BPE, and GPT-2 style BPE."),
    ("09_data_pipelines", "Data Pipelines", "Build train/validation splits, packed datasets, and random-crop batches."),
    ("10_optimizers_schedulers", "Optimizers & Schedulers", "Configure AdamW, warmup/cosine decay, parameter groups, and clipping."),
    ("11_lora_finetuning", "LoRA Fine-tuning", "Add low-rank adapters and compare trainable parameter counts."),
    ("12_distributed_training", "Distributed Training", "Understand all-reduce and run a real DDP demo with torchrun."),
    ("13_evaluation_metrics", "Evaluation Metrics", "Measure perplexity, entropy, and generated-text repetition."),
    ("14_rlhf_basics", "RLHF Basics", "Explore reward modeling, preference losses, DPO, and KL penalties."),
    ("15_full_pipeline", "Full Pipeline", "Connect data, training, evaluation, checkpoints, and generation."),
]

PROJECTS = {
    "00_training_basics": "Train a quadratic or sine-function regressor, plot losses, and explain under/overfitting.",
    "01_tensors_and_autograd": "Use only PyTorch tensors to implement and verify gradients for a small expression.",
    "02_neural_networks": "Build a character classifier with `nn.Embedding`, pooling, MLP, and dropout.",
    "03_training_loop": "Train a regression model with gradient accumulation and report a held-out MSE.",
    "04_embeddings_and_nlp": "Create learned embeddings for a small category list and retrieve nearest neighbors.",
    "05_attention_mechanism": "Implement causal attention and verify no key above the diagonal participates.",
    "06_transformer_block": "Build a pre-norm block and compare gradient norms with and without residual paths.",
    "07_gpt_from_scratch": "Train MiniGPT on a custom short text and save a continuation for a chosen prompt.",
    "08_tokenization": "Train mini-BPE on a small corpus and compare character/BPE token counts.",
    "09_data_pipelines": "Implement packed and random-crop datasets, then benchmark batch throughput.",
    "10_optimizers_schedulers": "Compare AdamW schedules and weight-decay parameter groups on a toy model.",
    "11_lora_finetuning": "Wrap one linear layer with LoRA and prove the merge equals the adapted forward pass.",
    "12_distributed_training": "Launch the DDP example on two processes and report synchronized final losses.",
    "13_evaluation_metrics": "Add perplexity, repetition ratio, and entropy evaluation to a trained model.",
    "14_rlhf_basics": "Create one preferred/rejected text pair and train a tiny Bradley-Terry reward model.",
    "15_full_pipeline": "Train, evaluate, checkpoint, reload, and generate text from a real `.txt` corpus.",
}


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    }


def build_notebook(folder: str, title: str, goal: str) -> dict:
    session_dir = SESSIONS / folder
    readme = session_dir / "README.md"
    readme_exists = readme.is_file()

    cells = [
        markdown(
            f"# Session {folder[:2]} — {title}\n\n"
            f"**Goal:** {goal}\n\n"
            "Run cells in order. Edit the marked TODO cells, then use the final project check "
            "to confirm the concept before moving to the next session."
        ),
        code(
            "import sys\n"
            "from pathlib import Path\n\n"
            "repo = next(\n"
            "    (p for p in [Path.cwd(), *Path.cwd().parents]\n"
            "     if (p / 'lib').is_dir() and (p / 'sessions').is_dir()),\n"
            "    None,\n"
            ")\n"
            "if repo is None:\n"
            "    raise RuntimeError('Open this notebook inside the project directory')\n"
            "sys.path.insert(0, str(repo))\n\n"
            "import torch\n"
            "print('PyTorch:', torch.__version__)\n"
            "print('Device:', 'cuda' if torch.cuda.is_available() else 'mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu')"
        ),
        markdown(
            "## Lesson walkthrough\n\n"
            "The next cell executes the repository lesson for this session. "
            "This is also runnable outside Jupyter; the notebook adds explanations and checks."
        ),
        code(
            f"lesson = repo / 'sessions' / '{folder}' / 'main.py'\n"
            "if not lesson.is_file():\n"
            "    raise FileNotFoundError(lesson)\n"
            "print('Running:', lesson)\n"
            "import runpy\n"
            "runpy.run_path(str(lesson), run_name='lesson_demo')"
        ),
        markdown(
            "## Concept check\n\n"
            "Complete the TODO in the next cell. Use assertions instead of printing "
            "only: a passing assertion is evidence that the implementation works."
        ),
        code(
            "# TODO: Complete one small exercise for this session.\n"
            "# Notebook starter: demonstrate that the session's main concept works.\n"
            "assert torch.is_tensor(torch.tensor([1.0, 2.0]))\n"
            "print('Starter concept check passed')"
        ),
        markdown(
            "## Session project\n\n"
            f"**{PROJECTS[folder]}**\n\n"
            "Document your assumptions, implementation, result, and one limitation."
        ),
        code(
            "# TODO: Implement your project here.\n"
            "project_result = None\n"
            "assert project_result is not None, 'Replace project_result with a real result'\n"
            "print(project_result)"
        ),
        markdown(
            "## Final review\n\n"
            "- [ ] I ran the lesson without errors.\n"
            "- [ ] I explained the key tensors or model components aloud.\n"
            "- [ ] I completed the concept check.\n"
            "- [ ] I implemented the project and recorded one limitation.\n"
            "- [ ] I can explain how this session connects to the next session.\n"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    for folder, title, goal in LESSONS:
        notebook = build_notebook(folder, title, goal)
        path = SESSIONS / folder / "lesson.ipynb"
        path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
        print(f"Created {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
