# TinyGPT Learning Lab — User Manual

Welcome! This manual explains how to install the project, study each lesson, run the notebooks, train MiniGPT, and publish the project on GitHub.

## 1. What this project is

TinyGPT Learning Lab is a hands-on PyTorch course made of 16 sessions. It starts with training basics and works toward a small decoder-only GPT, fine-tuning ideas, evaluation, and an end-to-end training example.

The project has:

- A short explanation and runnable Python lesson for every session.
- A Jupyter notebook (`lesson.ipynb`) for every session.
- Concept checks and a project idea in each notebook.
- Shared model, data, and training helpers in `lib/`.
- A command-line training and generation program in `scripts/train_llm.py`.

**This is educational software, not a production LLM.** The default tokenizer is character-level and the demo corpus is small. A model trained here will produce toy output and cannot match a pretrained modern language model.

## 2. Requirements

- Python 3.10 or newer is recommended.
- PyTorch 2.1 or newer.
- A few gigabytes of free disk space for the environment and checkpoints.
- CPU is enough for the beginner lessons and smoke tests.
- CUDA or Apple MPS is optional and can speed up larger experiments.

PyTorch wheel availability varies by operating system and hardware. If installing all packages at once fails, install the correct PyTorch build for your platform from the official PyTorch installation selector first, then install the remaining requirements.

## 3. Install

Run commands from the **repository root** (the folder containing `README.md`).

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either follow your organization's guidance for local scripts or invoke `.venv\Scripts\python.exe` directly.

### Optional and contributor dependencies

The default requirements install the runtime and Jupyter notebook support. Install the
following only when needed:

```bash
# pytest and Ruff (recommended before submitting a change)
python -m pip install -r requirements-dev.txt

# tiktoken, PEFT, Hugging Face utilities, plotting, and experiment tools
python -m pip install -r requirements-optional.txt
```

### Check the installation

```bash
python --version
python -c "import torch; print(torch.__version__)"
python scripts/train_llm.py --help
```

If `python` points to another interpreter, activate `.venv` again or use its explicit Python executable.

## 4. Choose how to learn

### Interactive notebooks

From the repository root:

```bash
jupyter notebook
```

Open `sessions/00_training_basics/lesson.ipynb`. To open a specific notebook directly:

```bash
jupyter notebook sessions/00_training_basics/lesson.ipynb
```

Run cells from top to bottom. Each notebook has setup checks, the runnable lesson, a concept-check cell, a project prompt, and a final review checklist. Cells marked `TODO` or with a failing assertion are exercises; complete them, restart the kernel, then use **Run All**.

### Run lessons as Python scripts

Run from the repository root:

```bash
python sessions/00_training_basics/main.py
python sessions/01_tensors_and_autograd/main.py
```

Every session folder contains a `README.md` with the lesson's theory and commands. The Python script runs its demo; the notebook is the place to edit and explore.

### Recommended order

Follow Session 00 through Session 15. Sessions 07 onward rely on earlier material. Skip a session if you already know its concepts.

| Session | Topic |
|---|---|
| 00 | Training basics: loss, gradients, train and validation |
| 01 | Tensors and autograd |
| 02 | Neural networks and `nn.Module` |
| 03 | Training loops |
| 04 | Embeddings and NLP |
| 05 | Attention |
| 06 | Transformer blocks |
| 07 | GPT from scratch |
| 08 | Tokenization |
| 09 | Data pipelines |
| 10 | Optimizers and learning-rate schedules |
| 11 | LoRA fine-tuning |
| 12 | Distributed training |
| 13 | Evaluation metrics |
| 14 | RLHF and preference-learning basics |
| 15 | Full training pipeline |

## 5. Projects and effective study

See the [project catalog](../PROJECTS.md) for a project per session. For each one:

1. Run the example unchanged and note its output.
2. Predict what will happen before changing code.
3. Complete the notebook concept check.
4. Build the project in small steps and run it repeatedly.
5. Record the result, how to reproduce it, and one limitation.
6. Explain the core idea in your own words.

Prefer measurable checks: tensor shapes, a verified gradient, a loss threshold, a successful save/load round trip, or an attention mask with no future-position weights.

## 6. Train MiniGPT

The easiest supported entry point is `scripts/train_llm.py`. If `--corpus` is omitted, it creates and uses a small demo corpus.

### Quick CPU run

```bash
python scripts/train_llm.py \
  --max-iters 100 \
  --batch-size 8 \
  --block-size 64 \
  --n-layer 2 \
  --n-head 2 \
  --n-embd 64 \
  --device cpu \
  --checkpoint checkpoints/minigpt_demo.pt
```

The program prints training and validation loss/perplexity, saves the best validation checkpoint, and prints a generated sample. The demo corpus is deliberately tiny; this command checks that the pipeline works, not whether the model produces useful language.

### Train on a UTF-8 text file

Put a text file in `data/` (or use another path) and pass it with `--corpus`:

```bash
python scripts/train_llm.py \
  --corpus data/my_corpus.txt \
  --max-iters 1000 \
  --batch-size 16 \
  --block-size 128 \
  --n-layer 4 \
  --n-head 4 \
  --n-embd 128 \
  --device auto \
  --checkpoint checkpoints/my_model.pt
```

The corpus must be UTF-8. Character vocabulary is built from the corpus. It must be long enough that both training and validation splits contain more tokens than `block_size`.

### Common options

| Option | Purpose |
|---|---|
| `--corpus PATH` | UTF-8 text file; omit to use the demo corpus |
| `--max-iters N` | Number of optimizer updates |
| `--batch-size N` | Sequences per update |
| `--block-size N` | Context length in characters/tokens |
| `--n-layer N` | Transformer depth |
| `--n-head N` | Attention head count |
| `--n-embd N` | Hidden width; must be divisible by `n-head` |
| `--dropout P` | Dropout probability |
| `--lr RATE` | Peak learning rate |
| `--weight-decay RATE` | AdamW weight decay |
| `--device auto\|cpu\|cuda\|mps` | Device; `auto` prefers CUDA, then MPS, then CPU |
| `--dtype float32\|bfloat16\|float16` | Arithmetic dtype; `float32` is most compatible |
| `--seed N` | Random seed |
| `--checkpoint PATH` | Best validation checkpoint destination |
| `--max-new-tokens N` | Number of generated characters |
| `--temperature VALUE` | Sampling randomness; lower is more conservative |
| `--top-k N` | Sample from at most the N most likely next characters |

See the complete current option list:

```bash
python scripts/train_llm.py --help
```

### Generate from a saved checkpoint

Use the same checkpoint path used for training:

```bash
python scripts/train_llm.py \
  --generate "Once upon a time" \
  --checkpoint checkpoints/my_model.pt \
  --device cpu \
  --max-new-tokens 120
```

The checkpoint contains the character vocabulary. Checkpoints trained on different corpora may have incompatible vocabularies.

### Session 15 entry point

The capstone has its own training and generation-only options:

```bash
python sessions/15_full_pipeline/main.py \
  --max-iters 100 \
  --device cpu \
  --checkpoint checkpoints/capstone.pt
```

Generate from a Session 15 checkpoint:

```bash
python sessions/15_full_pipeline/main.py \
  --generate-only \
  --checkpoint checkpoints/capstone.pt \
  --prompt "Once upon a time" \
  --device cpu
```

## 7. Checkpoints, generated files, and data

- `checkpoints/` contains weights and optimizer state. Decide whether to track checkpoint files before committing.
- The default corpus is generated into `data/demo_corpus.txt`.
- Only commit corpus files you have permission to redistribute.
- Do not commit credentials, private datasets, or large files accidentally.
- To keep local weights out of Git, add `checkpoints/*.pt` to `.gitignore`.

Checkpoints use PyTorch serialization. The shared loader uses PyTorch's
`weights_only=True` tensor-only mode, but a checkpoint is still untrusted input: load
only files whose source and purpose you understand. A saved checkpoint records the
model configuration, weights, optional optimizer state, and optional `training_state`
(such as the completed step). `restore_checkpoint(...)` restores matching model and
optimizer instances so a training loop can continue from that saved state.

## 8. Distributed training (advanced)

DDP requires multiple worker processes. Do not run its script as plain Python:

```bash
torchrun --standalone --nproc_per_node=2 \
  sessions/12_distributed_training/ddp_train.py
```

On macOS/CPU the example uses Gloo. Supported NVIDIA systems use NCCL. Without distributed hardware or launch support, use the single-process concept demo:

```bash
python sessions/12_distributed_training/main.py
```

That demo simulates synchronization; it is not actual multi-GPU training.

## 9. Run tests and validate changes

From the repository root:

```bash
python -m pytest -q
python -m compileall -q lib scripts sessions tools tests
python -m ruff check .
```

The tests cover model and data behavior, checkpoint round trips, attention causality, and the structure of the session notebooks.

Regenerate notebooks after changing the notebook builder:

```bash
python tools/build_notebooks.py
```

## 10. Troubleshooting

### `ModuleNotFoundError: torch`

Activate the virtual environment and verify the interpreter:

```bash
source .venv/bin/activate
python -c "import sys, torch; print(sys.executable, torch.__version__)"
```

On Windows, activate `.venv\Scripts\Activate.ps1`. If PyTorch is not available for your platform, install an appropriate build from the official PyTorch installation selector, then install the remaining requirements.

### `jupyter: command not found`

Activate `.venv`, then run:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

### CUDA or MPS is unavailable

Use `--device cpu`. Forcing CUDA or MPS when unavailable intentionally produces an error.

### Corpus too short

Reduce `--block-size` or provide more text. Both training and validation splits must be longer than the context window.

### Model dimension error

Choose `--n-embd` divisible by `--n-head`, for example `--n-embd 64 --n-head 4`.

### Training loss is not improving

Try a smaller learning rate, check that the corpus is not empty or one repeated character, train for more steps, and compare validation loss. Do not judge success from one generated sample alone.

### Notebook displays `FileNotFoundError`

Open the notebook inside this repository. Its setup cell searches the current directory and parents for `lib/` and `sessions/`.

## 11. Publishing this project to GitHub

### Project and repository names

- **Project display name:** TinyGPT Learning Lab
- **Suggested repository slug:** `tinygpt-learning-lab`

GitHub repository names cannot contain spaces, so use the slug for the repository URL.

### Prepare the repository

1. Review what you plan to publish. Do not include private corpus data, credentials, personal information, or checkpoint files unless you intentionally want them public.
2. This repository includes a [`LICENSE`](../LICENSE) file with the MIT License for its software and documentation. Keep it in the repository when publishing. This license does not automatically cover datasets, model checkpoints, or other third-party materials; check their terms and permissions separately.
3. Optionally add a `.gitignore`:

```gitignore
.venv/
__pycache__/
.pytest_cache/
.ipynb_checkpoints/
checkpoints/*.pt
```

4. Run tests and inspect what will be committed:

```bash
python -m pytest -q
git status --short
```

### Create the first commit

If this folder is not already a Git repository:

```bash
git init
git add README.md docs/ PROJECTS.md requirements.txt lib scripts sessions tools tests learn data
git status --short
git commit -m "Create TinyGPT Learning Lab tutorial"
```

If Git needs your author identity, set it for this repository:

```bash
git config user.name "Your Name"
git config user.email "you@example.com"
```

### Connect GitHub and push

Create an empty GitHub repository named `tinygpt-learning-lab`, then add its URL:

```bash
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/tinygpt-learning-lab.git
git push -u origin main
```

If `origin` already exists, inspect it with `git remote -v` and update it only if necessary. Never commit access tokens or passwords; use GitHub's browser authentication or SSH.

## 12. Important limitations

- Character tokenization is simple for learning but inefficient and unlike modern production tokenizers.
- The model and demo corpus are intentionally tiny; generated text is not expected to be coherent.
- RLHF and distributed sessions are educational sketches, not complete production training stacks.
- Results vary by random seed, hardware, precision, and PyTorch version.
- Checkpoints may be large and contain information derived from training data; share them only when appropriate.
