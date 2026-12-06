import json
import importlib.util
from pathlib import Path

import torch

from lib.config import MiniGPTConfig
from lib.data import CharDataset
from lib.model import MiniGPT


ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "sessions"


def test_every_session_has_readme_main_and_notebook():
    folders = sorted(p for p in SESSIONS.iterdir() if p.is_dir())
    assert len(folders) == 16

    for folder in folders:
        assert (folder / "README.md").is_file(), folder
        assert (folder / "main.py").is_file() or folder.name == "12_distributed_training", folder

        notebook_path = folder / "lesson.ipynb"
        assert notebook_path.is_file(), notebook_path
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert len(notebook["cells"]) >= 8
        assert sum(c["cell_type"] == "markdown" for c in notebook["cells"]) >= 4
        assert sum(c["cell_type"] == "code" for c in notebook["cells"]) >= 3


def test_projects_catalog_covers_every_session():
    text = (ROOT / "PROJECTS.md").read_text(encoding="utf-8")
    for folder in sorted(p for p in SESSIONS.iterdir() if p.is_dir()):
        assert folder.name[:2] in text


def test_attention_masks_future_positions():
    path = SESSIONS / "05_attention_mechanism" / "main.py"
    spec = importlib.util.spec_from_file_location("session05", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    q = torch.randn(1, 1, 4, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.arange(4).float().view(1, 1, 4, 1)
    _, weights = module.scaled_dot_product_attention(q, k, v, causal=True)
    upper = torch.triu(weights[0, 0], diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-7)


def test_minigpt_forward_and_generation_shapes():
    cfg = MiniGPTConfig(
        vocab_size=32,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    model = MiniGPT(cfg)
    ids = torch.randint(0, 32, (2, 16))
    logits, loss = model(ids, ids)

    assert logits.shape == (2, 16, 32)
    assert loss is not None and torch.isfinite(loss)
    assert model.generate(ids[:1], max_new_tokens=5).shape == (1, 21)
