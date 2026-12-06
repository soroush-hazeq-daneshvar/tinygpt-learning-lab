from pathlib import Path

import pytest
import torch

from lib.config import MiniGPTConfig, TrainConfig
from lib.data import CharDataset, get_batch, train_val_split
from lib.model import MiniGPT
from lib.train_utils import load_checkpoint, save_checkpoint


def test_char_dataset_round_trip_and_unknown_character():
    ds = CharDataset("abca", block_size=2)
    assert ds.encode("cab").tolist() == [2, 0, 1]
    assert ds.decode(torch.tensor([2, 0, 1])) == "cab"
    with pytest.raises(ValueError, match="not in the vocabulary"):
        ds.encode("xyz")


def test_get_batch_shapes_and_bounds():
    data = torch.arange(20)
    x, y = get_batch(data, batch_size=4, block_size=5)
    assert x.shape == (4, 5)
    assert y.shape == (4, 5)


def test_train_val_split_validation():
    with pytest.raises(ValueError):
        train_val_split(torch.tensor([]))
    with pytest.raises(ValueError):
        train_val_split(torch.arange(10), frac=1.0)


def test_config_validation():
    with pytest.raises(ValueError, match="divisible"):
        MiniGPTConfig(n_embd=30, n_head=4)
    with pytest.raises(ValueError, match="positive"):
        TrainConfig(batch_size=0)


def test_model_forward_generation_and_causal_mask(tmp_path: Path):
    cfg = MiniGPTConfig(vocab_size=16, block_size=8, n_layer=2, n_head=2, n_embd=16)
    model = MiniGPT(cfg)
    x = torch.randint(0, 16, (3, 8))
    y = x.clone()
    logits, loss = model(x, y)
    assert logits.shape == (3, 8, 16)
    assert loss.ndim == 0

    generated = model.generate(x[:1], max_new_tokens=4, temperature=0.8, top_k=5)
    assert generated.shape == (1, 12)

    attn = model.transformer.h[0].attn
    mask = attn.mask[0, 0, :4, :4]
    assert torch.equal(mask, torch.tril(torch.ones(4, 4, dtype=torch.bool)))

    with pytest.raises(ValueError, match="Sequence length"):
        model(torch.randint(0, 16, (1, 9)))
    with pytest.raises(ValueError, match="temperature"):
        model.generate(x[:1], max_new_tokens=1, temperature=0)

    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model, extra={"itos": {0: "a"}, "stoi": {"a": 0}})
    loaded = load_checkpoint(checkpoint)
    assert loaded.config == cfg
