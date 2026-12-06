"""Regression tests for the shared training path and advanced lesson demos."""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from lib.config import MiniGPTConfig
from lib.data import CharDataset, get_batch, train_val_split
from lib.model import MiniGPT
from lib.train_utils import (
    checkpoint_metadata,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)


ROOT = Path(__file__).resolve().parents[1]


def load_lesson_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_config() -> MiniGPTConfig:
    return MiniGPTConfig(
        vocab_size=11,
        block_size=4,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )


def test_exact_window_and_dataset_boundaries_are_validated():
    data = torch.tensor([2, 3, 4], dtype=torch.long)
    x, y = get_batch(data, batch_size=3, block_size=2)
    assert torch.equal(x, torch.tensor([[2, 3]]).expand(3, -1))
    assert torch.equal(y, torch.tensor([[3, 4]]).expand(3, -1))

    with pytest.raises(ValueError, match="torch.long"):
        get_batch(data.float(), batch_size=1, block_size=2)
    with pytest.raises(ValueError, match="Not enough"):
        get_batch(data[:2], batch_size=1, block_size=2)
    with pytest.raises(ValueError, match="1-D"):
        train_val_split(data.view(1, -1))

    dataset = CharDataset("abc", block_size=2)
    assert len(dataset) == 1
    with pytest.raises(IndexError, match="outside"):
        _ = dataset[1]


def test_minigpt_is_causal_and_reports_invalid_token_ids_clearly():
    torch.manual_seed(1)
    model = MiniGPT(tiny_config()).eval()
    first = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    changed_future = torch.tensor([[1, 2, 3, 9]], dtype=torch.long)
    first_logits, _ = model(first)
    changed_logits, _ = model(changed_future)
    # Future token 3 cannot affect logits at positions 0, 1, or 2.
    torch.testing.assert_close(first_logits[:, :3], changed_logits[:, :3])

    with pytest.raises(ValueError, match="torch.long"):
        model(first.float())
    with pytest.raises(ValueError, match="outside"):
        model(torch.tensor([[11]], dtype=torch.long))
    with pytest.raises(ValueError, match="outside"):
        model.generate(torch.tensor([[12]], dtype=torch.long), max_new_tokens=0)


def _optimization_step(model: MiniGPT, optimizer: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor) -> None:
    model.train()
    _, loss = model(x, y)
    assert loss is not None
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def test_tiny_synthetic_next_token_training_reduces_loss():
    torch.manual_seed(3)
    config = MiniGPTConfig(
        vocab_size=2,
        block_size=4,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    model = MiniGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
    data = torch.tensor([0, 1] * 80, dtype=torch.long)
    fixed_x = data[:4].unsqueeze(0)
    fixed_y = data[1:5].unsqueeze(0)

    _, initial = model(fixed_x, fixed_y)
    assert initial is not None
    for _ in range(40):
        x, y = get_batch(data, batch_size=8, block_size=4)
        _optimization_step(model, optimizer, x, y)
    _, final = model(fixed_x, fixed_y)
    assert final is not None
    assert final.item() < initial.item()


def test_checkpoint_restores_optimizer_state_and_can_resume(tmp_path: Path):
    torch.manual_seed(2)
    config = tiny_config()
    model = MiniGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4, 5]], dtype=torch.long)
    _optimization_step(model, optimizer, x, y)
    saved_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}

    checkpoint = tmp_path / "resume.pt"
    save_checkpoint(
        checkpoint,
        model,
        optimizer,
        extra={"vocabulary": "tiny"},
        training_state={"step": 7},
    )

    restored_model = MiniGPT(config)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-2)
    state = restore_checkpoint(checkpoint, restored_model, restored_optimizer)
    assert state["training_state"] == {"step": 7}
    assert checkpoint_metadata(checkpoint)["extra"] == {"vocabulary": "tiny"}

    _optimization_step(model, optimizer, x, y)
    _optimization_step(restored_model, restored_optimizer, x, y)
    for expected, actual in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(expected, actual)

    loaded = load_checkpoint(checkpoint)
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, saved_weights[name])


def test_lora_merge_adapter_round_trip_and_trainable_parameters(tmp_path: Path):
    lesson = load_lesson_module("session11_lora", "sessions/11_lora_finetuning/main.py")

    direct_base = nn.Linear(4, 3, bias=True, dtype=torch.float64)
    direct = lesson.LoRALinear(direct_base, r=2, alpha=4.0)
    with torch.no_grad():
        direct.B.normal_()
    base_weight_before = direct.base.weight.detach().clone()
    direct.eval()
    direct_merged = direct.merge()
    assert direct_merged.weight.dtype == torch.float64
    assert direct_merged.weight.device == direct.base.weight.device
    probe = torch.randn(2, 4, dtype=torch.float64)
    torch.testing.assert_close(direct_merged(probe), direct(probe))
    torch.testing.assert_close(direct.base.weight, base_weight_before)

    config = tiny_config()
    base_model = MiniGPT(config)
    adapted = copy.deepcopy(base_model)
    lesson.apply_lora_to_minigpt(adapted, r=2, alpha=4.0)
    for layer in lesson._lora_modules(adapted).values():
        with torch.no_grad():
            layer.A.normal_()
            layer.B.normal_()
    assert all(
        parameter.requires_grad == (name.endswith(".A") or name.endswith(".B"))
        for name, parameter in adapted.named_parameters()
    )

    adapter_path = tmp_path / "adapter.pt"
    lesson.save_lora_adapters(adapted, adapter_path)
    restored = copy.deepcopy(base_model)
    lesson.apply_lora_to_minigpt(restored, r=2, alpha=4.0)
    lesson.load_lora_adapters(restored, adapter_path)

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    adapted.eval()
    restored.eval()
    adapted_logits, _ = adapted(ids)
    restored_logits, _ = restored(ids)
    torch.testing.assert_close(adapted_logits, restored_logits)

    merged = lesson.merge_lora_in_minigpt(adapted).eval()
    merged_logits, _ = merged(ids)
    torch.testing.assert_close(adapted_logits, merged_logits, atol=1e-5, rtol=1e-5)
    assert not lesson._lora_modules(merged)


def test_odd_width_sinusoidal_positions_and_ddp_cleanup_smoke():
    embeddings = load_lesson_module("session04_embeddings", "sessions/04_embeddings_and_nlp/main.py")
    positions = embeddings.sinusoidal_positions(3, 5)
    assert positions.shape == (3, 5)
    assert torch.isfinite(positions).all()

    pipelines = load_lesson_module("session09_pipelines", "sessions/09_data_pipelines/main.py")
    exact_window = torch.tensor([0, 1, 2], dtype=torch.long)
    random_crop = pipelines.RandomCropLMDataset(exact_window, block_size=2, virtual_len=1)
    crop_x, crop_y = random_crop[0]
    assert crop_x.tolist() == [0, 1]
    assert crop_y.tolist() == [1, 2]
    with pytest.raises(ValueError, match="at least"):
        pipelines.RandomCropLMDataset(exact_window[:2], block_size=2)

    ddp = load_lesson_module("session12_ddp", "sessions/12_distributed_training/ddp_train.py")
    ddp.cleanup()  # no initialized process group is safe to clean up
