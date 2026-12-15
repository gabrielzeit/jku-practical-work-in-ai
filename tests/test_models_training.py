"""Tests for Phase 4 models and training pipeline."""

from pathlib import Path

import numpy as np
import pytest
import torch

from airfoil_ml.data.dataset import AirfoilDataset, save_dataset_hdf5
from airfoil_ml.data.geometry import sample_airfoil_geometries
from airfoil_ml.models import BaseSurrogate, CNN1DSurrogate, TransolverSurrogate, build_model
from airfoil_ml.sim.base import SimulationResult
from airfoil_ml.training.repro import detect_device, get_hardware_info, set_seed
from airfoil_ml.training.trainer import Trainer


@pytest.mark.parametrize("model_name", ["cnn1d", "transolver"])
def test_forward_backward_shapes(model_name: str) -> None:
    """Models produce expected output shapes and finite gradients."""
    model = build_model(model_name, hidden_dim=32, n_layers=2, n_heads=4, n_slices=8)
    assert isinstance(model, BaseSurrogate)

    coords = torch.randn(4, 60, 2)
    flow = torch.randn(4, 3)
    cp_pred, coeffs_pred = model(coords, flow)

    assert cp_pred.shape == (4, 60)
    assert coeffs_pred.shape == (4, 3)

    loss = cp_pred.pow(2).mean() + coeffs_pred.pow(2).mean()
    loss.backward()
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None
            assert torch.all(torch.isfinite(param.grad))


@pytest.mark.parametrize("model_name", ["cnn1d", "transolver"])
def test_deterministic_outputs_under_seed(model_name: str) -> None:
    """Identical seeds yield identical weights and forward outputs."""
    coords = torch.randn(2, 40, 2)
    flow = torch.randn(2, 3)

    set_seed(1234)
    m1 = build_model(model_name, hidden_dim=32, n_layers=2, n_heads=4, n_slices=8)
    cp1, c1 = m1(coords, flow)

    set_seed(1234)
    m2 = build_model(model_name, hidden_dim=32, n_layers=2, n_heads=4, n_slices=8)
    cp2, c2 = m2(coords, flow)

    torch.testing.assert_close(cp1, cp2)
    torch.testing.assert_close(c1, c2)


@pytest.mark.parametrize("model_name", ["cnn1d", "transolver"])
def test_single_batch_overfit(model_name: str) -> None:
    """Both baseline and surrogate clearly decrease loss on a single-batch overfit."""
    set_seed(7)
    model = build_model(model_name, hidden_dim=32, n_layers=2, n_heads=4, n_slices=8)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    x = torch.linspace(0.0, 1.0, 48).unsqueeze(0).expand(4, -1)
    coords = torch.stack([x, 0.06 * torch.sin(x * 3.14159)], dim=-1)
    flow = torch.randn(4, 3)
    target_cp = torch.sin(coords[:, :, 0] * 3.14)
    target_coeffs = torch.tensor([[0.5, 0.01, -0.02]] * 4)

    losses = []
    for _ in range(60):
        opt.zero_grad()
        cp_pred, coeffs_pred = model(coords, flow)
        loss = torch.nn.functional.mse_loss(cp_pred, target_cp) + torch.nn.functional.mse_loss(
            coeffs_pred, target_coeffs
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < 0.25 * losses[0], f"Loss did not drop enough: {losses[0]} -> {losses[-1]}"


def test_trainer_end_to_end_and_logging(tmp_path: Path) -> None:
    """Trainer runs epochs, saves checkpoint, config, history, and hardware metadata."""
    geoms = sample_airfoil_geometries(n_airfoils=6, seed=11, n_points=48)
    coord_map = dict(geoms)
    results = [
        SimulationResult(
            airfoil_id=aid,
            alpha=2.0,
            reynolds=1e6,
            mach=0.0,
            converged=True,
            cl=0.2,
            cd=0.008,
            cm=-0.01,
            cp=np.linspace(-0.5, 0.5, 48, dtype=np.float32),
            runtime_sec=0.01,
        )
        for aid, _ in geoms
    ]
    h5_path = tmp_path / "data.h5"
    save_dataset_hdf5(results, coord_map, h5_path)

    train_ds = AirfoilDataset(h5_path, indices=np.array([0, 1, 2, 3]))
    val_ds = AirfoilDataset(h5_path, indices=np.array([4, 5]))

    cfg = {
        "model": {
            "type": "transolver",
            "hidden_dim": 32,
            "n_layers": 2,
            "n_heads": 4,
            "n_slices": 8,
        },
        "training": {"epochs": 2, "batch_size": 2, "lr": 1e-3, "seed": 42, "device": "cpu"},
    }
    out_dir = tmp_path / "run_01"
    trainer = Trainer(cfg, output_dir=out_dir)
    res = trainer.fit(train_ds, val_ds)

    assert res.checkpoint_path.exists()
    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "history.json").exists()
    assert (out_dir / "run_metadata.json").exists()
    assert len(res.history["train_loss"]) == 2
    assert len(res.history["val_loss"]) == 2

    dev = detect_device("cpu")
    assert dev.type == "cpu"
    hw = get_hardware_info(dev)
    assert "python_version" in hw
    assert "torch_version" in hw

    assert isinstance(CNN1DSurrogate(), BaseSurrogate)
    assert isinstance(TransolverSurrogate(), BaseSurrogate)
