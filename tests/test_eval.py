"""Tests for Phase 5 evaluation metrics, statistics, and report generation."""

from pathlib import Path

import numpy as np
import torch

from airfoil_ml.eval.metrics import (
    aggregate_seed_metrics,
    benchmark_surrogate_inference,
    compute_error_metrics,
    compute_speedup,
    paired_wilcoxon_test,
)
from airfoil_ml.eval.report import (
    generate_comparison_table,
    plot_convergence_map,
    plot_cp_overlay,
    plot_data_scaling_curve,
    plot_parity_and_metrics,
    plot_physical_field_example,
    plot_training_curves,
)
from airfoil_ml.models import build_model


def test_compute_error_metrics_exact() -> None:
    """Metric math matches hand-calculated values on synthetic arrays."""
    cp_true = np.ones((2, 4), dtype=np.float32) * 1.0
    cp_pred = np.ones((2, 4), dtype=np.float32) * 1.5
    coeffs_true = np.array([[1.0, 0.01, -0.05], [0.5, 0.02, -0.03]], dtype=np.float32)
    coeffs_pred = np.array([[1.1, 0.02, -0.05], [0.3, 0.02, -0.01]], dtype=np.float32)

    m = compute_error_metrics(cp_true, cp_pred, coeffs_true, coeffs_pred)
    assert np.isclose(m["cp_rmse"], 0.5)
    assert np.isclose(m["cp_mae"], 0.5)
    assert np.isclose(m["cp_l2"], 1.0)  # sqrt(4 * 0.5^2) = 1.0
    assert np.isclose(m["cp_rel_l2"], 0.5)
    assert np.isclose(m["cp_mre"], 0.5)
    assert np.isclose(m["cl_mae"], 0.15)
    assert np.isclose(m["cd_mae"], 0.005)
    assert np.isclose(m["cm_mae"], 0.01)
    assert "cl_r2" in m and "cd_r2" in m and "cp_r2" in m
    assert "cl_mre" in m and "cd_mre" in m
    assert 0.0 <= m["cl_acc_005"] <= 1.0
    assert 0.0 <= m["cd_acc_0002"] <= 1.0


def test_aggregate_seed_metrics_and_wilcoxon() -> None:
    """Multi-seed aggregation and Wilcoxon test return valid statistics."""
    agg = aggregate_seed_metrics(
        [{"cp_rmse": 0.1, "cl_mae": 0.02}, {"cp_rmse": 0.3, "cl_mae": 0.04}]
    )
    assert np.isclose(agg["cp_rmse"]["mean"], 0.2)
    assert np.isclose(agg["cp_rmse"]["std"], np.std([0.1, 0.3], ddof=1))

    err_a = np.linspace(0.2, 0.5, 12)
    err_b = np.linspace(0.05, 0.2, 12)
    w = paired_wilcoxon_test(err_a, err_b)
    assert 0.0 <= w["pvalue"] < 0.05

    w_same = paired_wilcoxon_test(err_a, err_a)
    assert np.isclose(w_same["pvalue"], 1.0)


def test_benchmark_and_speedup() -> None:
    """Inference benchmark returns positive timing and speedup."""
    model = build_model("cnn1d", hidden_dim=16, n_layers=2)
    coords = torch.randn(4, 40, 2)
    flow = torch.randn(4, 3)
    sec_per_sample = benchmark_surrogate_inference(
        model, coords, flow, device=torch.device("cpu"), n_repeats=5
    )
    assert sec_per_sample > 0.0
    assert compute_speedup(0.5, sec_per_sample) > 1.0


def test_report_artifacts_non_empty(tmp_path: Path) -> None:
    """All 4 report figures/tables are generated and non-empty."""
    alphas = np.array([0.0, 0.0, 3.0, 3.0, 6.0, 6.0])
    reynolds = np.array([1e6, 2e6, 1e6, 2e6, 1e6, 2e6])
    converged = np.array([True, True, True, True, False, True])
    p1 = plot_convergence_map(alphas, reynolds, converged, tmp_path / "convergence_map.png")
    assert p1.exists() and p1.stat().st_size > 0

    x = np.linspace(0.0, 1.0, 40)
    cp_true = np.stack([-np.sin(x * np.pi) * (i + 1) * 0.3 for i in range(5)])
    cp_base = cp_true + 0.15
    cp_trans = cp_true + 0.05
    p2 = plot_cp_overlay(x, cp_true, cp_base, cp_trans, tmp_path / "cp_overlay.png")
    assert p2.exists() and p2.stat().st_size > 0

    p3 = plot_data_scaling_curve(
        train_sizes=[4, 8, 16],
        baseline_means=[0.3, 0.22, 0.16],
        baseline_stds=[0.03, 0.02, 0.015],
        surrogate_means=[0.25, 0.16, 0.10],
        surrogate_stds=[0.02, 0.015, 0.01],
        out_path=tmp_path / "data_scaling_curve.png",
    )
    assert p3.exists() and p3.stat().st_size > 0

    rows = [
        {
            "model": "CNN1D",
            "cp_rmse": "0.2000 +/- 0.0200",
            "cl_mae": "0.0500 +/- 0.0100",
            "cd_mae": "0.0040 +/- 0.0005",
            "infer_ms": 0.4,
            "speedup_vs_xfoil": 500.0,
            "wilcoxon_p": 0.031,
        },
        {
            "model": "Transolver",
            "cp_rmse": "0.1200 +/- 0.0150",
            "cl_mae": "0.0300 +/- 0.0050",
            "cd_mae": "0.0025 +/- 0.0003",
            "infer_ms": 0.6,
            "speedup_vs_xfoil": 333.0,
            "wilcoxon_p": 0.031,
        },
    ]
    csv_path, md_path = generate_comparison_table(rows, tmp_path)
    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert md_path.exists() and md_path.stat().st_size > 0

    coords = np.column_stack([x, 0.05 * np.sin(x * np.pi)])
    p4 = plot_physical_field_example(
        coords=coords,
        flow_info={"alpha": 3.0, "reynolds": 1e6, "mach": 0.0},
        cp_true=cp_true[0],
        cp_baseline=cp_base[0],
        cp_surrogate=cp_trans[0],
        coeffs_true=np.array([0.3, 0.008, -0.02]),
        coeffs_baseline=np.array([0.28, 0.010, -0.01]),
        coeffs_surrogate=np.array([0.30, 0.008, -0.02]),
        out_path=tmp_path / "physical_field_example.png",
    )
    assert p4.exists() and p4.stat().st_size > 0

    p5 = plot_training_curves(
        {
            "CNN1D": [{"train_loss": [0.5, 0.3], "val_loss": [0.6, 0.35]}],
            "Transolver": [{"train_loss": [0.5, 0.1], "val_loss": [0.55, 0.15]}],
        },
        tmp_path / "training_curves.png",
    )
    assert p5.exists() and p5.stat().st_size > 0

    c_true = np.array([[0.1, 0.006, -0.01], [0.5, 0.010, -0.02], [0.8, 0.015, -0.03]])
    c_base = c_true + np.array([[0.05, 0.002, 0.01], [-0.05, 0.001, 0.0], [0.08, -0.002, 0.01]])
    c_surr = c_true + np.array(
        [[0.01, 0.0005, 0.002], [-0.01, 0.0003, 0.0], [0.02, -0.0005, 0.001]]
    )
    p6 = plot_parity_and_metrics(c_true, c_base, c_surr, tmp_path / "parity_plots.png")
    assert p6.exists() and p6.stat().st_size > 0
