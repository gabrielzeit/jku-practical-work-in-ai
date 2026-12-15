"""Error metrics, multi-seed aggregation, Wilcoxon test, and speedup benchmark."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch
from scipy.stats import wilcoxon

from airfoil_ml.models.base import BaseSurrogate


def compute_error_metrics(
    cp_true: np.ndarray,
    cp_pred: np.ndarray,
    coeffs_true: np.ndarray,
    coeffs_pred: np.ndarray,
) -> dict[str, float]:
    """Compute surface Cp and integral force coefficient error metrics."""
    cp_diff = cp_pred - cp_true
    cp_rmse = float(np.sqrt(np.mean(cp_diff**2)))
    cp_mae = float(np.mean(np.abs(cp_diff)))
    denom = float(np.sqrt(np.mean(cp_true**2))) + 1e-8
    cp_rel_l2 = cp_rmse / denom

    c_diff = coeffs_pred - coeffs_true
    return {
        "cp_rmse": cp_rmse,
        "cp_mae": cp_mae,
        "cp_rel_l2": cp_rel_l2,
        "cl_mae": float(np.mean(np.abs(c_diff[:, 0]))),
        "cd_mae": float(np.mean(np.abs(c_diff[:, 1]))),
        "cm_mae": float(np.mean(np.abs(c_diff[:, 2]))),
        "cl_rmse": float(np.sqrt(np.mean(c_diff[:, 0] ** 2))),
        "cd_rmse": float(np.sqrt(np.mean(c_diff[:, 1] ** 2))),
        "cm_rmse": float(np.sqrt(np.mean(c_diff[:, 2] ** 2))),
    }


def aggregate_seed_metrics(
    seed_metrics: Sequence[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Aggregate per-seed metric dicts into mean and sample std."""
    if not seed_metrics:
        raise ValueError("seed_metrics must not be empty")
    keys = seed_metrics[0].keys()
    ddof = 1 if len(seed_metrics) > 1 else 0
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([m[k] for m in seed_metrics], dtype=np.float64)
        out[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
        }
    return out


def paired_wilcoxon_test(
    errors_a: np.ndarray, errors_b: np.ndarray
) -> dict[str, float]:
    """Run paired Wilcoxon signed-rank test on two per-sample error arrays."""
    diff = np.asarray(errors_a, dtype=np.float64) - np.asarray(errors_b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "pvalue": 1.0}
    res = wilcoxon(errors_a, errors_b)
    return {"statistic": float(res.statistic), "pvalue": float(res.pvalue)}


def benchmark_surrogate_inference(
    model: BaseSurrogate,
    coords: torch.Tensor,
    flow: torch.Tensor,
    device: torch.device,
    n_repeats: int = 20,
) -> float:
    """Measure mean wall-clock inference time per sample in seconds."""
    model.eval()
    coords_d = coords.to(device)
    flow_d = flow.to(device)
    n_samples = max(1, coords_d.shape[0])

    with torch.no_grad():
        _ = model(coords_d, flow_d)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            _ = model(coords_d, flow_d)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    return float(elapsed / (n_repeats * n_samples))


def compute_speedup(xfoil_mean_sec: float, surrogate_mean_sec: float) -> float:
    """Compute wall-clock speedup factor of surrogate over XFoil."""
    return float(xfoil_mean_sec / max(surrogate_mean_sec, 1e-12))
