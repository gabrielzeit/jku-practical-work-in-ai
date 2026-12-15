"""Deterministic report figure and comparison table generators."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_convergence_map(
    alphas: np.ndarray,
    reynolds: np.ndarray,
    converged: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot XFoil convergence rate heatmap over (alpha, Reynolds) grid."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    u_alpha = np.sort(np.unique(alphas))
    u_re = np.sort(np.unique(reynolds))
    grid = np.full((len(u_re), len(u_alpha)), np.nan, dtype=np.float64)

    for i, re_val in enumerate(u_re):
        for j, a_val in enumerate(u_alpha):
            mask = (reynolds == re_val) & (alphas == a_val)
            if np.any(mask):
                grid[i, j] = float(np.mean(converged[mask]))

    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=150)
    im = ax.imshow(grid, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(u_alpha)), [f"{a:.1f}" for a in u_alpha])
    ax.set_yticks(range(len(u_re)), [f"{r:.1e}" for r in u_re])
    ax.set_xlabel("Angle of Attack alpha [deg]")
    ax.set_ylabel("Reynolds Number")
    ax.set_title("XFoil Convergence Rate Map")
    for i in range(len(u_re)):
        for j in range(len(u_alpha)):
            if np.isfinite(grid[i, j]):
                txt_color = "black" if grid[i, j] > 0.6 else "white"
                ax.text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", color=txt_color)
    fig.colorbar(im, ax=ax, label="Convergence Rate")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_cp_overlay(
    x_coords: np.ndarray,
    cp_true: np.ndarray,
    cp_baseline: np.ndarray,
    cp_surrogate: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot Cp overlay for best, median, and worst test samples (ranked by surrogate RMSE)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rmses = np.sqrt(np.mean((cp_surrogate - cp_true) ** 2, axis=1))
    order = np.argsort(rmses)
    picks = [
        ("Best", int(order[0])),
        ("Median", int(order[len(order) // 2])),
        ("Worst", int(order[-1])),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=150, sharey=True)
    for ax, (label, idx) in zip(axes, picks, strict=True):
        ax.plot(x_coords, cp_true[idx], "k-", lw=1.6, label="XFoil")
        ax.plot(x_coords, cp_baseline[idx], "--", lw=1.2, label="CNN1D")
        ax.plot(x_coords, cp_surrogate[idx], ":", lw=1.6, label="Transolver")
        ax.invert_yaxis()
        ax.set_xlabel("x / c")
        ax.set_title(f"{label} (RMSE={rmses[idx]:.3f})")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Cp")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_data_scaling_curve(
    train_sizes: Sequence[int],
    baseline_means: Sequence[float],
    baseline_stds: Sequence[float],
    surrogate_means: Sequence[float],
    surrogate_stds: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot test Cp RMSE vs training sample count with error bars."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=150)
    ax.errorbar(
        train_sizes, baseline_means, yerr=baseline_stds, marker="o", capsize=4, label="CNN1D"
    )
    ax.errorbar(
        train_sizes,
        surrogate_means,
        yerr=surrogate_stds,
        marker="s",
        capsize=4,
        label="Transolver",
    )
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("Test Cp RMSE")
    ax.set_title("Data-Scaling Curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_comparison_table(
    rows: Sequence[dict[str, Any]],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write model accuracy and speedup comparison table as CSV and Markdown."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows)
    csv_path = out / "comparison_table.csv"
    md_path = out / "comparison_table.md"
    df.to_csv(csv_path, index=False)

    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [f"{row[h]:.4g}" if isinstance(row[h], float) else str(row[h]) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _surface_normals(coords: np.ndarray) -> np.ndarray:
    """Compute outward unit normals for Selig-ordered (TE->upper->LE->lower->TE) coords."""
    tangents = np.gradient(coords, axis=0)
    # Selig order goes clockwise around airfoil (upper TE->LE is -x, lower LE->TE is +x),
    # so outward normal is (dy, -dx).
    normals = np.column_stack([tangents[:, 1], -tangents[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    return normals / norms


def plot_physical_field_example(
    coords: np.ndarray,
    flow_info: dict[str, float],
    cp_true: np.ndarray,
    cp_baseline: np.ndarray,
    cp_surrogate: np.ndarray,
    coeffs_true: np.ndarray,
    coeffs_baseline: np.ndarray,
    coeffs_surrogate: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Visualize 2D physical Cp field, pressure vectors, and chordwise profiles for 1 example."""
    from matplotlib.collections import LineCollection

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    normals = _surface_normals(coords)
    vmin = float(min(cp_true.min(), cp_baseline.min(), cp_surrogate.min()))
    vmax = float(max(cp_true.max(), cp_baseline.max(), cp_surrogate.max()))

    fig = plt.figure(figsize=(14.0, 8.2), dpi=150)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.35)

    panels = [
        ("XFoil (Ground Truth)", cp_true, coeffs_true, 0),
        ("CNN1D (Baseline)", cp_baseline, coeffs_baseline, 2),
        ("Transolver (Surrogate)", cp_surrogate, coeffs_surrogate, 4),
    ]

    step = max(1, len(coords) // 36)
    last_lc = None
    for title, cp_vals, coeffs, col_start in panels:
        ax = fig.add_subplot(gs[0, col_start : col_start + 2])
        pts = coords.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap="coolwarm_r", norm=plt.Normalize(vmin=vmin, vmax=vmax))
        lc.set_array(0.5 * (cp_vals[:-1] + cp_vals[1:]))
        lc.set_linewidth(3.2)
        ax.add_collection(lc)
        last_lc = lc

        # Pressure vectors: force acts inward when Cp > 0, outward (suction) when Cp < 0
        vec = -cp_vals[::step, None] * normals[::step] * 0.08
        ax.quiver(
            coords[::step, 0],
            coords[::step, 1],
            vec[:, 0],
            vec[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.004,
            color="dimgray",
            alpha=0.8,
        )
        ax.fill(coords[:, 0], coords[:, 1], color="lightgray", alpha=0.35)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.28, 0.34)
        ax.set_aspect("equal")
        rmse = float(np.sqrt(np.mean((cp_vals - cp_true) ** 2)))
        ax.set_title(
            f"{title}\n"
            f"CL={coeffs[0]:.3f}, CD={coeffs[1]:.4f}, CM={coeffs[2]:.3f} | Cp RMSE={rmse:.4f}",
            fontsize=9.5,
        )
        ax.set_xlabel("x / c")
        if col_start == 0:
            ax.set_ylabel("y / c")
        ax.grid(alpha=0.25)

    if last_lc is not None:
        cbar_ax = fig.add_axes([0.92, 0.55, 0.015, 0.32])
        fig.colorbar(last_lc, cax=cbar_ax, label="Surface Cp")

    # Bottom-left: Chordwise Cp(x/c) overlay
    ax_cp = fig.add_subplot(gs[1, 0:3])
    x = coords[:, 0]
    ax_cp.plot(x, cp_true, "k-", lw=2.0, label="XFoil (Truth)")
    ax_cp.plot(x, cp_baseline, "--", lw=1.5, label="CNN1D (Baseline)")
    ax_cp.plot(x, cp_surrogate, ":", lw=2.0, label="Transolver (Surrogate)")
    ax_cp.invert_yaxis()
    ax_cp.set_xlabel("x / c")
    ax_cp.set_ylabel("Cp")
    ax_cp.set_title("Chordwise Pressure Coefficient Distribution")
    ax_cp.grid(alpha=0.3)
    ax_cp.legend()

    # Bottom-right: Pointwise absolute error |Cp_pred - Cp_true|
    ax_err = fig.add_subplot(gs[1, 3:6])
    err_base = np.abs(cp_baseline - cp_true)
    err_surr = np.abs(cp_surrogate - cp_true)
    s_idx = np.arange(len(coords))
    ax_err.plot(s_idx, err_base, "--", lw=1.4, label=f"CNN1D (MAE={err_base.mean():.4f})")
    ax_err.plot(s_idx, err_surr, "-", lw=1.6, label=f"Transolver (MAE={err_surr.mean():.4f})")
    ax_err.set_xlabel("Surface Point Index (TE -> Upper -> LE -> Lower -> TE)")
    ax_err.set_ylabel("|Cp_pred - Cp_true|")
    ax_err.set_title("Surface Pointwise Prediction Error")
    ax_err.grid(alpha=0.3)
    ax_err.legend()

    fig.suptitle(
        f"Test Airfoil Physical Field: alpha={flow_info['alpha']:.1f} deg, "
        f"Re={flow_info['reynolds']:.1e}, Mach={flow_info['mach']:.2f}",
        fontsize=12,
        fontweight="bold",
    )
    fig.subplots_adjust(right=0.90, top=0.88, bottom=0.09, left=0.06)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_training_curves(
    histories: dict[str, list[dict[str, list[float]]]],
    out_path: str | Path,
) -> Path:
    """Plot mean +/- std training and validation loss curves across seeds."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=150)
    colors = {"CNN1D": "tab:blue", "Transolver": "tab:orange"}
    for label, hist_list in histories.items():
        if not hist_list:
            continue
        train_arr = np.array([h["train_loss"] for h in hist_list], dtype=np.float64)
        val_arr = np.array([h["val_loss"] for h in hist_list], dtype=np.float64)
        epochs = np.arange(1, train_arr.shape[1] + 1)
        c = colors.get(label)
        ax.plot(epochs, train_arr.mean(axis=0), "--", color=c, alpha=0.7, label=f"{label} Train")
        ax.plot(epochs, val_arr.mean(axis=0), "-", color=c, lw=2.0, label=f"{label} Val")
        if val_arr.shape[0] > 1:
            std = val_arr.std(axis=0, ddof=1)
            ax.fill_between(
                epochs, val_arr.mean(axis=0) - std, val_arr.mean(axis=0) + std, color=c, alpha=0.15
            )

    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (Cp + Coeffs)")
    ax.set_title("Training & Validation Convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_parity_and_metrics(
    coeffs_true: np.ndarray,
    coeffs_baseline: np.ndarray,
    coeffs_surrogate: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Plot predicted vs. XFoil parity scatter for CL, CD, CM with R^2 annotations."""
    from airfoil_ml.eval.metrics import _r2_score

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = ["CL (Lift)", "CD (Drag)", "CM (Moment)"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=150)

    for j, (ax, name) in enumerate(zip(axes, names, strict=True)):
        yt = coeffs_true[:, j]
        yb = coeffs_baseline[:, j]
        ys = coeffs_surrogate[:, j]

        lo = float(min(yt.min(), yb.min(), ys.min()))
        hi = float(max(yt.max(), yb.max(), ys.max()))
        pad = 0.05 * max(hi - lo, 1e-4)
        lims = (lo - pad, hi + pad)

        r2_b = _r2_score(yt, yb)
        r2_s = _r2_score(yt, ys)
        ax.plot(lims, lims, "k--", lw=1.2, label="Ideal (y = x)")
        ax.scatter(yt, yb, s=22, alpha=0.65, label=f"CNN1D (R²={r2_b:.3f})")
        ax.scatter(yt, ys, s=24, alpha=0.80, marker="s", label=f"Transolver (R²={r2_s:.3f})")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(f"XFoil {name}")
        ax.set_ylabel(f"Predicted {name}")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Predicted vs. XFoil Ground Truth (Test Split)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
