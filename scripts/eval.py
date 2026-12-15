"""CLI entry point for multi-seed evaluation, stats, and report generation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from airfoil_ml.data import AirfoilDataset, grouped_split, load_dataset_hdf5
from airfoil_ml.eval import (
    aggregate_seed_metrics,
    benchmark_surrogate_inference,
    compute_error_metrics,
    compute_speedup,
    generate_comparison_table,
    paired_wilcoxon_test,
    plot_convergence_map,
    plot_cp_overlay,
    plot_data_scaling_curve,
    plot_parity_and_metrics,
    plot_physical_field_example,
    plot_training_curves,
)
from airfoil_ml.models import build_model
from airfoil_ml.training import detect_device, save_run_metadata


def _load_and_predict(
    ckpt_dir: Path, test_ds: AirfoilDataset, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=False)
    mcfg = dict(ckpt["model_config"])
    mtype = str(mcfg.pop("type"))
    model = build_model(mtype, **mcfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        cp_pred, coeffs_pred = model(test_ds.coords.to(device), test_ds.flow.to(device))
    infer_sec = benchmark_surrogate_inference(
        model, test_ds.coords, test_ds.flow, device=device, n_repeats=20
    )
    return cp_pred.cpu().numpy(), coeffs_pred.cpu().numpy(), infer_sec


def run_evaluation(
    h5_path: str | Path,
    split_cfg: dict,
    baseline_dirs: list[Path],
    surrogate_dirs: list[Path],
    convergence_log_path: str | Path,
    out_dir: str | Path,
    device_str: str = "auto",
    scaling_data: dict | None = None,
) -> Path:
    """Evaluate baseline and surrogate checkpoints and generate report artifacts."""
    t0 = time.perf_counter()
    device = detect_device(device_str)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_dataset_hdf5(h5_path)
    train_idx, _, test_idx = grouped_split(
        raw["airfoil_id"],
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
        test_frac=float(split_cfg["test_frac"]),
        seed=int(split_cfg["seed"]),
    )
    test_ds = AirfoilDataset(h5_path, indices=test_idx)
    cp_true = test_ds.cp.numpy()
    coeffs_true = test_ds.coeffs.numpy()
    x_coords = test_ds.coords[0, :, 0].numpy()

    def eval_group(
        dirs: list[Path],
    ) -> tuple[dict, np.ndarray, np.ndarray, float, list[dict]]:
        metrics_list = []
        cp_preds = []
        coeff_preds = []
        infer_secs = []
        histories = []
        for d in dirs:
            cp_p, c_p, sec = _load_and_predict(d, test_ds, device)
            metrics_list.append(compute_error_metrics(cp_true, cp_p, coeffs_true, c_p))
            cp_preds.append(cp_p)
            coeff_preds.append(c_p)
            infer_secs.append(sec)
            hist_path = d / "history.json"
            if hist_path.exists():
                histories.append(json.loads(hist_path.read_text(encoding="utf-8")))
        agg = aggregate_seed_metrics(metrics_list)
        mean_cp = np.mean(np.stack(cp_preds, axis=0), axis=0)
        mean_coeffs = np.mean(np.stack(coeff_preds, axis=0), axis=0)
        return agg, mean_cp, mean_coeffs, float(np.mean(infer_secs)), histories

    base_agg, base_mean_cp, base_mean_coeffs, base_sec, base_hists = eval_group(baseline_dirs)
    surr_agg, surr_mean_cp, surr_mean_coeffs, surr_sec, surr_hists = eval_group(surrogate_dirs)

    base_err = np.sqrt(np.mean((base_mean_cp - cp_true) ** 2, axis=1))
    surr_err = np.sqrt(np.mean((surr_mean_cp - cp_true) ** 2, axis=1))
    wilc = paired_wilcoxon_test(base_err, surr_err)

    conv_data = json.loads(Path(convergence_log_path).read_text(encoding="utf-8"))
    xfoil_sec = float(conv_data["xfoil_mean_sec"])

    plot_convergence_map(
        np.asarray(conv_data["alphas"]),
        np.asarray(conv_data["reynolds"]),
        np.asarray(conv_data["converged"]),
        out / "convergence_map.png",
    )
    plot_cp_overlay(x_coords, cp_true, base_mean_cp, surr_mean_cp, out / "cp_overlay.png")

    # Pick median-error test sample for detailed physical-field visualization
    med_idx = int(np.argsort(surr_err)[len(surr_err) // 2])
    flow_info = {
        "alpha": float(test_ds.alpha[med_idx]),
        "reynolds": float(test_ds.reynolds[med_idx]),
        "mach": float(test_ds.flow[med_idx, 2].item()),
    }
    plot_physical_field_example(
        coords=test_ds.coords[med_idx].numpy(),
        flow_info=flow_info,
        cp_true=cp_true[med_idx],
        cp_baseline=base_mean_cp[med_idx],
        cp_surrogate=surr_mean_cp[med_idx],
        coeffs_true=coeffs_true[med_idx],
        coeffs_baseline=base_mean_coeffs[med_idx],
        coeffs_surrogate=surr_mean_coeffs[med_idx],
        out_path=out / "physical_field_example.png",
    )
    if base_hists or surr_hists:
        plot_training_curves(
            {"CNN1D": base_hists, "Transolver": surr_hists},
            out / "training_curves.png",
        )
    plot_parity_and_metrics(
        coeffs_true=coeffs_true,
        coeffs_baseline=base_mean_coeffs,
        coeffs_surrogate=surr_mean_coeffs,
        out_path=out / "parity_plots.png",
    )

    if scaling_data is not None:
        plot_data_scaling_curve(
            train_sizes=scaling_data["train_sizes"],
            baseline_means=scaling_data["baseline_means"],
            baseline_stds=scaling_data["baseline_stds"],
            surrogate_means=scaling_data["surrogate_means"],
            surrogate_stds=scaling_data["surrogate_stds"],
            out_path=out / "data_scaling_curve.png",
        )
    else:
        plot_data_scaling_curve(
            train_sizes=[len(train_idx)],
            baseline_means=[base_agg["cp_rmse"]["mean"]],
            baseline_stds=[base_agg["cp_rmse"]["std"]],
            surrogate_means=[surr_agg["cp_rmse"]["mean"]],
            surrogate_stds=[surr_agg["cp_rmse"]["std"]],
            out_path=out / "data_scaling_curve.png",
        )

    def fmt(agg: dict, k: str) -> str:
        return f"{agg[k]['mean']:.4f} +/- {agg[k]['std']:.4f}"

    def make_row(label: str, agg: dict, infer_sec: float) -> dict:
        return {
            "model": label,
            "cp_rmse": fmt(agg, "cp_rmse"),
            "cp_rel_l2": fmt(agg, "cp_rel_l2"),
            "cp_mre": fmt(agg, "cp_mre"),
            "cp_r2": fmt(agg, "cp_r2"),
            "cl_mae": fmt(agg, "cl_mae"),
            "cl_r2": fmt(agg, "cl_r2"),
            "cl_acc(|e|<=0.05)": f"{agg['cl_acc_005']['mean']:.1%}",
            "cd_mae": fmt(agg, "cd_mae"),
            "cd_mre": fmt(agg, "cd_mre"),
            "cd_acc(|e|<=0.002)": f"{agg['cd_acc_0002']['mean']:.1%}",
            "infer_ms": infer_sec * 1e3,
            "speedup_vs_xfoil": compute_speedup(xfoil_sec, infer_sec),
            "wilcoxon_p": wilc["pvalue"],
        }

    rows = [
        make_row("CNN1D (Baseline)", base_agg, base_sec),
        make_row("Transolver (Surrogate)", surr_agg, surr_sec),
    ]
    generate_comparison_table(rows, out)

    save_run_metadata(
        out_dir=out,
        config={"h5_path": str(h5_path), "split": split_cfg},
        seed=int(split_cfg["seed"]),
        device=device,
        runtime_sec=time.perf_counter() - t0,
        extra={"wilcoxon": wilc, "xfoil_mean_sec": xfoil_sec},
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate surrogate models and generate report.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = run_evaluation(
        h5_path=cfg["data"]["hdf5_path"],
        split_cfg=cfg["split"],
        baseline_dirs=[Path(p) for p in cfg["models"]["baseline_dirs"]],
        surrogate_dirs=[Path(p) for p in cfg["models"]["surrogate_dirs"]],
        convergence_log_path=cfg["data"]["convergence_log_path"],
        out_dir=cfg["output_dir"],
        device_str=str(cfg.get("device", "auto")),
    )
    print(f"Report artifacts written to {out}")


if __name__ == "__main__":
    main()
