"""End-to-end smoke/demo reproduction script: datagen -> train -> eval -> report."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Allow direct invocation via `python scripts/reproduce_demo.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from airfoil_ml.data import AirfoilDataset, grouped_split, load_dataset_hdf5
from airfoil_ml.eval import compute_error_metrics
from airfoil_ml.training import Trainer, detect_device, save_run_metadata
from datagen import run_datagen
from eval import _load_and_predict, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end airfoil surrogate demo.")
    parser.add_argument(
        "--config", type=str, default="configs/smoke.yaml", help="YAML config path."
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    print("[1/4] Generating XFoil dataset...")
    run_datagen(cfg)

    h5_path = cfg["data"]["hdf5_path"]
    raw = load_dataset_hdf5(h5_path)
    split_cfg = cfg["split"]
    train_idx, val_idx, test_idx = grouped_split(
        raw["airfoil_id"],
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
        test_frac=float(split_cfg["test_frac"]),
        seed=int(split_cfg["seed"]),
    )
    train_ds = AirfoilDataset(h5_path, indices=train_idx)
    val_ds = AirfoilDataset(h5_path, indices=val_idx)
    test_ds = AirfoilDataset(h5_path, indices=test_idx)

    seeds = [int(s) for s in cfg["training"].get("seeds", [42, 43])]
    baseline_dirs: list[Path] = []
    surrogate_dirs: list[Path] = []

    print(f"[2/4] Training CNN1D & Transolver across seeds {seeds}...")
    for seed in seeds:
        for name, dirs in (("baseline", baseline_dirs), ("surrogate", surrogate_dirs)):
            run_cfg = {
                "model": cfg["models"][name],
                "training": {**cfg["training"], "seed": seed},
            }
            run_dir = out_root / name / f"seed_{seed}"
            Trainer(run_cfg, output_dir=run_dir).fit(train_ds, val_ds)
            dirs.append(run_dir)

    print("[3/4] Computing data-scaling curve...")
    device = detect_device(str(cfg["training"].get("device", "auto")))
    cp_true = test_ds.cp.numpy()
    coeffs_true = test_ds.coeffs.numpy()

    def eval_subset(ds: AirfoilDataset, model_key: str, tag: str) -> tuple[float, float]:
        rmses = []
        for seed in seeds:
            run_cfg = {
                "model": cfg["models"][model_key],
                "training": {**cfg["training"], "seed": seed},
            }
            sub_dir = out_root / "scaling" / f"{model_key}_{tag}_seed_{seed}"
            Trainer(run_cfg, output_dir=sub_dir).fit(ds, val_ds)
            cp_p, c_p, _ = _load_and_predict(sub_dir, test_ds, device)
            rmses.append(compute_error_metrics(cp_true, cp_p, coeffs_true, c_p)["cp_rmse"])
        return float(np.mean(rmses)), float(np.std(rmses, ddof=1 if len(rmses) > 1 else 0))

    def full_stats(dirs: list[Path]) -> tuple[float, float]:
        rmses = []
        for d in dirs:
            cp_p, c_p, _ = _load_and_predict(d, test_ds, device)
            rmses.append(compute_error_metrics(cp_true, cp_p, coeffs_true, c_p)["cp_rmse"])
        return float(np.mean(rmses)), float(np.std(rmses, ddof=1 if len(rmses) > 1 else 0))

    fracs = [0.25, 0.5, 0.75] if len(train_idx) >= 16 else [0.5]
    train_sizes: list[int] = []
    b_means, b_stds, s_means, s_stds = [], [], [], []
    for frac in fracs:
        n_sub = max(2, int(len(train_idx) * frac))
        sub_ds = AirfoilDataset(h5_path, indices=train_idx[:n_sub])
        tag = f"f{int(frac * 100)}"
        bm, bs = eval_subset(sub_ds, "baseline", tag)
        sm, ss = eval_subset(sub_ds, "surrogate", tag)
        train_sizes.append(n_sub)
        b_means.append(bm)
        b_stds.append(bs)
        s_means.append(sm)
        s_stds.append(ss)

    b_full_m, b_full_s = full_stats(baseline_dirs)
    s_full_m, s_full_s = full_stats(surrogate_dirs)
    train_sizes.append(len(train_idx))
    b_means.append(b_full_m)
    b_stds.append(b_full_s)
    s_means.append(s_full_m)
    s_stds.append(s_full_s)

    scaling_data = {
        "train_sizes": train_sizes,
        "baseline_means": b_means,
        "baseline_stds": b_stds,
        "surrogate_means": s_means,
        "surrogate_stds": s_stds,
    }

    print("[4/4] Generating evaluation metrics & report figures...")
    report_dir = out_root / "report"
    run_evaluation(
        h5_path=h5_path,
        split_cfg=split_cfg,
        baseline_dirs=baseline_dirs,
        surrogate_dirs=surrogate_dirs,
        convergence_log_path=cfg["data"]["convergence_log_path"],
        out_dir=report_dir,
        device_str=str(cfg["training"].get("device", "auto")),
        scaling_data=scaling_data,
    )

    save_run_metadata(
        out_dir=out_root,
        config=cfg,
        seed=seeds[0],
        device=torch.device("cpu"),
        runtime_sec=time.perf_counter() - t0,
    )
    print(f"Done! Report artifacts saved to {report_dir}")


if __name__ == "__main__":
    main()
