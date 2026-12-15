"""CLI entry point for airfoil geometry sampling and XFoil dataset generation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from airfoil_ml.data import (
    compute_convergence_stats,
    sample_airfoil_geometries,
    save_dataset_hdf5,
)
from airfoil_ml.sim import SimulationCase, XFoilSimulator
from airfoil_ml.training import detect_device, save_run_metadata


def run_datagen(cfg: dict) -> dict:
    """Execute dataset generation from config dict and return convergence summary."""
    t0 = time.perf_counter()
    dcfg = cfg["data"]
    geoms = sample_airfoil_geometries(
        n_airfoils=int(dcfg["n_airfoils"]),
        seed=int(dcfg["seed"]),
        n_points=int(dcfg["n_points"]),
        family=str(dcfg.get("family", "mixed")),
    )
    coord_map = dict(geoms)

    cases = [
        SimulationCase(
            airfoil_id=aid,
            coords=coords,
            alpha=float(alpha),
            reynolds=float(re),
            mach=float(dcfg.get("mach", 0.0)),
            max_iter=int(dcfg.get("max_iter", 200)),
        )
        for aid, coords in geoms
        for re in dcfg["reynolds"]
        for alpha in dcfg["alphas"]
    ]

    sim = XFoilSimulator(
        timeout_sec=float(dcfg.get("timeout_sec", 15.0)),
        failure_log_path=dcfg.get("failure_log_path"),
    )
    results = sim.run_batch(cases, max_workers=int(dcfg.get("max_workers", 1)))
    stats = compute_convergence_stats(results)
    n_saved = save_dataset_hdf5(
        results,
        coord_map,
        hdf5_path=dcfg["hdf5_path"],
        parquet_path=dcfg.get("parquet_path"),
    )

    conv_payload = {
        "stats": stats,
        "n_saved": n_saved,
        "xfoil_mean_sec": float(sum(r.runtime_sec for r in results) / max(1, len(results))),
        "alphas": [r.alpha for r in results],
        "reynolds": [r.reynolds for r in results],
        "converged": [r.converged for r in results],
    }
    conv_path = Path(dcfg.get("convergence_log_path", Path(cfg["output_dir"]) / "convergence.json"))
    conv_path.parent.mkdir(parents=True, exist_ok=True)
    conv_path.write_text(json.dumps(conv_payload, indent=2), encoding="utf-8")

    save_run_metadata(
        out_dir=cfg["output_dir"],
        config=cfg,
        seed=int(dcfg["seed"]),
        device=detect_device("cpu"),
        runtime_sec=time.perf_counter() - t0,
        extra={"convergence": stats, "n_saved": n_saved},
    )
    return conv_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate XFoil airfoil dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = run_datagen(cfg)
    rate = summary["stats"]["convergence_rate"]
    print(f"Saved {summary['n_saved']} converged cases ({rate:.1%})")


if __name__ == "__main__":
    main()
