"""CLI entry point for surrogate model training."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from airfoil_ml.data import AirfoilDataset, grouped_split, load_dataset_hdf5
from airfoil_ml.training import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train airfoil surrogate model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg.setdefault("training", {})["seed"] = args.seed

    h5_path = cfg["data"]["hdf5_path"]
    raw = load_dataset_hdf5(h5_path)
    split_cfg = cfg["split"]
    train_idx, val_idx, _ = grouped_split(
        raw["airfoil_id"],
        train_frac=float(split_cfg["train_frac"]),
        val_frac=float(split_cfg["val_frac"]),
        test_frac=float(split_cfg["test_frac"]),
        seed=int(split_cfg["seed"]),
    )

    train_ds = AirfoilDataset(h5_path, indices=train_idx)
    val_ds = AirfoilDataset(h5_path, indices=val_idx)

    out_dir = Path(cfg["output_dir"])
    if args.seed is not None:
        out_dir = out_dir / f"seed_{args.seed}"

    trainer = Trainer(cfg, output_dir=out_dir)
    res = trainer.fit(train_ds, val_ds)
    print(f"Training complete: best_val_loss={res.best_val_loss:.5f} ({res.runtime_sec:.2f}s)")


if __name__ == "__main__":
    main()
