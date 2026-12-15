"""HDF5/Parquet dataset storage, convergence reporting, and PyTorch Dataset."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from airfoil_ml.sim.base import SimulationResult


def compute_convergence_stats(results: Sequence[SimulationResult]) -> dict[str, float | int]:
    """Compute convergence rate and counts from simulation results."""
    total = len(results)
    converged = sum(1 for r in results if r.converged)
    failed = total - converged
    rate = float(converged / total) if total > 0 else 0.0
    return {
        "total": total,
        "converged": converged,
        "failed": failed,
        "convergence_rate": rate,
    }


def save_dataset_hdf5(
    results: Sequence[SimulationResult],
    coord_map: dict[str, np.ndarray],
    hdf5_path: str | Path,
    parquet_path: str | Path | None = None,
) -> int:
    """Write converged, finite simulation results to HDF5 (and optional Parquet summary)."""
    valid: list[SimulationResult] = []
    for r in results:
        if not r.converged or r.cp is None or r.cl is None or r.cd is None or r.cm is None:
            continue
        if not (
            np.isfinite(r.cl)
            and np.isfinite(r.cd)
            and np.isfinite(r.cm)
            and np.all(np.isfinite(r.cp))
        ):
            continue
        valid.append(r)

    if not valid:
        raise ValueError("No converged finite simulation results to save.")

    coords = np.stack([coord_map[r.airfoil_id] for r in valid]).astype(np.float32)
    cp = np.stack([r.cp for r in valid]).astype(np.float32)  # type: ignore[arg-type]
    alpha = np.array([r.alpha for r in valid], dtype=np.float32)
    reynolds = np.array([r.reynolds for r in valid], dtype=np.float32)
    mach = np.array([r.mach for r in valid], dtype=np.float32)
    flow = np.column_stack([alpha / 15.0, np.log10(reynolds) / 7.0, mach]).astype(np.float32)
    coeffs = np.column_stack(
        [
            [r.cl for r in valid],
            [r.cd for r in valid],
            [r.cm for r in valid],
        ]
    ).astype(np.float32)
    airfoil_ids = [r.airfoil_id for r in valid]

    out_h5 = Path(hdf5_path)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("coords", data=coords, compression="gzip")
        f.create_dataset("cp", data=cp, compression="gzip")
        f.create_dataset("flow", data=flow)
        f.create_dataset("coeffs", data=coeffs)
        f.create_dataset("alpha", data=alpha)
        f.create_dataset("reynolds", data=reynolds)
        f.create_dataset("mach", data=mach)
        str_dt = h5py.string_dtype(encoding="utf-8")
        f.create_dataset("airfoil_id", data=np.array(airfoil_ids, dtype=object), dtype=str_dt)

    if parquet_path is not None:
        out_pq = Path(parquet_path)
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            {
                "airfoil_id": airfoil_ids,
                "alpha": alpha,
                "reynolds": reynolds,
                "mach": mach,
                "cl": coeffs[:, 0],
                "cd": coeffs[:, 1],
                "cm": coeffs[:, 2],
                "runtime_sec": [r.runtime_sec for r in valid],
            }
        )
        df.to_parquet(out_pq, index=False)

    return len(valid)


def load_dataset_hdf5(hdf5_path: str | Path) -> dict[str, np.ndarray]:
    """Load all arrays from an HDF5 dataset file."""
    with h5py.File(hdf5_path, "r") as f:
        raw_ids = f["airfoil_id"][:]
        airfoil_ids = np.array(
            [x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x) for x in raw_ids]
        )
        return {
            "coords": f["coords"][:],
            "cp": f["cp"][:],
            "flow": f["flow"][:],
            "coeffs": f["coeffs"][:],
            "alpha": f["alpha"][:],
            "reynolds": f["reynolds"][:],
            "mach": f["mach"][:],
            "airfoil_id": airfoil_ids,
        }


class AirfoilDataset(Dataset):
    """PyTorch Dataset backed by an HDF5 airfoil dataset."""

    def __init__(self, hdf5_path: str | Path, indices: np.ndarray | None = None) -> None:
        data = load_dataset_hdf5(hdf5_path)
        if indices is not None:
            self.coords = torch.from_numpy(data["coords"][indices]).float()
            self.flow = torch.from_numpy(data["flow"][indices]).float()
            self.cp = torch.from_numpy(data["cp"][indices]).float()
            self.coeffs = torch.from_numpy(data["coeffs"][indices]).float()
            self.airfoil_id = data["airfoil_id"][indices]
            self.alpha = data["alpha"][indices]
            self.reynolds = data["reynolds"][indices]
        else:
            self.coords = torch.from_numpy(data["coords"]).float()
            self.flow = torch.from_numpy(data["flow"]).float()
            self.cp = torch.from_numpy(data["cp"]).float()
            self.coeffs = torch.from_numpy(data["coeffs"]).float()
            self.airfoil_id = data["airfoil_id"]
            self.alpha = data["alpha"]
            self.reynolds = data["reynolds"]

    def __len__(self) -> int:
        return self.coords.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "coords": self.coords[idx],
            "flow": self.flow[idx],
            "cp": self.cp[idx],
            "coeffs": self.coeffs[idx],
        }
