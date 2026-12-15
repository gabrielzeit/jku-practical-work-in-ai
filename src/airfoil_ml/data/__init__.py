"""Airfoil geometry generation, dataset I/O, and splitting."""

from airfoil_ml.data.dataset import (
    AirfoilDataset,
    compute_convergence_stats,
    load_dataset_hdf5,
    save_dataset_hdf5,
)
from airfoil_ml.data.geometry import (
    generate_cst,
    generate_naca4,
    sample_airfoil_geometries,
)
from airfoil_ml.data.split import grouped_split

__all__ = [
    "AirfoilDataset",
    "compute_convergence_stats",
    "generate_cst",
    "generate_naca4",
    "grouped_split",
    "load_dataset_hdf5",
    "sample_airfoil_geometries",
    "save_dataset_hdf5",
]
