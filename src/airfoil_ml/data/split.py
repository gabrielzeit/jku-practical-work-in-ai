"""Geometry-grouped train/val/test splitter."""

from __future__ import annotations

import numpy as np


def grouped_split(
    airfoil_ids: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split sample indices by unique airfoil_id so no geometry leaks across splits."""
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-5):
        raise ValueError("Split fractions must sum to 1.0")

    unique_ids = np.unique(airfoil_ids)
    n_groups = len(unique_ids)
    if n_groups < 3:
        raise ValueError(f"Need at least 3 unique airfoils for 3-way split, got {n_groups}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_ids)

    n_val = max(1, round(n_groups * val_frac))
    n_test = max(1, round(n_groups * test_frac))
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        n_train = 1
        n_val = max(1, (n_groups - 1) // 2)
        n_test = n_groups - n_train - n_val

    train_ids = set(perm[:n_train].tolist())
    val_ids = set(perm[n_train : n_train + n_val].tolist())
    test_ids = set(perm[n_train + n_val :].tolist())

    train_mask = np.isin(airfoil_ids, list(train_ids))
    val_mask = np.isin(airfoil_ids, list(val_ids))
    test_mask = np.isin(airfoil_ids, list(test_ids))

    return (
        np.flatnonzero(train_mask),
        np.flatnonzero(val_mask),
        np.flatnonzero(test_mask),
    )
