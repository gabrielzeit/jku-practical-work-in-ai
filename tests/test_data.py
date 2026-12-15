"""Tests for Phase 3 data pipeline."""

from pathlib import Path

import numpy as np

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
from airfoil_ml.sim.base import SimulationResult


def test_geometry_naca4_and_cst_shapes() -> None:
    """NACA 4-digit and CST generators produce valid Selig-ordered (N, 2) coords."""
    n_points = 160
    naca = generate_naca4(m=0.02, p=0.4, t=0.12, n_points=n_points)
    cst = generate_cst(
        weights_upper=np.array([0.18, 0.22, 0.20, 0.16]),
        weights_lower=np.array([0.12, 0.14, 0.12, 0.10]),
        n_points=n_points,
    )
    for coords in (naca, cst):
        assert coords.shape == (n_points, 2)
        assert np.all(np.isfinite(coords))
        assert coords[:, 0].min() >= -1e-6
        assert coords[:, 0].max() <= 1.0 + 1e-6
        # TE -> LE -> TE ordering: first and last x near 1.0, min x near middle
        assert coords[0, 0] > 0.99
        assert coords[-1, 0] > 0.99
        le_idx = int(np.argmin(coords[:, 0]))
        assert 0.3 * n_points < le_idx < 0.7 * n_points


def test_sample_airfoil_geometries_deterministic() -> None:
    """Sampling geometries with the same seed is deterministic and unique."""
    g1 = sample_airfoil_geometries(n_airfoils=8, seed=42, n_points=120)
    g2 = sample_airfoil_geometries(n_airfoils=8, seed=42, n_points=120)
    assert len(g1) == 8
    assert [aid for aid, _ in g1] == [aid for aid, _ in g2]
    assert len({aid for aid, _ in g1}) == 8
    for (_, c1), (_, c2) in zip(g1, g2, strict=True):
        np.testing.assert_allclose(c1, c2)


def test_hdf5_parquet_roundtrip_and_no_nans(tmp_path: Path) -> None:
    """HDF5 + Parquet writer/loader preserves schema and excludes non-converged/NaN rows."""
    geoms = sample_airfoil_geometries(n_airfoils=4, seed=7, n_points=80)
    coord_map = dict(geoms)
    results = []
    for i, (aid, _) in enumerate(geoms):
        results.append(
            SimulationResult(
                airfoil_id=aid,
                alpha=float(i),
                reynolds=1e6,
                mach=0.0,
                converged=True,
                cl=0.1 * i,
                cd=0.006 + 0.001 * i,
                cm=-0.02,
                cp=np.linspace(-1.0, 1.0, 80, dtype=np.float32),
                runtime_sec=0.05,
            )
        )
    # Add one failed result that should be filtered out
    results.append(
        SimulationResult(
            airfoil_id=geoms[0][0],
            alpha=35.0,
            reynolds=1e6,
            mach=0.0,
            converged=False,
            cl=None,
            cd=None,
            cm=None,
            cp=None,
            runtime_sec=0.1,
            error="Non-convergence",
        )
    )

    stats = compute_convergence_stats(results)
    assert stats["total"] == 5
    assert stats["converged"] == 4
    assert stats["failed"] == 1
    assert np.isclose(stats["convergence_rate"], 0.8)

    h5_path = tmp_path / "dataset.h5"
    pq_path = tmp_path / "metadata.parquet"
    n_written = save_dataset_hdf5(results, coord_map, h5_path, parquet_path=pq_path)
    assert n_written == 4
    assert h5_path.exists()
    assert pq_path.exists()

    data = load_dataset_hdf5(h5_path)
    assert data["coords"].shape == (4, 80, 2)
    assert data["cp"].shape == (4, 80)
    assert data["coeffs"].shape == (4, 3)
    assert data["flow"].shape == (4, 3)
    assert len(data["airfoil_id"]) == 4
    for key in ("coords", "cp", "coeffs", "flow"):
        assert np.all(np.isfinite(data[key]))

    ds = AirfoilDataset(h5_path, indices=np.array([0, 2]))
    assert len(ds) == 2
    sample = ds[0]
    assert sample["coords"].shape == (80, 2)
    assert sample["flow"].shape == (3,)
    assert sample["cp"].shape == (80,)
    assert sample["coeffs"].shape == (3,)


def test_grouped_split_zero_overlap() -> None:
    """No airfoil_id appears in more than one split."""
    for n_airfoils in (6, 30):
        airfoil_ids = np.array([f"foil_{i // 4}" for i in range(n_airfoils * 4)])
        train_idx, val_idx, test_idx = grouped_split(
            airfoil_ids, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=123
        )
        assert len(train_idx) > 0
        assert len(val_idx) > 0
        assert len(test_idx) > 0
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(airfoil_ids)

        train_foils = set(airfoil_ids[train_idx])
        val_foils = set(airfoil_ids[val_idx])
        test_foils = set(airfoil_ids[test_idx])

        assert train_foils.isdisjoint(val_foils)
        assert train_foils.isdisjoint(test_foils)
        assert val_foils.isdisjoint(test_foils)
