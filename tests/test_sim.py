"""Tests for Phase 2 simulator module."""

from pathlib import Path

import numpy as np
import pytest

from airfoil_ml.sim.base import BaseSimulator, SimulationCase, SimulationResult
from airfoil_ml.sim.xfoil import XFoilSimulator


def _naca0012_coords(n_per_side: int = 80) -> np.ndarray:
    """Generate NACA 0012 surface coordinates in Selig order (TE -> upper -> LE -> lower -> TE)."""
    beta = np.linspace(0.0, np.pi, n_per_side)
    x = 0.5 * (1.0 - np.cos(beta))
    t = 0.12
    yt = (
        5.0
        * t
        * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
    )
    xu = x[::-1]
    yu = yt[::-1]
    xl = x[1:]
    yl = -yt[1:]
    return np.column_stack([np.concatenate([xu, xl]), np.concatenate([yu, yl])])


def test_base_simulator_is_abstract() -> None:
    """BaseSimulator cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseSimulator()  # type: ignore[abstract]


def test_simulation_result_dataclass() -> None:
    """SimulationResult stores fields cleanly."""
    res = SimulationResult(
        airfoil_id="naca0012",
        alpha=2.0,
        reynolds=1e6,
        mach=0.0,
        converged=True,
        cl=0.214,
        cd=0.0058,
        cm=0.003,
        cp=np.zeros(10),
        runtime_sec=0.1,
    )
    assert res.converged
    assert res.error is None


@pytest.mark.integration
def test_xfoil_naca0012_polar_and_cp(tmp_path: Path) -> None:
    """Real XFoil produces physically plausible CL, CD, and Cp on NACA 0012."""
    coords = _naca0012_coords()
    sim = XFoilSimulator(timeout_sec=15.0, failure_log_path=tmp_path / "failures.jsonl")
    alphas = [-2.0, 0.0, 2.5, 5.0]
    cases = [
        SimulationCase(airfoil_id="naca0012", coords=coords, alpha=a, reynolds=1e6, max_iter=150)
        for a in alphas
    ]
    results = sim.run_batch(cases, max_workers=2)
    assert len(results) == 4
    for res in results:
        assert res.converged, f"Failed at alpha={res.alpha}: {res.error}"
        assert res.cl is not None
        assert res.cd is not None
        assert res.cm is not None
        assert res.cp is not None
        assert res.cp.shape == (coords.shape[0],)
        assert np.all(np.isfinite(res.cp))
        assert 0.003 < res.cd < 0.02

    cls = [r.cl for r in results]
    assert cls[0] < -0.15  # negative alpha -> negative lift
    assert abs(cls[1]) < 0.02  # symmetric airfoil at alpha=0
    assert cls[0] < cls[1] < cls[2] < cls[3]
    assert 0.45 < cls[3] < 0.65
    # Suction peak at alpha=5 should be negative, stagnation near 1.0
    assert results[3].cp.min() < -1.0
    assert results[3].cp.max() > 0.8


@pytest.mark.integration
def test_xfoil_timeout_and_nonconvergence_handled(tmp_path: Path) -> None:
    """Timeouts and non-convergence are caught and logged without crashing batch."""
    coords = _naca0012_coords()
    log_path = tmp_path / "failures.jsonl"

    # 1. Timeout test
    fast_timeout_sim = XFoilSimulator(timeout_sec=0.001, failure_log_path=log_path)
    timeout_case = SimulationCase(airfoil_id="naca0012", coords=coords, alpha=2.0, reynolds=1e6)
    res_timeout = fast_timeout_sim.run_case(timeout_case)
    assert not res_timeout.converged
    assert res_timeout.error is not None
    assert "timeout" in res_timeout.error.lower()

    # 2. Mixed batch with one valid and one non-convergent extreme alpha
    sim = XFoilSimulator(timeout_sec=15.0, failure_log_path=log_path)
    cases = [
        SimulationCase(airfoil_id="naca0012", coords=coords, alpha=2.0, reynolds=1e6, max_iter=150),
        SimulationCase(airfoil_id="naca0012", coords=coords, alpha=45.0, reynolds=1e6, max_iter=5),
    ]
    results = sim.run_batch(cases, max_workers=2)
    assert len(results) == 2
    assert results[0].converged
    assert not results[1].converged
    assert results[1].error is not None
    assert log_path.exists()
    assert len(log_path.read_text().strip().splitlines()) >= 2
