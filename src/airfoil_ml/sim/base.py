"""Abstract simulator interface and shared data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationCase:
    """Input specification for a single 2D aerodynamic simulation."""

    airfoil_id: str
    coords: np.ndarray
    alpha: float
    reynolds: float
    mach: float = 0.0
    ncrit: float = 9.0
    max_iter: int = 200


@dataclass
class SimulationResult:
    """Output of a single 2D aerodynamic simulation."""

    airfoil_id: str
    alpha: float
    reynolds: float
    mach: float
    converged: bool
    cl: float | None
    cd: float | None
    cm: float | None
    cp: np.ndarray | None
    runtime_sec: float
    error: str | None = None


class BaseSimulator(ABC):
    """Abstract base class for 2D airfoil aerodynamic simulators."""

    @abstractmethod
    def run_case(self, case: SimulationCase) -> SimulationResult:
        """Run a single simulation case and return its result."""

    def run_batch(
        self, cases: Sequence[SimulationCase], max_workers: int = 1
    ) -> list[SimulationResult]:
        """Run a sequence of simulation cases, optionally in parallel."""
        return [self.run_case(case) for case in cases]
