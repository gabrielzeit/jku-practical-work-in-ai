"""Aerodynamic simulator interfaces and implementations."""

from airfoil_ml.sim.base import BaseSimulator, SimulationCase, SimulationResult
from airfoil_ml.sim.xfoil import XFoilSimulator

__all__ = [
    "BaseSimulator",
    "SimulationCase",
    "SimulationResult",
    "XFoilSimulator",
]
