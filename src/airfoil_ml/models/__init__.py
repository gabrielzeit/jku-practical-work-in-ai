"""Aerodynamic surrogate models and factory."""

from __future__ import annotations

from airfoil_ml.models.base import BaseSurrogate
from airfoil_ml.models.baseline import CNN1DSurrogate
from airfoil_ml.models.transolver import TransolverSurrogate


def build_model(model_type: str, **kwargs: object) -> BaseSurrogate:
    """Instantiate a surrogate model by name."""
    key = model_type.lower()
    if key in ("cnn1d", "baseline"):
        return CNN1DSurrogate(**kwargs)
    if key == "transolver":
        return TransolverSurrogate(**kwargs)
    raise ValueError(f"Unknown model type: {model_type}")


__all__ = [
    "BaseSurrogate",
    "CNN1DSurrogate",
    "TransolverSurrogate",
    "build_model",
]
