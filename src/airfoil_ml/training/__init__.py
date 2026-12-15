"""Training loops, seeding, device detection, and logging."""

from airfoil_ml.training.repro import (
    detect_device,
    get_git_commit,
    get_hardware_info,
    save_run_metadata,
    set_seed,
)
from airfoil_ml.training.trainer import Trainer, TrainResult

__all__ = [
    "Trainer",
    "TrainResult",
    "detect_device",
    "get_git_commit",
    "get_hardware_info",
    "save_run_metadata",
    "set_seed",
]
