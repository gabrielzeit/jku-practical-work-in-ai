"""Reproducibility utilities: seeding, device detection, git & hardware logging."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def detect_device(requested: str = "auto") -> torch.device:
    """Detect compute device safely (CPU / CUDA / ROCm)."""
    req = requested.lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        return torch.device("cpu")
    return torch.device(req)


def get_git_commit() -> str:
    """Return short git commit hash or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def get_hardware_info(device: torch.device) -> dict[str, Any]:
    """Collect CPU/GPU and runtime environment metadata."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        info["gpu_name"] = torch.cuda.get_device_name(idx)
        info["hip_version"] = getattr(torch.version, "hip", None)
    return info


def save_run_metadata(
    out_dir: str | Path,
    config: dict[str, Any],
    seed: int,
    device: torch.device,
    runtime_sec: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist exact YAML config, git commit, hardware info, seed, and runtime."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    meta: dict[str, Any] = {
        "seed": seed,
        "git_commit": get_git_commit(),
        "runtime_sec": round(runtime_sec, 4),
        "hardware": get_hardware_info(device),
    }
    if extra:
        meta.update(extra)

    meta_path = out / "run_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta_path
