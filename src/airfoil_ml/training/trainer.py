"""Config-driven trainer with checkpointing and reproducibility logging."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from airfoil_ml.models import BaseSurrogate, build_model
from airfoil_ml.training.repro import detect_device, save_run_metadata, set_seed


@dataclass
class TrainResult:
    """Summary returned after training finishes."""

    best_val_loss: float
    history: dict[str, list[float]]
    checkpoint_path: Path
    runtime_sec: float


class Trainer:
    """Deterministic, config-driven trainer for airfoil surrogate models."""

    def __init__(self, config: dict[str, Any], output_dir: str | Path) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        train_cfg = config.get("training", {})
        self.seed = int(train_cfg.get("seed", 42))
        self.device = detect_device(str(train_cfg.get("device", "auto")))
        self.epochs = int(train_cfg.get("epochs", 10))
        self.batch_size = int(train_cfg.get("batch_size", 16))
        self.lr = float(train_cfg.get("lr", 1e-3))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-4))
        self.cp_weight = float(train_cfg.get("cp_loss_weight", 1.0))
        self.coeff_weight = float(train_cfg.get("coeff_loss_weight", 1.0))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))

    def _build_model(self) -> BaseSurrogate:
        model_cfg = dict(self.config.get("model", {}))
        model_type = str(model_cfg.pop("type", "transolver"))
        return build_model(model_type, **model_cfg).to(self.device)

    def _compute_loss(
        self, model: BaseSurrogate, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        coords = batch["coords"].to(self.device)
        flow = batch["flow"].to(self.device)
        cp_true = batch["cp"].to(self.device)
        coeffs_true = batch["coeffs"].to(self.device)

        cp_pred, coeffs_pred = model(coords, flow)
        loss_cp = F.mse_loss(cp_pred, cp_true)
        loss_coeffs = F.mse_loss(coeffs_pred, coeffs_true)
        return self.cp_weight * loss_cp + self.coeff_weight * loss_coeffs

    def fit(self, train_ds: Dataset, val_ds: Dataset) -> TrainResult:
        """Train model and save best checkpoint, history, and run metadata."""
        t0 = time.perf_counter()
        set_seed(self.seed)

        model = self._build_model()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.epochs)
        )

        gen = torch.Generator()
        gen.manual_seed(self.seed)
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, generator=gen
        )
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        ckpt_path = self.output_dir / "best_model.pt"

        for _epoch in range(self.epochs):
            model.train()
            train_losses: list[float] = []
            for batch in train_loader:
                optimizer.zero_grad()
                loss = self._compute_loss(model, batch)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip)
                optimizer.step()
                train_losses.append(float(loss.item()))

            scheduler.step()

            model.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    val_losses.append(float(self._compute_loss(model, batch).item()))

            mean_train = sum(train_losses) / max(1, len(train_losses))
            mean_val = sum(val_losses) / max(1, len(val_losses))
            history["train_loss"].append(mean_train)
            history["val_loss"].append(mean_val)

            if mean_val <= best_val:
                best_val = mean_val
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_config": self.config.get("model", {}),
                        "val_loss": best_val,
                        "seed": self.seed,
                    },
                    ckpt_path,
                )

        runtime = time.perf_counter() - t0
        with (self.output_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        save_run_metadata(
            out_dir=self.output_dir,
            config=self.config,
            seed=self.seed,
            device=self.device,
            runtime_sec=runtime,
            extra={"best_val_loss": best_val},
        )
        return TrainResult(
            best_val_loss=best_val,
            history=history,
            checkpoint_path=ckpt_path,
            runtime_sec=runtime,
        )
