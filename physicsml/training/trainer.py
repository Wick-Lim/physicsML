from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from physicsml.config.defaults import TrainConfig
from physicsml.data.dataset import gns_collate_fn
from physicsml.models.simulator import LearnedSimulator
from physicsml.training.loss import acceleration_loss


class Trainer:
    """Training loop for LearnedSimulator with MLflow tracking."""

    def __init__(
        self,
        model: LearnedSimulator,
        train_dataset,
        valid_dataset,
        config: TrainConfig,
    ):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=gns_collate_fn,
            num_workers=2,
            pin_memory=self.device.type == "cuda",
        )
        self.valid_loader = DataLoader(
            valid_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=gns_collate_fn,
            num_workers=2,
        )

        self.optimizer = Adam(self.model.parameters(), lr=config.lr)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config.num_epochs)

        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train(self) -> None:
        mlflow.set_experiment(self.config.mlflow_experiment_name)

        with mlflow.start_run():
            mlflow.log_params(asdict(self.config))

            for epoch in range(1, self.config.num_epochs + 1):
                train_loss = self._train_epoch(epoch)
                valid_loss = self._valid_epoch()
                self.scheduler.step()

                mlflow.log_metrics(
                    {"train_loss": train_loss, "valid_loss": valid_loss},
                    step=epoch,
                )
                print(
                    f"Epoch {epoch}/{self.config.num_epochs} — "
                    f"train_loss={train_loss:.6f}  valid_loss={valid_loss:.6f}"
                )

                if epoch % self.config.checkpoint_every == 0:
                    self._save_checkpoint(epoch)

            mlflow.pytorch.log_model(self.model, "gns_model")

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(self.train_loader, desc=f"Train {epoch}", leave=False):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            pred_acc = self.model(
                batch["position_sequence"],
                batch["n_particles_per_example"],
                batch["particle_types"],
                batch.get("material_property"),
            )
            loss = acceleration_loss(pred_acc, batch["target_acceleration"])

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.gradient_clip_norm
            )
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def _valid_epoch(self) -> float:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        for batch in self.valid_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            pred_acc = self.model(
                batch["position_sequence"],
                batch["n_particles_per_example"],
                batch["particle_types"],
                batch.get("material_property"),
            )
            loss = acceleration_loss(pred_acc, batch["target_acceleration"])
            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def _save_checkpoint(self, epoch: int) -> None:
        path = self.checkpoint_dir / f"gns_epoch{epoch:04d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": asdict(self.config),
            "model_config": asdict(self.model.config),
        }, path)
        print(f"Checkpoint saved: {path}")
