#!/usr/bin/env python3
"""Training entry point for the GNS physics simulator."""

import argparse
from pathlib import Path

import torch

from physicsml.config.defaults import DataConfig, ModelConfig, TrainConfig
from physicsml.data.dataset import GNSDataset
from physicsml.data.utils import load_metadata
from physicsml.models.simulator import LearnedSimulator
from physicsml.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GNS physics simulator")
    p.add_argument("--data_dir", type=str, required=True, help="Path to dataset directory")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_mp_steps", type=int, default=10)
    p.add_argument("--latent_dim", type=int, default=128)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    p.add_argument("--experiment_name", type=str, default="gns-physics")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    metadata = load_metadata(data_dir)

    model_cfg = ModelConfig(
        dim=metadata["dim"],
        num_mp_steps=args.num_mp_steps,
        latent_dim=args.latent_dim,
        connectivity_radius=metadata["default_connectivity_radius"],
    )
    train_cfg = TrainConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        mlflow_experiment_name=args.experiment_name,
    )

    train_ds = GNSDataset(data_dir, "train", metadata, training=True)
    valid_ds = GNSDataset(data_dir, "valid", metadata, training=False)

    model = LearnedSimulator(model_cfg, metadata)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Resumed from {args.resume} (epoch {ckpt['epoch']})")

    trainer = Trainer(model, train_ds, valid_ds, train_cfg)
    trainer.train()


if __name__ == "__main__":
    main()
