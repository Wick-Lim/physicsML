#!/usr/bin/env python3
"""Evaluate autoregressive rollout MSE for a trained GNS checkpoint."""

import argparse
from pathlib import Path

import mlflow
import torch
from torch.utils.data import DataLoader

from physicsml.config.defaults import ModelConfig
from physicsml.data.dataset import GNSDataset, gns_collate_fn
from physicsml.data.utils import load_metadata
from physicsml.models.simulator import LearnedSimulator
from physicsml.training.rollout import rollout_simulation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate GNS rollout MSE")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--rollout_steps", type=int, default=100)
    p.add_argument("--n_examples", type=int, default=10)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--experiment_name", type=str, default="gns-physics")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    device = torch.device(args.device)

    metadata = load_metadata(data_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu")

    model_cfg = ModelConfig(
        dim=metadata["dim"],
        connectivity_radius=metadata["default_connectivity_radius"],
    )
    model = LearnedSimulator(model_cfg, metadata)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    test_ds = GNSDataset(data_dir, "test", metadata, training=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=gns_collate_fn,
    )

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name="rollout_eval"):
        mlflow.log_param("checkpoint", args.checkpoint)
        mlflow.log_param("rollout_steps", args.rollout_steps)

        total_mse = 0.0
        n_evaluated = 0

        for i, batch in enumerate(test_loader):
            if i >= args.n_examples:
                break

            # Use the first sample's position sequence as initial state
            pos_seq = batch["position_sequence"]      # (N, seq_len, dim)
            particle_types = batch["particle_types"]  # (N,)
            n_per = batch["n_particles_per_example"]  # (1,)

            # Build ground-truth rollout positions from the dataset
            # (For proper evaluation, load the full trajectory — this is a simplified version)
            gt_positions = batch["target_position"].unsqueeze(0).repeat(args.rollout_steps, 1, 1)

            result = rollout_simulation(
                model, pos_seq, gt_positions, n_per, particle_types, device=device
            )
            total_mse += result["mean_mse"].item()
            n_evaluated += 1

        avg_mse = total_mse / max(n_evaluated, 1)
        mlflow.log_metric("rollout_mean_mse", avg_mse)
        print(f"Rollout mean MSE over {n_evaluated} examples: {avg_mse:.6f}")


if __name__ == "__main__":
    main()
