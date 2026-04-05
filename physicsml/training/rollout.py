from __future__ import annotations

import torch
from torch import Tensor

from physicsml.models.simulator import LearnedSimulator


@torch.no_grad()
def rollout_simulation(
    model: LearnedSimulator,
    initial_position_sequence: Tensor,  # (N, input_seq_len, dim)
    ground_truth_positions: Tensor,     # (T_rollout, N, dim)
    n_particles_per_example: Tensor,    # (1,) — single example
    particle_types: Tensor,             # (N,)
    material_property: Tensor | None = None,
    device: torch.device | None = None,
) -> dict[str, Tensor]:
    """Autoregressive rollout for T steps and compare to ground truth.

    Starts from initial_position_sequence (length = input_seq_len) and
    auto-regressively predicts T_rollout steps.

    Returns dict:
        predicted_positions:  (T_rollout, N, dim)
        position_mse:         (T_rollout,) — per-step MSE
        mean_mse:             scalar — mean MSE over rollout
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    n_seq = initial_position_sequence.shape[1]
    # Rolling window of positions — (N, seq_len, dim)
    position_window = initial_position_sequence.to(device)
    particle_types = particle_types.to(device)
    n_particles_per_example = n_particles_per_example.to(device)

    predicted_positions = []

    T_rollout = ground_truth_positions.shape[0]
    for _ in range(T_rollout):
        next_pos = model.predict_positions(
            position_window, n_particles_per_example, particle_types, material_property
        )  # (N, dim)
        predicted_positions.append(next_pos)

        # Slide window: drop oldest, append new prediction
        position_window = torch.cat([
            position_window[:, 1:],          # (N, seq_len-1, dim)
            next_pos.unsqueeze(1),           # (N, 1, dim)
        ], dim=1)

    predicted_positions = torch.stack(predicted_positions, dim=0)  # (T, N, dim)

    gt = ground_truth_positions.to(device)
    per_step_mse = ((predicted_positions - gt) ** 2).mean(dim=(1, 2))  # (T,)

    return {
        "predicted_positions": predicted_positions,
        "position_mse": per_step_mse,
        "mean_mse": per_step_mse.mean(),
    }
