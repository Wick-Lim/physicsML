from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def compute_velocity_sequence(position_sequence: Tensor) -> Tensor:
    """Compute finite-difference velocities from position history.

    Args:
        position_sequence: (N, seq_len, dim)

    Returns:
        velocities: (N, seq_len - 1, dim)
    """
    return position_sequence[:, 1:] - position_sequence[:, :-1]


def normalize(x: Tensor, mean: Tensor, std: Tensor, epsilon: float = 1e-8) -> Tensor:
    """Z-score normalization."""
    std = torch.clamp(std, min=epsilon)
    return (x - mean.to(x.device)) / std.to(x.device)


def denormalize(x: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Inverse of normalize."""
    return x * std.to(x.device) + mean.to(x.device)


def add_random_walk_noise(
    position_sequence: Tensor,
    noise_std_last_step: float,
    device: torch.device,
) -> Tensor:
    """Add correlated noise to position sequence to improve train/test robustness.

    Noise is constructed as a random walk in velocity space so that the
    noise on velocities is independent at each step with std = noise_std_last_step.
    This matches the GNS paper (Sanchez-Gonzalez et al. 2020).

    Args:
        position_sequence: (N, seq_len, dim)
        noise_std_last_step: std of the noise added to the last velocity step
        device: target device

    Returns:
        Noisy position sequence of same shape.
    """
    n, seq_len, dim = position_sequence.shape
    # We add noise to velocities (finite differences), then reconstruct positions.
    # velocity noise at each step is i.i.d. Gaussian; the noise on positions is
    # a cumulative sum (random walk).
    velocity_noise = torch.randn(n, seq_len - 1, dim, device=device) * noise_std_last_step

    # Cumulative sum in time to get position noise; start from 0 for first position
    position_noise = torch.zeros(n, seq_len, dim, device=device)
    position_noise[:, 1:] = torch.cumsum(velocity_noise, dim=1)

    return position_sequence + position_noise


def compute_boundary_distances(
    positions: Tensor,
    bounds: list[list[float]],
    connectivity_radius: float,
) -> Tensor:
    """Compute clipped distances from each particle to each domain boundary.

    Args:
        positions: (N, dim)
        bounds: list of [min, max] per dimension, e.g. [[0,1],[0,1],[0,1]]
        connectivity_radius: clipping threshold

    Returns:
        distances: (N, 2 * dim) — [dist_to_min_x, dist_to_max_x, ...]
    """
    dist_parts = []
    for d, (lo, hi) in enumerate(bounds):
        dist_lo = positions[:, d] - lo  # (N,)
        dist_hi = hi - positions[:, d]  # (N,)
        dist_parts.append(dist_lo.unsqueeze(1))
        dist_parts.append(dist_hi.unsqueeze(1))

    distances = torch.cat(dist_parts, dim=1)  # (N, 2*dim)
    return distances.clamp(0.0, connectivity_radius)


def sample_window(
    positions: np.ndarray,
    input_sequence_length: int = 6,
    t: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a time window from a trajectory.

    Args:
        positions: (T, N, dim) full trajectory
        input_sequence_length: number of context frames
        t: start index of the window (random if None)

    Returns:
        input_window:    (N, input_sequence_length, dim)
        target_position: (N, dim)  — the frame immediately after the window
    """
    T = positions.shape[0]
    window_size = input_sequence_length + 1
    assert T >= window_size, f"Trajectory length {T} < required window {window_size}"

    if t is None:
        t = np.random.randint(0, T - window_size + 1)

    window = positions[t : t + window_size]  # (window_size, N, dim)
    input_window = window[:input_sequence_length].transpose(1, 0, 2)  # (N, seq_len, dim)
    target_position = window[input_sequence_length]  # (N, dim)
    return input_window, target_position
