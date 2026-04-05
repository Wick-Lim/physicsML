from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from physicsml.data.preprocessing import (
    add_random_walk_noise,
    compute_velocity_sequence,
    normalize,
    sample_window,
)
from physicsml.data.utils import load_npz_trajectories


class GNSDataset(Dataset):
    """PyTorch Dataset for GNS-format .npz simulation data.

    Iterates over (trajectory, time_window) pairs.

    Each sample is a dict:
        position_sequence: (N, input_seq_len, dim)
        target_position:   (N, dim)
        target_acceleration: (N, dim) — normalized acceleration, used as training label
        particle_types:    (N,) int64
        n_particles:       int
        material_property: (N,) float32 or None
    """

    def __init__(
        self,
        data_dir: Path,
        split: Literal["train", "valid", "test"],
        metadata: dict,
        input_sequence_length: int = 6,
        noise_std: float = 0.0003,
        training: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.metadata = metadata
        self.input_sequence_length = input_sequence_length
        self.noise_std = noise_std
        self.training = training

        npz_path = self.data_dir / f"{split}.npz"
        raw_trajectories = load_npz_trajectories(npz_path)

        # Each entry: (positions (T,N,dim), particle_types (N,)) or with material_property
        self.trajectories = raw_trajectories

        # Precompute valid window indices: (traj_idx, t_start)
        window_size = input_sequence_length + 1
        self._index: list[tuple[int, int]] = []
        for traj_idx, traj in enumerate(self.trajectories):
            positions = traj[0]
            T = positions.shape[0]
            if T >= window_size:
                for t in range(T - window_size + 1):
                    self._index.append((traj_idx, t))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        traj_idx, t = self._index[idx]
        traj = self.trajectories[traj_idx]

        positions_np = traj[0]        # (T, N, dim)
        particle_types_np = traj[1]   # (N,)
        material_property_np = traj[2] if len(traj) > 2 else None

        input_window_np, target_pos_np = sample_window(
            positions_np, self.input_sequence_length, t=t
        )
        # input_window_np: (N, seq_len, dim)
        # target_pos_np:   (N, dim)

        position_sequence = torch.from_numpy(input_window_np)  # (N, seq_len, dim)
        target_position = torch.from_numpy(target_pos_np)       # (N, dim)
        particle_types = torch.from_numpy(particle_types_np)    # (N,)

        if self.training and self.noise_std > 0:
            position_sequence = add_random_walk_noise(
                position_sequence, self.noise_std, device=position_sequence.device
            )

        # Compute target acceleration (normalized):
        # a = (x_t+1 - 2*x_t + x_t-1) / dt^2
        dt = self.metadata["dt"]
        x_t = position_sequence[:, -1]    # (N, dim) — current position
        x_tm1 = position_sequence[:, -2]  # (N, dim) — previous position
        raw_acc = (target_position - 2.0 * x_t + x_tm1) / (dt * dt)
        target_acc = normalize(raw_acc, self.metadata["acc_mean"], self.metadata["acc_std"])

        sample: dict = {
            "position_sequence": position_sequence,
            "target_position": target_position,
            "target_acceleration": target_acc,
            "particle_types": particle_types,
            "n_particles": particle_types.shape[0],
        }

        if material_property_np is not None:
            sample["material_property"] = torch.from_numpy(material_property_np)

        return sample


def gns_collate_fn(batch: list[dict]) -> dict:
    """Collate variable-N particle samples into a single batch.

    Concatenates particle tensors along dim 0 instead of stacking,
    and records n_particles_per_example to allow unbatching.

    Returns dict with keys:
        position_sequence:       (N_total, seq_len, dim)
        target_position:         (N_total, dim)
        target_acceleration:     (N_total, dim)
        particle_types:          (N_total,) int64
        n_particles_per_example: (B,) int64
        material_property:       (N_total,) or absent
    """
    n_particles_per_example = torch.tensor([s["n_particles"] for s in batch], dtype=torch.int64)

    collated: dict = {
        "position_sequence": torch.cat([s["position_sequence"] for s in batch], dim=0),
        "target_position": torch.cat([s["target_position"] for s in batch], dim=0),
        "target_acceleration": torch.cat([s["target_acceleration"] for s in batch], dim=0),
        "particle_types": torch.cat([s["particle_types"] for s in batch], dim=0),
        "n_particles_per_example": n_particles_per_example,
    }

    if "material_property" in batch[0]:
        collated["material_property"] = torch.cat(
            [s["material_property"] for s in batch], dim=0
        )

    return collated
