from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def load_metadata(data_dir: Path) -> dict:
    """Load metadata.json from dataset directory.

    Returns a dict with keys:
        bounds: list of [min, max] per dimension
        sequence_length: int
        default_connectivity_radius: float
        dim: int
        dt: float
        vel_mean: Tensor shape (dim,)
        vel_std:  Tensor shape (dim,)
        acc_mean: Tensor shape (dim,)
        acc_std:  Tensor shape (dim,)
    """
    metadata_path = Path(data_dir) / "metadata.json"
    with open(metadata_path) as f:
        raw = json.load(f)

    metadata = {
        "bounds": raw["bounds"],
        "sequence_length": raw["sequence_length"],
        "default_connectivity_radius": raw["default_connectivity_radius"],
        "dim": raw["dim"],
        "dt": raw.get("dt", 0.0025),
    }

    # Normalization stats — stored as lists in JSON, convert to tensors
    for key in ("vel_mean", "vel_std", "acc_mean", "acc_std"):
        val = raw.get(key)
        if val is not None:
            metadata[key] = torch.tensor(val, dtype=torch.float32)
        else:
            dim = metadata["dim"]
            metadata[key] = torch.zeros(dim) if "mean" in key else torch.ones(dim)

    return metadata


def load_npz_trajectories(
    npz_path: Path,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load all trajectories from a GNS-format .npz file.

    The file stores a single object array under key "gns_data".
    Each element is a tuple:
        positions:      np.ndarray (T, N, dim), float32
        particle_types: np.ndarray (N,),         int64

    Some datasets include a third element:
        material_property: np.ndarray (N,), float32

    Returns:
        list of (positions, particle_types) or (positions, particle_types, material_property)
    """
    data = np.load(npz_path, allow_pickle=True)

    result = []

    if "gns_data" in data:
        # Format A: single "gns_data" key, object array of (positions, types[, material])
        for traj in data["gns_data"]:
            result.append(_unpack_traj(traj))
    else:
        # Format B: one key per trajectory — "simulation_trajectory_N"
        # Each value is an object array (2,) where [0]=positions, [1]=types
        for key in sorted(k for k in data.keys() if not k.startswith(".")):
            traj = data[key]
            result.append(_unpack_traj(traj))

    return result


def _unpack_traj(traj: np.ndarray) -> tuple:
    positions = traj[0].astype(np.float32)
    particle_types = traj[1].astype(np.int64)
    if len(traj) > 2:
        return positions, particle_types, traj[2].astype(np.float32)
    return positions, particle_types
