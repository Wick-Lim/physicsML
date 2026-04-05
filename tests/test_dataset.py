import tempfile
from pathlib import Path

import json
import numpy as np
import pytest
import torch

from physicsml.data.dataset import GNSDataset, gns_collate_fn


def _make_synthetic_metadata(dim: int = 3, dt: float = 0.0025) -> dict:
    return {
        "bounds": [[0.0, 1.0]] * dim,
        "sequence_length": 20,
        "default_connectivity_radius": 0.05,
        "dim": dim,
        "dt": dt,
        "vel_mean": torch.zeros(dim),
        "vel_std": torch.ones(dim),
        "acc_mean": torch.zeros(dim),
        "acc_std": torch.ones(dim),
    }


def _write_synthetic_npz(data_dir: Path, split: str, n_trajs: int = 3, T: int = 20, N: int = 12, dim: int = 3):
    """Write a minimal synthetic .npz file in GNS format."""
    trajectories = []
    for _ in range(n_trajs):
        positions = np.random.rand(T, N, dim).astype(np.float32)
        particle_types = np.zeros(N, dtype=np.int64)
        trajectories.append((positions, particle_types))
    trajectories_array = np.empty(len(trajectories), dtype=object)
    for i, t in enumerate(trajectories):
        trajectories_array[i] = t
    np.savez(data_dir / f"{split}.npz", gns_data=trajectories_array)


class TestGNSDataset:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.data_dir = Path(self.tmp)
        self.dim = 3
        self.T = 20
        self.N = 12
        self.input_seq_len = 6
        self.metadata = _make_synthetic_metadata(self.dim)
        _write_synthetic_npz(self.data_dir, "train", n_trajs=3, T=self.T, N=self.N, dim=self.dim)

    def test_len(self):
        ds = GNSDataset(self.data_dir, "train", self.metadata, self.input_seq_len)
        # 3 trajectories * (T - (seq_len + 1) + 1) valid windows
        expected_windows_per_traj = self.T - self.input_seq_len
        assert len(ds) == 3 * expected_windows_per_traj

    def test_item_shapes(self):
        ds = GNSDataset(self.data_dir, "train", self.metadata, self.input_seq_len, training=False)
        item = ds[0]
        assert item["position_sequence"].shape == (self.N, self.input_seq_len, self.dim)
        assert item["target_position"].shape == (self.N, self.dim)
        assert item["target_acceleration"].shape == (self.N, self.dim)
        assert item["particle_types"].shape == (self.N,)
        assert item["n_particles"] == self.N

    def test_item_dtypes(self):
        ds = GNSDataset(self.data_dir, "train", self.metadata, self.input_seq_len, training=False)
        item = ds[0]
        assert item["position_sequence"].dtype == torch.float32
        assert item["particle_types"].dtype == torch.int64

    def test_collate_fn_variable_n(self):
        """Test that gns_collate_fn correctly handles different N per sample."""
        tmp2 = tempfile.mkdtemp()
        dir2 = Path(tmp2)
        # Write two trajectories with different N
        trajs = []
        for n in (8, 15):
            pos = np.random.rand(20, n, 3).astype(np.float32)
            pt = np.zeros(n, dtype=np.int64)
            trajs.append((pos, pt))
        arr = np.empty(len(trajs), dtype=object)
        for i, t in enumerate(trajs):
            arr[i] = t
        np.savez(dir2 / "train.npz", gns_data=arr)

        metadata = _make_synthetic_metadata()
        ds = GNSDataset(dir2, "train", metadata, input_sequence_length=6, training=False)

        # Grab one sample from each trajectory
        sample0 = ds[0]   # N=8
        sample1 = ds[len(ds) // 2]  # N=15

        batch = gns_collate_fn([sample0, sample1])
        n_total = 8 + 15
        assert batch["position_sequence"].shape[0] == n_total
        assert batch["n_particles_per_example"].tolist() == [8, 15]
        assert batch["particle_types"].shape == (n_total,)
