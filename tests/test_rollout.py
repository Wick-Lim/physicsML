import torch
import pytest

from physicsml.config.defaults import ModelConfig
from physicsml.models.simulator import LearnedSimulator
from physicsml.training.rollout import rollout_simulation


def _make_simulator(dim: int = 3) -> tuple[LearnedSimulator, ModelConfig]:
    cfg = ModelConfig(
        dim=dim,
        latent_dim=32,
        num_mp_steps=2,
        mlp_hidden_dim=32,
        mlp_num_layers=1,
    )
    metadata = {
        "bounds": [[0.0, 1.0]] * dim,
        "default_connectivity_radius": 0.4,
        "dim": dim,
        "dt": 0.0025,
        "vel_mean": torch.zeros(dim),
        "vel_std": torch.ones(dim),
        "acc_mean": torch.zeros(dim),
        "acc_std": torch.ones(dim),
    }
    return LearnedSimulator(cfg, metadata), cfg


def test_rollout_output_shapes():
    sim, cfg = _make_simulator()
    N = 8
    T_rollout = 5
    initial_seq = torch.rand(N, cfg.input_sequence_length, 3)
    gt_positions = torch.rand(T_rollout, N, 3)
    particle_types = torch.zeros(N, dtype=torch.int64)
    n_per = torch.tensor([N])

    result = rollout_simulation(
        sim,
        initial_seq,
        gt_positions,
        n_per,
        particle_types,
        device=torch.device("cpu"),
    )

    assert result["predicted_positions"].shape == (T_rollout, N, 3)
    assert result["position_mse"].shape == (T_rollout,)
    assert result["mean_mse"].ndim == 0


def test_rollout_mse_nonnegative():
    sim, cfg = _make_simulator()
    N = 6
    T_rollout = 3
    initial_seq = torch.rand(N, cfg.input_sequence_length, 3)
    gt_positions = torch.rand(T_rollout, N, 3)
    particle_types = torch.zeros(N, dtype=torch.int64)
    n_per = torch.tensor([N])

    result = rollout_simulation(sim, initial_seq, gt_positions, n_per, particle_types)
    assert (result["position_mse"] >= 0).all()
    assert result["mean_mse"] >= 0


def test_rollout_deterministic():
    torch.manual_seed(42)
    sim, cfg = _make_simulator()
    N = 5
    T_rollout = 4
    initial_seq = torch.rand(N, cfg.input_sequence_length, 3)
    gt_positions = torch.rand(T_rollout, N, 3)
    particle_types = torch.zeros(N, dtype=torch.int64)
    n_per = torch.tensor([N])

    r1 = rollout_simulation(sim, initial_seq, gt_positions, n_per, particle_types)
    r2 = rollout_simulation(sim, initial_seq, gt_positions, n_per, particle_types)
    assert torch.allclose(r1["predicted_positions"], r2["predicted_positions"])
