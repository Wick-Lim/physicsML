import numpy as np
import pytest
import torch

from physicsml.data.preprocessing import (
    add_random_walk_noise,
    compute_boundary_distances,
    compute_velocity_sequence,
    denormalize,
    normalize,
    sample_window,
)


def test_compute_velocity_sequence_shape():
    N, seq_len, dim = 10, 6, 3
    pos = torch.randn(N, seq_len, dim)
    vel = compute_velocity_sequence(pos)
    assert vel.shape == (N, seq_len - 1, dim)


def test_compute_velocity_sequence_values():
    N, seq_len, dim = 5, 3, 2
    pos = torch.zeros(N, seq_len, dim)
    pos[:, 1] = 1.0
    pos[:, 2] = 3.0
    vel = compute_velocity_sequence(pos)
    assert torch.allclose(vel[:, 0], torch.ones(N, dim))
    assert torch.allclose(vel[:, 1], 2.0 * torch.ones(N, dim))


def test_normalize_denormalize_invertible():
    x = torch.randn(20, 3)
    mean = torch.tensor([0.1, -0.2, 0.3])
    std = torch.tensor([1.5, 0.5, 2.0])
    x_norm = normalize(x, mean, std)
    x_rec = denormalize(x_norm, mean, std)
    assert torch.allclose(x, x_rec, atol=1e-5)


def test_normalize_zero_std_handled():
    x = torch.ones(10, 2)
    mean = torch.zeros(2)
    std = torch.zeros(2)  # should not divide by zero
    result = normalize(x, mean, std)
    assert torch.isfinite(result).all()


def test_add_random_walk_noise_shape():
    N, seq_len, dim = 8, 6, 3
    pos = torch.zeros(N, seq_len, dim)
    noisy = add_random_walk_noise(pos, noise_std_last_step=0.001, device=torch.device("cpu"))
    assert noisy.shape == pos.shape


def test_add_random_walk_noise_no_effect_at_zero_std():
    N, seq_len, dim = 8, 6, 3
    pos = torch.ones(N, seq_len, dim)
    # With a very small std the original position is preserved approximately
    noisy = add_random_walk_noise(pos, noise_std_last_step=0.0, device=torch.device("cpu"))
    assert torch.allclose(pos, noisy)


def test_compute_boundary_distances_shape():
    N, dim = 15, 3
    positions = torch.rand(N, dim)
    bounds = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    radius = 0.1
    dists = compute_boundary_distances(positions, bounds, radius)
    assert dists.shape == (N, 2 * dim)


def test_compute_boundary_distances_clipped():
    positions = torch.tensor([[0.5, 0.5]])
    bounds = [[0.0, 1.0], [0.0, 1.0]]
    radius = 0.3
    dists = compute_boundary_distances(positions, bounds, radius)
    assert (dists <= radius).all()
    assert (dists >= 0).all()


def test_sample_window_shapes():
    T, N, dim = 20, 10, 3
    positions = np.random.rand(T, N, dim).astype(np.float32)
    input_seq_len = 6
    input_window, target_pos = sample_window(positions, input_sequence_length=input_seq_len)
    assert input_window.shape == (N, input_seq_len, dim)
    assert target_pos.shape == (N, dim)


def test_sample_window_deterministic_t():
    T, N, dim = 15, 5, 2
    positions = np.arange(T * N * dim, dtype=np.float32).reshape(T, N, dim)
    input_window, target_pos = sample_window(positions, input_sequence_length=4, t=3)
    np.testing.assert_array_equal(target_pos, positions[7])
    np.testing.assert_array_equal(input_window[:, 0], positions[3])
