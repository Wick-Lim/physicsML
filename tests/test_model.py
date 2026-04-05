import pytest
import torch

from physicsml.config.defaults import ModelConfig
from physicsml.models.decoder import Decoder
from physicsml.models.encoder import EdgeEncoder, NodeEncoder, build_mlp
from physicsml.models.processor import InteractionNetwork, Processor
from physicsml.models.simulator import LearnedSimulator


def _make_metadata(dim: int = 3) -> dict:
    return {
        "bounds": [[0.0, 1.0]] * dim,
        "default_connectivity_radius": 0.3,  # large so edges always form for N=10
        "dim": dim,
        "dt": 0.0025,
        "vel_mean": torch.zeros(dim),
        "vel_std": torch.ones(dim),
        "acc_mean": torch.zeros(dim),
        "acc_std": torch.ones(dim),
    }


class TestBuildMlp:
    def test_output_shape(self):
        mlp = build_mlp(10, 32, 5, num_hidden_layers=2)
        x = torch.randn(8, 10)
        out = mlp(x)
        assert out.shape == (8, 5)


class TestEncoders:
    def test_node_encoder_shape(self):
        enc = NodeEncoder(input_dim=37, latent_dim=64, hidden_dim=64, num_layers=2)
        x = torch.randn(10, 37)
        out = enc(x)
        assert out.shape == (10, 64)

    def test_edge_encoder_shape(self):
        enc = EdgeEncoder(input_dim=4, latent_dim=64, hidden_dim=64, num_layers=2)
        x = torch.randn(20, 4)
        out = enc(x)
        assert out.shape == (20, 64)


class TestProcessor:
    def _make_graph(self, n: int = 10, e: int = 30, latent_dim: int = 32):
        x = torch.randn(n, latent_dim)
        edge_index = torch.randint(0, n, (2, e))
        edge_attr = torch.randn(e, latent_dim)
        return x, edge_index, edge_attr

    def test_interaction_network_shapes(self):
        net = InteractionNetwork(latent_dim=32, hidden_dim=32, num_layers=1)
        x, edge_index, edge_attr = self._make_graph()
        new_x, new_edge_attr = net(x, edge_index, edge_attr)
        assert new_x.shape == x.shape
        assert new_edge_attr.shape == edge_attr.shape

    def test_interaction_network_residual_changes_values(self):
        net = InteractionNetwork(latent_dim=32, hidden_dim=32, num_layers=1)
        x, edge_index, edge_attr = self._make_graph()
        new_x, new_edge_attr = net(x, edge_index, edge_attr)
        # Should not be identical to input (residual + MLP transforms)
        assert not torch.allclose(new_x, x)

    def test_processor_shapes(self):
        proc = Processor(latent_dim=32, hidden_dim=32, num_layers=1, num_mp_steps=3)
        x, edge_index, edge_attr = self._make_graph()
        out_x, out_edge = proc(x, edge_index, edge_attr)
        assert out_x.shape == x.shape
        assert out_edge.shape == edge_attr.shape

    def test_processor_has_independent_weights(self):
        proc = Processor(latent_dim=32, hidden_dim=32, num_layers=1, num_mp_steps=4)
        assert len(proc.layers) == 4
        # Layers must be separate tensor objects (independent parameters, not shared)
        p0 = dict(proc.layers[0].named_parameters())
        p1 = dict(proc.layers[1].named_parameters())
        for key in p0:
            assert p0[key].data_ptr() != p1[key].data_ptr(), f"Layers share storage for {key}"


class TestLearnedSimulator:
    def _make_simulator(self, dim: int = 3):
        cfg = ModelConfig(
            dim=dim,
            latent_dim=32,
            num_mp_steps=2,
            mlp_hidden_dim=32,
            mlp_num_layers=1,
        )
        metadata = _make_metadata(dim)
        return LearnedSimulator(cfg, metadata), cfg, metadata

    def test_forward_shape_3d(self):
        sim, cfg, _ = self._make_simulator(dim=3)
        N = 10
        pos_seq = torch.rand(N, cfg.input_sequence_length, 3)
        particle_types = torch.zeros(N, dtype=torch.int64)
        n_per_example = torch.tensor([N])
        out = sim(pos_seq, n_per_example, particle_types)
        assert out.shape == (N, 3)

    def test_forward_shape_2d(self):
        sim, cfg, _ = self._make_simulator(dim=2)
        N = 8
        pos_seq = torch.rand(N, cfg.input_sequence_length, 2)
        particle_types = torch.zeros(N, dtype=torch.int64)
        n_per_example = torch.tensor([N])
        out = sim(pos_seq, n_per_example, particle_types)
        assert out.shape == (N, 2)

    def test_predict_positions_shape(self):
        sim, cfg, _ = self._make_simulator()
        N = 10
        pos_seq = torch.rand(N, cfg.input_sequence_length, 3)
        particle_types = torch.zeros(N, dtype=torch.int64)
        n_per_example = torch.tensor([N])
        next_pos = sim.predict_positions(pos_seq, n_per_example, particle_types)
        assert next_pos.shape == (N, 3)

    def test_batched_forward(self):
        sim, cfg, _ = self._make_simulator()
        N1, N2 = 5, 7
        N_total = N1 + N2
        pos_seq = torch.rand(N_total, cfg.input_sequence_length, 3)
        particle_types = torch.zeros(N_total, dtype=torch.int64)
        n_per_example = torch.tensor([N1, N2])
        out = sim(pos_seq, n_per_example, particle_types)
        assert out.shape == (N_total, 3)
