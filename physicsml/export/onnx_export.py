from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from physicsml.models.simulator import LearnedSimulator


class _GNSCore(nn.Module):
    """Thin wrapper that exposes only the encode→process→decode portion.

    Inputs:
        node_features: (N, node_feat_dim)
        edge_index:    (2, E)  int64
        edge_features: (E, edge_feat_dim)
    Output:
        accelerations: (N, dim)  normalized

    Graph construction (radius_graph) is NOT included — it stays in Rust.
    """

    def __init__(self, simulator: LearnedSimulator):
        super().__init__()
        self.node_encoder = simulator.node_encoder
        self.edge_encoder = simulator.edge_encoder
        self.processor = simulator.processor
        self.decoder = simulator.decoder

    def forward(
        self,
        node_features: Tensor,   # (N, node_feat_dim)
        edge_index: Tensor,      # (2, E) int64
        edge_features: Tensor,   # (E, edge_feat_dim)
    ) -> Tensor:
        node_latents = self.node_encoder(node_features)
        edge_latents = self.edge_encoder(edge_features)
        node_latents, _ = self.processor(node_latents, edge_index, edge_latents)
        return self.decoder(node_latents)


def export_to_onnx(
    simulator: LearnedSimulator,
    output_path: str | Path,
    n_particles: int = 100,
    n_edges: int = 500,
) -> Path:
    """Export the GNS core (Encoder+Processor+Decoder) to ONNX opset 17.

    Args:
        simulator:   Trained LearnedSimulator
        output_path: Path to write the .onnx file
        n_particles: Dummy N for tracing (any value works; axes are dynamic)
        n_edges:     Dummy E for tracing

    Returns:
        Path to the written ONNX file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = simulator.config
    node_feat_dim = (
        (cfg.input_sequence_length - 1) * cfg.dim
        + 2 * cfg.dim
        + cfg.particle_type_embedding_dim
    )
    edge_feat_dim = cfg.dim + 1

    core = _GNSCore(simulator).eval()

    dummy_node_features = torch.randn(n_particles, node_feat_dim)
    dummy_edge_index = torch.zeros(2, n_edges, dtype=torch.int64)
    dummy_edge_features = torch.randn(n_edges, edge_feat_dim)

    torch.onnx.export(
        core,
        (dummy_node_features, dummy_edge_index, dummy_edge_features),
        str(output_path),
        opset_version=17,
        input_names=["node_features", "edge_index", "edge_features"],
        output_names=["accelerations"],
        dynamic_axes={
            "node_features": {0: "N"},
            "edge_index": {1: "E"},
            "edge_features": {0: "E"},
            "accelerations": {0: "N"},
        },
    )
    print(f"ONNX model exported to: {output_path}")
    return output_path


def save_model_config(
    simulator: LearnedSimulator,
    output_path: str | Path,
) -> Path:
    """Rust PhysicsEngine 초기화에 필요한 모든 정보를 model_config.json으로 저장.

    저장 항목:
        dim, seq_len, connectivity_radius, dt,
        bounds, vel_mean/std, acc_mean/std,
        type_embedding (num_types × embed_dim),
        num_particle_types, particle_type_embedding_dim
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = simulator.config
    meta = simulator.metadata

    def to_list(t) -> list:
        if isinstance(t, torch.Tensor):
            return t.detach().float().cpu().numpy().tolist()
        return list(t)

    config_dict = {
        "dim": cfg.dim,
        "seq_len": cfg.input_sequence_length,
        "connectivity_radius": float(simulator.connectivity_radius),
        "dt": float(meta["dt"]),
        "bounds": meta["bounds"],
        "vel_mean": to_list(meta["vel_mean"]),
        "vel_std":  to_list(meta["vel_std"]),
        "acc_mean": to_list(meta["acc_mean"]),
        "acc_std":  to_list(meta["acc_std"]),
        "type_embedding": simulator.type_embedding.weight.detach()
                            .float().cpu().numpy().tolist(),
        "num_particle_types": cfg.num_particle_types,
        "particle_type_embedding_dim": cfg.particle_type_embedding_dim,
    }

    with open(output_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"Model config saved to: {output_path}")
    return output_path
