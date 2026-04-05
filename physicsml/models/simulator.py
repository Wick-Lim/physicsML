from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import radius_graph

from physicsml.config.defaults import ModelConfig
from physicsml.data.preprocessing import (
    compute_boundary_distances,
    compute_velocity_sequence,
    denormalize,
    normalize,
)
from physicsml.models.decoder import Decoder
from physicsml.models.encoder import EdgeEncoder, NodeEncoder
from physicsml.models.processor import Processor


class LearnedSimulator(nn.Module):
    """Full GNS pipeline: preprocessing → encode → process → decode → integrate.

    During training, forward() returns normalized predicted accelerations.
    For inference, use predict_positions() to get the next particle positions.

    The ONNX export boundary is the encode→process→decode portion only
    (inputs: node_features, edge_index, edge_features; output: accelerations).
    Graph construction (radius search) stays in Rust for WASM deployment.
    """

    def __init__(self, config: ModelConfig, metadata: dict):
        super().__init__()
        self.config = config
        self.metadata = metadata

        # Connectivity radius from metadata (overrides config default if present)
        self.connectivity_radius: float = metadata.get(
            "default_connectivity_radius", config.connectivity_radius
        )

        # Node feature dimension:
        # velocity_features: (seq_len - 1) * dim
        # boundary_distances: 2 * dim
        # type_embedding: particle_type_embedding_dim
        node_input_dim = (
            (config.input_sequence_length - 1) * config.dim
            + 2 * config.dim
            + config.particle_type_embedding_dim
        )
        # Edge feature dimension: displacement (dim) + distance (1)
        edge_input_dim = config.dim + 1

        self.type_embedding = nn.Embedding(config.num_particle_types, config.particle_type_embedding_dim)

        self.node_encoder = NodeEncoder(
            input_dim=node_input_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.mlp_hidden_dim,
            num_layers=config.mlp_num_layers,
        )
        self.edge_encoder = EdgeEncoder(
            input_dim=edge_input_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.mlp_hidden_dim,
            num_layers=config.mlp_num_layers,
        )
        self.processor = Processor(
            latent_dim=config.latent_dim,
            hidden_dim=config.mlp_hidden_dim,
            num_layers=config.mlp_num_layers,
            num_mp_steps=config.num_mp_steps,
        )
        self.decoder = Decoder(
            latent_dim=config.latent_dim,
            hidden_dim=config.mlp_hidden_dim,
            num_layers=config.mlp_num_layers,
            output_dim=config.dim,
        )

    def _compute_graph_connectivity(
        self,
        positions: Tensor,                   # (N_total, dim)
        n_particles_per_example: Tensor,     # (B,)
    ) -> Tensor:
        """Build radius graph edges, handling per-example batching.

        Returns:
            edge_index: (2, E) with global node indices
        """
        # Build a PyG batch vector: batch[i] = example index for particle i
        batch = torch.repeat_interleave(
            torch.arange(len(n_particles_per_example), device=positions.device),
            n_particles_per_example,
        )
        edge_index = radius_graph(
            positions,
            r=self.connectivity_radius,
            batch=batch,
            loop=False,
            max_num_neighbors=64,
        )
        return edge_index

    def _encoder_preprocessor(
        self,
        position_sequence: Tensor,            # (N_total, seq_len, dim)
        n_particles_per_example: Tensor,      # (B,)
        particle_types: Tensor,               # (N_total,) int64
        material_property: Tensor | None = None,  # (N_total,) optional
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute node features, edge_index, and edge features.

        Returns:
            node_features: (N_total, node_input_dim)
            edge_index:    (2, E)
            edge_features: (E, edge_input_dim)
        """
        # -- Velocity features --
        # shape: (N, seq_len-1, dim) → flatten → (N, (seq_len-1)*dim)
        velocities = compute_velocity_sequence(position_sequence)
        vel_flat = velocities.reshape(velocities.shape[0], -1)
        vel_mean = self.metadata["vel_mean"].to(vel_flat.device)
        vel_std = self.metadata["vel_std"].to(vel_flat.device)
        # Repeat mean/std for each velocity step
        n_steps = self.config.input_sequence_length - 1
        vel_mean_rep = vel_mean.repeat(n_steps)
        vel_std_rep = vel_std.repeat(n_steps)
        vel_norm = normalize(vel_flat, vel_mean_rep, vel_std_rep)

        # -- Boundary distances --
        current_positions = position_sequence[:, -1]  # (N, dim)
        boundary_dists = compute_boundary_distances(
            current_positions, self.metadata["bounds"], self.connectivity_radius
        )
        # Normalize to [0, 1]
        boundary_dists = boundary_dists / self.connectivity_radius

        # -- Particle type embedding --
        type_emb = self.type_embedding(particle_types)  # (N, embed_dim)

        node_features = torch.cat([vel_norm, boundary_dists, type_emb], dim=-1)

        # -- Graph connectivity --
        edge_index = self._compute_graph_connectivity(current_positions, n_particles_per_example)

        # -- Edge features: displacement + distance --
        row, col = edge_index[0], edge_index[1]
        displacement = current_positions[col] - current_positions[row]  # (E, dim)
        distance = displacement.norm(dim=-1, keepdim=True)               # (E, 1)
        edge_features = torch.cat([
            displacement / self.connectivity_radius,
            distance / self.connectivity_radius,
        ], dim=-1)  # (E, dim+1)

        return node_features, edge_index, edge_features

    def _forward_core(
        self,
        node_features: Tensor,   # (N, node_input_dim)
        edge_index: Tensor,      # (2, E)
        edge_features: Tensor,   # (E, edge_input_dim)
    ) -> Tensor:
        """Encode → Process → Decode.

        This is the ONNX export boundary.

        Returns:
            normalized_accelerations: (N, dim)
        """
        node_latents = self.node_encoder(node_features)
        edge_latents = self.edge_encoder(edge_features)
        node_latents, _ = self.processor(node_latents, edge_index, edge_latents)
        return self.decoder(node_latents)

    def predict_accelerations(
        self,
        position_sequence: Tensor,
        n_particles_per_example: Tensor,
        particle_types: Tensor,
        material_property: Tensor | None = None,
    ) -> Tensor:
        """Predict normalized accelerations for the next time step.

        Returns:
            normalized_accelerations: (N, dim)
        """
        node_features, edge_index, edge_features = self._encoder_preprocessor(
            position_sequence, n_particles_per_example, particle_types, material_property
        )
        return self._forward_core(node_features, edge_index, edge_features)

    def predict_positions(
        self,
        position_sequence: Tensor,
        n_particles_per_example: Tensor,
        particle_types: Tensor,
        material_property: Tensor | None = None,
    ) -> Tensor:
        """Predict next particle positions via semi-implicit Euler integration.

        Steps:
            1. Predict normalized accelerations
            2. Denormalize accelerations
            3. Compute current velocity: v_t = x_t - x_{t-1}
            4. Semi-implicit Euler:
                   v_{t+1} = v_t + a_t * dt
                   x_{t+1} = x_t + v_{t+1} * dt

        Returns:
            next_positions: (N, dim)
        """
        norm_acc = self.predict_accelerations(
            position_sequence, n_particles_per_example, particle_types, material_property
        )
        acc = denormalize(norm_acc, self.metadata["acc_mean"], self.metadata["acc_std"])

        dt = self.metadata["dt"]
        current_pos = position_sequence[:, -1]   # (N, dim)
        prev_pos = position_sequence[:, -2]      # (N, dim)
        velocity = current_pos - prev_pos        # (N, dim)  (unnormalized, per-step)

        new_velocity = velocity + acc * dt
        next_positions = current_pos + new_velocity * dt
        return next_positions

    def forward(
        self,
        position_sequence: Tensor,
        n_particles_per_example: Tensor,
        particle_types: Tensor,
        material_property: Tensor | None = None,
    ) -> Tensor:
        """Training forward pass — returns normalized predicted accelerations."""
        return self.predict_accelerations(
            position_sequence, n_particles_per_example, particle_types, material_property
        )
