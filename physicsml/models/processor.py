from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MessagePassing

from physicsml.models.encoder import build_mlp


class InteractionNetwork(MessagePassing):
    """Single GNS message-passing step with residual connections on both nodes and edges.

    forward()은 propagate()를 사용하지 않고 순수 PyTorch scatter_add_로 직접 구현한다.
    이는 torch_scatter C++ extension이 torch.onnx.export 트레이싱을 방해하기 때문이다.
    MessagePassing 상속은 Processor가 aggr 설정을 참조하는 경우를 위해 유지한다.
    """

    def __init__(self, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__(aggr="add")
        self.latent_dim = latent_dim

        # Edge update MLP: [x_i, x_j, e_ij] → new edge latent
        self.edge_mlp = build_mlp(
            input_dim=latent_dim * 3,
            hidden_dim=hidden_dim,
            output_dim=latent_dim,
            num_hidden_layers=num_layers,
        )
        self.edge_norm = nn.LayerNorm(latent_dim)

        # Node update MLP: [x_i, aggregated_messages] → new node latent
        self.node_mlp = build_mlp(
            input_dim=latent_dim * 2,
            hidden_dim=hidden_dim,
            output_dim=latent_dim,
            num_hidden_layers=num_layers,
        )
        self.node_norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        x: Tensor,           # (N, latent_dim)
        edge_index: Tensor,  # (2, E)
        edge_attr: Tensor,   # (E, latent_dim)
    ) -> tuple[Tensor, Tensor]:
        """Returns (updated_node_latents, updated_edge_latents) with residuals.

        propagate() 없이 순수 PyTorch ATen ops만 사용 → ONNX opset 17 트레이싱 가능.

        Convention (PyG source_to_target):
            edge_index[0] = sender (row)
            edge_index[1] = receiver (col)
        """
        row, col = edge_index[0], edge_index[1]  # sender, receiver

        # --- 엣지 업데이트 ---
        x_i = x[col]   # (E, latent_dim) receiver features
        x_j = x[row]   # (E, latent_dim) sender features
        combined_edge = torch.cat([x_i, x_j, edge_attr], dim=-1)  # (E, 3*latent_dim)
        new_edge_attr = self.edge_norm(self.edge_mlp(combined_edge))  # (E, latent_dim)

        # --- 집계: receiver 인덱스에 합산 (scatter_add_) ---
        aggr = torch.zeros(x.shape[0], self.latent_dim, device=x.device, dtype=x.dtype)
        aggr.scatter_add_(0, col.unsqueeze(-1).expand_as(new_edge_attr), new_edge_attr)

        # --- 노드 업데이트 ---
        combined_node = torch.cat([x, aggr], dim=-1)  # (N, 2*latent_dim)
        new_x = self.node_norm(self.node_mlp(combined_node))  # (N, latent_dim)

        # --- 잔차 ---
        return new_x + x, new_edge_attr + edge_attr


class Processor(nn.Module):
    """Stack of M independent InteractionNetwork layers (no weight sharing).

    Each layer is an independent instance following the GNS paper.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_mp_steps: int,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            InteractionNetwork(latent_dim, hidden_dim, num_layers)
            for _ in range(num_mp_steps)
        ])

    def forward(
        self,
        x: Tensor,           # (N, latent_dim)
        edge_index: Tensor,  # (2, E)
        edge_attr: Tensor,   # (E, latent_dim)
    ) -> tuple[Tensor, Tensor]:
        """Apply each InteractionNetwork sequentially.

        Returns:
            (final_node_latents (N, latent_dim), final_edge_latents (E, latent_dim))
        """
        for layer in self.layers:
            x, edge_attr = layer(x, edge_index, edge_attr)
        return x, edge_attr
