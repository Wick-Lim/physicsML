from __future__ import annotations

import torch.nn as nn
from torch import Tensor


def build_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_hidden_layers: int,
    activate_final: bool = False,
) -> nn.Sequential:
    """Build an MLP with ReLU activations.

    Architecture:
        Linear(input_dim → hidden_dim) + ReLU
        [Linear(hidden_dim → hidden_dim) + ReLU] * num_hidden_layers
        Linear(hidden_dim → output_dim)
        [ReLU] if activate_final
    """
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
    for _ in range(num_hidden_layers):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, output_dim))
    if activate_final:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class NodeEncoder(nn.Module):
    """Encode raw node features into latent space.

    Input:  (N, input_dim)
    Output: (N, latent_dim)  — followed by LayerNorm
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.mlp = build_mlp(input_dim, hidden_dim, latent_dim, num_layers)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.mlp(x))


class EdgeEncoder(nn.Module):
    """Encode raw edge features into latent space.

    Input:  (E, input_dim)
    Output: (E, latent_dim)  — followed by LayerNorm
    """

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.mlp = build_mlp(input_dim, hidden_dim, latent_dim, num_layers)
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.mlp(x))
