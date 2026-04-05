from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from physicsml.models.encoder import build_mlp


class Decoder(nn.Module):
    """Decode node latents to per-particle accelerations.

    No LayerNorm on output — raw values are used as normalized accelerations.

    Input:  (N, latent_dim)
    Output: (N, dim)
    """

    def __init__(self, latent_dim: int, hidden_dim: int, num_layers: int, output_dim: int):
        super().__init__()
        self.mlp = build_mlp(latent_dim, hidden_dim, output_dim, num_layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)
