from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def acceleration_loss(
    pred_acc: Tensor,
    target_acc: Tensor,
    non_kinematic_mask: Tensor | None = None,
) -> Tensor:
    """MSE loss on normalized accelerations, optionally masked to non-boundary particles.

    Args:
        pred_acc:           (N, dim) predicted normalized accelerations
        target_acc:         (N, dim) ground-truth normalized accelerations
        non_kinematic_mask: (N,) bool — True for particles that are free to move.
                            If None, all particles are included.

    Returns:
        Scalar loss.
    """
    if non_kinematic_mask is not None:
        pred_acc = pred_acc[non_kinematic_mask]
        target_acc = target_acc[non_kinematic_mask]

    return F.mse_loss(pred_acc, target_acc)
