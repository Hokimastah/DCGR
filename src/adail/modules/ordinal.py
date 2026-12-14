from __future__ import annotations

import torch
from torch.nn import functional as F


def ordinal_expected_value(logits: torch.Tensor) -> torch.Tensor:
    """Return expected class index from logits."""

    probs = F.softmax(logits, dim=1)
    class_positions = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
    return probs @ class_positions


def ordinal_constraint_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    normalize: bool = True,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """MAE-based ordinal consistency loss.

    This is most useful when class labels are ordered by disease severity, e.g.
    EyePACS: No DR -> Mild -> Moderate -> Severe -> Proliferative.
    When ``class_weights`` is provided, errors are weighted per class so
    majority classes do not dominate ordinal regression on imbalanced datasets.
    """

    pred = ordinal_expected_value(logits)
    target = labels.to(pred.dtype)
    errors = torch.abs(pred - target)
    if class_weights is not None:
        weights = class_weights.to(device=errors.device, dtype=errors.dtype).gather(
            0, labels.to(device=errors.device, dtype=torch.long)
        )
        loss = (errors * weights).mean()
    else:
        loss = errors.mean()
    if normalize and logits.shape[1] > 1:
        loss = loss / float(logits.shape[1] - 1)
    return loss
