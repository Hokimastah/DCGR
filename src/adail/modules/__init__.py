from .continual import (
    class_balanced_focal_loss,
    effective_number_weights,
    logit_distillation_loss,
    old_new_margin_ranking_loss,
    resolve_focal_beta,
)
from .ordinal import ordinal_constraint_loss, ordinal_expected_value
from .prototype import PrototypeBank

__all__ = [
    "PrototypeBank",
    "class_balanced_focal_loss",
    "effective_number_weights",
    "logit_distillation_loss",
    "old_new_margin_ranking_loss",
    "ordinal_constraint_loss",
    "ordinal_expected_value",
    "resolve_focal_beta",
]
