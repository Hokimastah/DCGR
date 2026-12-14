"""ADAIL: Adaptive Drift-Aware Incremental Learning.

A PyTorch research library for class-incremental medical image classification.
"""

from .baselines import build_lo2ln_command, get_lo2ln_experiment
from .config import DCGR_CONCAT_DEFAULTS, DCGR_DEFAULTS, ADAILConfig, DataConfig, OptimConfig
from .metrics import (
    accuracy,
    average_accuracy,
    average_forgetting,
    average_incremental_accuracy,
    mean_absolute_error,
    old_to_new_confusion,
    per_class_accuracy,
    quadratic_weighted_kappa,
)
from .models import ADAILNet
from .trainer import ADAILTrainer

__all__ = [
    "ADAILConfig",
    "DCGR_DEFAULTS",
    "DCGR_CONCAT_DEFAULTS",
    "DataConfig",
    "OptimConfig",
    "ADAILNet",
    "ADAILTrainer",
    "build_lo2ln_command",
    "get_lo2ln_experiment",
    "accuracy",
    "average_accuracy",
    "average_forgetting",
    "average_incremental_accuracy",
    "mean_absolute_error",
    "old_to_new_confusion",
    "per_class_accuracy",
    "quadratic_weighted_kappa",
]

__version__ = "0.8.0"
