from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class OptimConfig:
    """Optimizer defaults following the proposal protocol: SGD + momentum.

    The 0.6 options below are all off by default, so 0.5 runs are reproduced
    exactly: one parameter group at ``lr`` and a constant learning rate.

    * ``head_lr`` / ``backbone_lr``: separate learning rates for the
      classifier side (classifier with its logit scale, drift aligner, and any
      other non-backbone parameter) and for the backbone. ``None`` means
      ``lr``. LO2LN trains its classifier at 0.1 and its convnet groups at a
      fraction of that.
    * ``base_milestones`` / ``incremental_milestones``: epochs at which every
      group's learning rate is multiplied by ``lr_decay`` (MultiStepLR), for
      the first task and for later tasks. Empty means a constant rate.
    * ``grad_clip_value``: clamp every gradient element to
      ``[-grad_clip_value, grad_clip_value]`` before the step, as LO2LN does
      with a hook at 5.0. ``None`` disables it.
    """

    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    nesterov: bool = False
    head_lr: float | None = None
    backbone_lr: float | None = None
    base_milestones: list[int] = field(default_factory=list)
    incremental_milestones: list[int] = field(default_factory=list)
    lr_decay: float = 0.1
    grad_clip_value: float | None = None

    def __post_init__(self) -> None:
        for name in ("lr", "head_lr", "backbone_lr"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.lr_decay <= 1.0:
            raise ValueError("lr_decay must be in (0, 1]")
        for name in ("base_milestones", "incremental_milestones"):
            milestones = [int(m) for m in getattr(self, name)]
            if any(m <= 0 for m in milestones) or milestones != sorted(set(milestones)):
                raise ValueError(f"{name} must be strictly increasing positive epochs")
            setattr(self, name, milestones)
        if self.grad_clip_value is not None and self.grad_clip_value <= 0:
            raise ValueError("grad_clip_value must be positive")

    def milestones_for_task(self, task_idx: int) -> list[int]:
        return list(self.base_milestones if task_idx == 0 else self.incremental_milestones)


@dataclass
class DataConfig:
    """Dataset and class-incremental scenario settings."""

    dataset_name: str = "generic"
    root: str | None = None
    scenario: str = "3-2"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    class_order: list[int] | None = None


# Settings that turn ADAIL into DCGR (Drift-Compensated Gaussian Rebalancing).
# One correction for imbalance (class-balanced sampling, then a balanced
# classifier refit in feature space) instead of stacked re-weighting.
DCGR_DEFAULTS: dict[str, Any] = {
    "memory_quota_mode": "equal",
    "memory_selection": "herding",
    "memory_budget": "per_seen_class",
    "class_weight_counts": "effective",
    "use_class_balanced_focal": False,
    "logit_adjust_tau": 0.0,
    "gaussian_bank": True,
    "drift_compensation": "exemplar",
    "recalibrate_classifier": True,
    "report_all_heads": True,
}

# DCGR on a DER/LO2LN-style concatenated representation (0.8). Everything that
# decides old-vs-new bias follows LO2LN (concat branches, frozen old-class
# weights, a stability phase that only trains new-class weights on the frozen
# coordinates, UCIR ranking 10 x margin 0.4 in cosine space, distillation on
# every sample). The classifier is not refit on training features (they are
# memorized after the base task); a held-out bias correction such as BiC is the
# intended replacement. The Gaussian bank stays for the ncm/mahalanobis heads.
DCGR_CONCAT_DEFAULTS: dict[str, Any] = {
    **DCGR_DEFAULTS,
    "expansion_mode": "concat",
    "concat_classifier_init": "random",
    "freeze_old_classifier_weights": True,
    "recalibrate_classifier": False,
    "use_class_balanced_focal": True,
    "focal_gamma": 1.0,
    "old_focal_gamma": 0.5,
    "lambda_aux": 1.0,
    "lambda_distill": 1.0,
    "distill_temperature": 2.0,
    "distill_memory_only": False,
    "lambda_ranking": 10.0,
    "ranking_margin": 0.4,
    "ranking_space": "cosine",
    "ranking_topk": 1,
    "ordinal_aware_margin": False,
    "old_phase_distill_multiplier": 1.0,
    "old_phase_ranking_multiplier": 1.0,
}


@dataclass
class ADAILConfig:
    """Configuration for the enhanced ADAIL multi-loss objective.

    The defaults keep ADAIL's drift/prototype/ordinal components and enable the
    most useful ideas validated by LO2LN: cosine classification, imprinted class
    weights, class-balanced focal loss, logit distillation, margin ranking,
    balanced replay, alternating stability/plasticity phases, and selective
    high-level representation expansion.
    """

    num_classes: int
    feature_dim: int = 512
    memory_size: int = 2000
    prototype_momentum: float = 0.9
    prototype_margin: float = 1.0
    lambda_proto: float = 0.2
    lambda_sep: float = 0.1
    lambda_ordinal: float = 0.1
    use_ordinal: bool = False
    mask_unseen_classes: bool = True

    # Cosine classifier and prototype-based initialization.
    classifier_type: str = "cosine"
    cosine_scale: float = 10.0
    learnable_cosine_scale: bool = True
    imprint_new_classes: bool = True

    # Class-balanced focal classification & logit adjustment.
    use_class_balanced_focal: bool = True
    focal_beta: float = 0.999
    adaptive_focal_beta: bool = True
    focal_gamma: float = 1.0
    old_focal_beta: float = 0.999
    old_focal_gamma: float = 0.5
    logit_adjust_tau: float = 0.5

    # LO2LN-inspired auxiliary, distillation, and margin objectives.
    lambda_aux: float = 0.5
    lambda_distill: float = 1.0
    distill_temperature: float = 2.0
    distill_memory_only: bool = True
    distill_confidence_threshold: float = 0.0
    lambda_ranking: float = 0.5
    ranking_margin: float = 0.2
    ranking_topk: int = 1
    # Space the ranking margin is measured in. "cosine" compares raw cosine
    # similarities (as LO2LN does), so the margin does not shrink by the learned
    # classifier scale. "logit" reproduces 0.4.0, which compared scaled logits.
    ranking_space: str = "cosine"
    ordinal_aware_margin: bool = True

    # Alternating plasticity (new) and stability (old) optimization.
    alternating_objectives: bool = True
    old_phase_frequency: int = 2
    old_phase_distill_multiplier: float = 1.5
    old_phase_ranking_multiplier: float = 1.5

    # Balanced current-data/replay batches.
    balanced_replay: bool = True
    balanced_base_sampling: bool = True
    replay_memory_fraction: float = 0.5
    sampler_seed: int = 1993
    # "proportional" gives memory n_old / n_seen of every batch so every seen
    # class receives about the same number of slots. "fixed" gives memory
    # replay_memory_fraction (legacy 0.4.0 behavior).
    replay_fraction_mode: str = "proportional"
    # "pool" ends an epoch after one pass over current samples plus exemplars at
    # the full batch size. "current" follows current-task size only (legacy).
    replay_epoch_length: str = "pool"
    # Keep exemplars as indices into the training dataset and reload them
    # through its random training transform on every replay.
    replay_reaugment: bool = True

    # Selective expansion duplicates only the high-level ResNet block (layer4)
    # for every new task; the shared trunk and earlier branches are frozen.
    dynamic_expansion: bool = True
    dynamic_gate_init: float = -2.0
    freeze_shared_after_base: bool = True
    # How branch outputs are combined. "residual" (0.5-0.7) adds each new
    # branch, through a gated projection, onto one feature_dim vector, so the
    # features of old classes move whenever the new branch learns. "concat"
    # (0.8, DER/LO2LN) concatenates them: the feature grows by feature_dim per
    # task and the coordinates of earlier branches never change.
    expansion_mode: str = "residual"
    # concat only: how the classifier columns of a new branch start. "random"
    # (LO2LN) uses small uniform noise, so every class keeps relying on the
    # frozen coordinates until training gives the new branch weight. "copy"
    # duplicates the previous branch's columns.
    concat_classifier_init: str = "random"
    # concat only (LO2LN): old-class weights on the old coordinates never move
    # again. In the stability ("old") phase the new branch and every weight on
    # its coordinates are frozen as well, so that phase only trains new-class
    # weights on the frozen old coordinates: it teaches new classes to stay
    # off old-class features. Residual mode instead freezes the new-class rows
    # in that phase (0.5-0.7 behaviour).
    freeze_old_classifier_weights: bool = True

    # "per_seen_class" keeps (memory_size // num_classes) * n_seen exemplars,
    # matching LO2LN/iCaRL fixed memory per class. "global" uses memory_size from
    # task 0.
    memory_budget: str = "per_seen_class"

    # Adaptive quota + representative/uncertain/diverse exemplar selection.
    memory_alpha_uncertainty: float = 1.0
    memory_beta_forgetting: float = 1.0
    memory_gamma_rarity: float = 1.0
    memory_selection: str = "hybrid"
    memory_representative_fraction: float = 0.6
    memory_uncertainty_fraction: float = 0.2
    forgetting_source: str = "auto"

    # Keep the test logits of every task in ``ADAILTrainer.logit_records`` (and
    # write them with ``save_logit_records``) for post-hoc calibration such as
    # logit adjustment. Off by default; it does not change training.
    save_logits: bool = False

    # ------------------------------------------------------------------
    # 0.7: DCGR (Drift-Compensated Gaussian Rebalancing). Every option below
    # defaults to the 0.6 behaviour; configs/dcgr/ turns them on.
    # ------------------------------------------------------------------
    # "adaptive" spreads memory by uncertainty/forgetting/rarity (0.4-0.6).
    # "equal" gives every seen class the same quota, like iCaRL/LO2LN. With
    # adaptive quotas a frequent but hard class (HAM10000 NV/MEL/BKL) can be
    # left with 5-10 exemplars, and an old class can never win quota back.
    memory_quota_mode: str = "adaptive"
    # Counts behind class-balanced weights, logit adjustment and the ordinal
    # weights. "observed" uses the raw dataset counts (0.6). "effective" uses
    # how often each class is actually drawn by the active sampler, so a
    # balanced sampler is not corrected a second time.
    class_weight_counts: str = "observed"
    # Fit one Gaussian per class (mean + covariance of its clean features) when
    # the class is new and all of its data is available.
    gaussian_bank: bool = False
    gaussian_shrinkage: float = 0.1
    gaussian_cov_scale: float = 1.0
    # "exemplar": after each incremental task, shift old-class Gaussians by the
    # mean teacher->student feature change measured on their exemplars.
    drift_compensation: str = "none"
    drift_compensate_covariance: bool = True
    # Retrain the classifier alone, after each task, on class-balanced real +
    # Gaussian features (needs gaussian_bank).
    recalibrate_classifier: bool = False
    recalibrate_base_task: bool = True
    recalib_epochs: int = 30
    recalib_samples_per_class: int = 256
    recalib_real_fraction: float = 0.5
    recalib_lr: float = 0.05
    recalib_weight_decay: float = 5e-4
    recalib_batch_size: int = 128
    recalib_train_scale: bool = True
    # Head used for every reported metric: "classifier", "ncm" (cosine to the
    # Gaussian means) or "mahalanobis" (shrunk class covariances).
    inference_head: str = "classifier"
    # Also report balanced accuracy / F1 / old->new of every available head
    # (metrics "head_<name>_<metric>") from the same run.
    report_all_heads: bool = False
    optimizer: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        if self.classifier_type not in {"cosine", "linear"}:
            raise ValueError("classifier_type must be 'cosine' or 'linear'")
        if self.expansion_mode not in {"residual", "concat"}:
            raise ValueError("expansion_mode must be 'residual' or 'concat'")
        if self.concat_classifier_init not in {"random", "copy"}:
            raise ValueError("concat_classifier_init must be 'random' or 'copy'")
        if not 0.0 <= self.replay_memory_fraction < 1.0:
            raise ValueError("replay_memory_fraction must be in [0, 1)")
        if self.replay_fraction_mode not in {"fixed", "proportional"}:
            raise ValueError("replay_fraction_mode must be 'fixed' or 'proportional'")
        if self.replay_epoch_length not in {"current", "pool"}:
            raise ValueError("replay_epoch_length must be 'current' or 'pool'")
        if self.ranking_space not in {"cosine", "logit"}:
            raise ValueError("ranking_space must be 'cosine' or 'logit'")
        if self.memory_budget not in {"global", "per_seen_class"}:
            raise ValueError("memory_budget must be 'global' or 'per_seen_class'")
        if self.forgetting_source not in {"auto", "train", "val", "test"}:
            raise ValueError("forgetting_source must be 'auto', 'train', 'val', or 'test'")
        if self.logit_adjust_tau < 0.0:
            raise ValueError("logit_adjust_tau must be non-negative")
        if self.old_phase_frequency < 1:
            raise ValueError("old_phase_frequency must be positive")
        if self.ranking_topk < 1:
            raise ValueError("ranking_topk must be positive")
        if self.memory_selection not in {"hybrid", "herding", "uncertainty", "random"}:
            raise ValueError("memory_selection must be hybrid, herding, uncertainty, or random")
        fractions = self.memory_representative_fraction + self.memory_uncertainty_fraction
        if not 0.0 <= self.memory_representative_fraction <= 1.0:
            raise ValueError("memory_representative_fraction must be in [0, 1]")
        if not 0.0 <= self.memory_uncertainty_fraction <= 1.0:
            raise ValueError("memory_uncertainty_fraction must be in [0, 1]")
        if fractions > 1.0:
            raise ValueError("representative + uncertainty fractions cannot exceed 1")
        if self.memory_quota_mode not in {"adaptive", "equal"}:
            raise ValueError("memory_quota_mode must be 'adaptive' or 'equal'")
        if self.class_weight_counts not in {"observed", "effective"}:
            raise ValueError("class_weight_counts must be 'observed' or 'effective'")
        if self.drift_compensation not in {"none", "exemplar"}:
            raise ValueError("drift_compensation must be 'none' or 'exemplar'")
        if self.inference_head not in {"classifier", "ncm", "mahalanobis"}:
            raise ValueError("inference_head must be 'classifier', 'ncm' or 'mahalanobis'")
        if not 0.0 <= self.gaussian_shrinkage <= 1.0:
            raise ValueError("gaussian_shrinkage must be in [0, 1]")
        if self.gaussian_cov_scale <= 0.0:
            raise ValueError("gaussian_cov_scale must be positive")
        if not 0.0 <= self.recalib_real_fraction <= 1.0:
            raise ValueError("recalib_real_fraction must be in [0, 1]")
        needs_bank = (
            self.recalibrate_classifier
            or self.drift_compensation != "none"
            or self.inference_head != "classifier"
        )
        if needs_bank and not self.gaussian_bank:
            raise ValueError(
                "recalibrate_classifier, drift_compensation and the ncm/mahalanobis "
                "heads need gaussian_bank=True"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def dcgr(cls, num_classes: int, **overrides: Any) -> ADAILConfig:
        """A config with every DCGR component on; ``overrides`` win."""

        return cls(num_classes=num_classes, **{**DCGR_DEFAULTS, **overrides})

    @classmethod
    def dcgr_concat(cls, num_classes: int, **overrides: Any) -> ADAILConfig:
        """DCGR on a concatenated (DER/LO2LN) representation; ``overrides`` win."""

        return cls(num_classes=num_classes, **{**DCGR_CONCAT_DEFAULTS, **overrides})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ADAILConfig:
        payload = dict(data)
        optim = payload.get("optimizer", {})
        if isinstance(optim, dict):
            payload["optimizer"] = OptimConfig(**optim)
        data_cfg = payload.get("data", {})
        if isinstance(data_cfg, dict):
            payload["data"] = DataConfig(**data_cfg)
        return cls(**payload)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ADAILConfig:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
