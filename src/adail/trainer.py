from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import ADAILConfig
from .data import (
    BalancedReplayBatchSampler,
    ClassIncrementalScenario,
    DatasetSubsetByClass,
    ReplayDataset,
)
from .memory import Exemplar, ExemplarMemory
from .metrics import (
    accuracy,
    average_accuracy,
    average_forgetting,
    average_incremental_accuracy,
    classification_metrics,
    mean_absolute_error,
    old_to_new_confusion,
    per_class_accuracy,
    quadratic_weighted_kappa,
)
from .models import ADAILNet
from .models.adail_model import lift_index
from .modules import (
    class_balanced_focal_loss,
    effective_number_weights,
    logit_distillation_loss,
    old_new_margin_ranking_loss,
    ordinal_constraint_loss,
    resolve_focal_beta,
)
from .rebalance import (
    GaussianClassBank,
    compensate_drift,
    extract_features,
    recalibrate_classifier,
)


@dataclass
class TaskResult:
    task_index: int
    new_classes: list[int]
    seen_classes: list[int]
    metrics: dict[str, float] = field(default_factory=dict)
    per_class_accuracy: dict[int, float] = field(default_factory=dict)
    memory_quotas: dict[int, int] = field(default_factory=dict)
    epoch_logs: list[dict[str, Any]] = field(default_factory=list)


class ADAILTrainer:
    """Enhanced ADAIL class-incremental trainer.

    The trainer combines ADAIL's drift-aware prototypes and adaptive quota with
    LO2LN-inspired representation expansion, alternating objectives, cosine
    classification, focal rebalancing, logits distillation, auxiliary learning,
    and old-vs-new margin ranking. Only current-task data and stored exemplars
    are available after the base task.
    """

    def __init__(
        self,
        model: ADAILNet,
        config: ADAILConfig,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = torch.device(device)
        self.memory = ExemplarMemory(
            max_size=config.memory_size,
            alpha_uncertainty=config.memory_alpha_uncertainty,
            beta_forgetting=config.memory_beta_forgetting,
            gamma_rarity=config.memory_gamma_rarity,
            quota_mode=config.memory_quota_mode,
        )
        # DCGR: per-class Gaussians in feature space (0.7).
        self.gaussian_bank: GaussianClassBank | None = (
            GaussianClassBank(
                int(getattr(model, "feature_dim", config.feature_dim)),
                shrinkage=config.gaussian_shrinkage,
                cov_scale=config.gaussian_cov_scale,
            )
            if config.gaussian_bank
            else None
        )
        self.best_class_scores: dict[int, float] = {}
        self.current_class_scores: dict[int, float] = {}
        self.class_forgetting: dict[int, float] = {}
        self.observed_class_counts: dict[int, int] = {}
        self.current_seen_classes: list[int] = list(range(config.num_classes))
        # Filled when config.save_logits is on: one entry per (task, split).
        self.logit_records: list[dict[str, Any]] = []
        # Training samples per class available in the current task (current data
        # plus exemplars) and effective exposure counts seen per epoch.
        self.current_train_counts: dict[int, int] = {}
        self.current_effective_train_counts: dict[int, int] = {}
        # concat mode: width of the representation before this task's branch
        # (None while there is no frozen block).
        self.frozen_feature_dim: int | None = None

    def parameter_groups(self) -> list[dict[str, Any]]:
        """Trainable parameters split into a backbone group and a head group.

        The head group is every trainable parameter outside ``model.backbone``:
        the classifier (with its logit scale), the drift aligner, and anything
        else attached to the model. Each parameter appears in exactly one group.
        Without ``head_lr``/``backbone_lr`` a single group at ``lr`` is returned,
        which is the 0.5 optimizer.
        """

        opt = self.config.optimizer
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if opt.head_lr is None and opt.backbone_lr is None:
            return [{"params": trainable, "lr": opt.lr, "name": "all"}]
        backbone = getattr(self.model, "backbone", None)
        backbone_ids = (
            {id(p) for p in backbone.parameters()} if isinstance(backbone, nn.Module) else set()
        )
        backbone_params = [p for p in trainable if id(p) in backbone_ids]
        head_params = [p for p in trainable if id(p) not in backbone_ids]
        groups = []
        if backbone_params:
            groups.append(
                {"params": backbone_params, "lr": opt.backbone_lr or opt.lr, "name": "backbone"}
            )
        if head_params:
            groups.append({"params": head_params, "lr": opt.head_lr or opt.lr, "name": "head"})
        return groups

    def build_optimizer(self) -> torch.optim.Optimizer:
        opt = self.config.optimizer
        return torch.optim.SGD(
            self.parameter_groups(),
            lr=opt.lr,
            momentum=opt.momentum,
            weight_decay=opt.weight_decay,
            nesterov=opt.nesterov,
        )

    def build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        task_idx: int,
    ) -> torch.optim.lr_scheduler.MultiStepLR | None:
        """Step decay for this task, or None for a constant learning rate."""

        milestones = self.config.optimizer.milestones_for_task(task_idx)
        if not milestones:
            return None
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=self.config.optimizer.lr_decay,
        )

    def _clip_gradients(self) -> None:
        clip = self.config.optimizer.grad_clip_value
        if clip is None:
            return
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        if parameters:
            torch.nn.utils.clip_grad_value_(parameters, clip)

    @staticmethod
    def _target_at(dataset: Dataset, idx: int) -> int:
        if hasattr(dataset, "targets"):
            target = dataset.targets[idx]
        else:
            target = dataset[idx][1]
        return int(torch.as_tensor(target).reshape(-1)[0].item())

    def _count_classes(self, dataset: Dataset) -> dict[int, int]:
        counts: dict[int, int] = {}
        for index in range(len(dataset)):
            label = self._target_at(dataset, index)
            counts[label] = counts.get(label, 0) + 1
        return counts

    @staticmethod
    def _unpack_batch(batch):
        if len(batch) == 3:
            images, labels, memory_flags = batch
        else:
            images, labels = batch
            memory_flags = torch.zeros(len(labels), dtype=torch.bool)
        return images, labels, memory_flags

    def _mask_logits(
        self,
        logits: torch.Tensor,
        seen_classes: list[int] | None = None,
        *,
        force: bool = False,
    ) -> torch.Tensor:
        if not force and not self.config.mask_unseen_classes:
            return logits
        seen = self.current_seen_classes if seen_classes is None else seen_classes
        if not seen or len(seen) >= logits.shape[1]:
            return logits
        masked = logits.clone()
        allowed = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
        allowed[torch.as_tensor(seen, dtype=torch.long, device=logits.device)] = True
        masked[:, ~allowed] = torch.finfo(logits.dtype).min / 2
        return masked

    def _memory_capacity(self, num_seen_classes: int) -> int | None:
        """Exemplars to keep after a task; None means the whole memory_size."""

        if self.config.memory_budget == "global":
            return None
        per_class = self.config.memory_size // max(1, self.config.num_classes)
        return per_class * num_seen_classes

    def _step_with_frozen_rows(self, optimizer: torch.optim.Optimizer, rows: list[int]) -> None:
        """Run ``optimizer.step()`` leaving the given classifier rows untouched.

        Zeroing their gradient is not enough: SGD momentum and weight decay
        would still move them. Their values and momentum are restored instead,
        matching a parameter that sits out the step.
        """

        classifier = self.model.classifier
        params = [
            param
            for param in (getattr(classifier, "weight", None), getattr(classifier, "bias", None))
            if isinstance(param, torch.Tensor) and param.requires_grad
        ]
        if not rows or not params:
            optimizer.step()
            return
        index = torch.as_tensor(rows, dtype=torch.long, device=params[0].device)
        saved = []
        for param in params:
            buffer = optimizer.state.get(param, {}).get("momentum_buffer")
            saved.append(
                (
                    param,
                    param.detach()[index].clone(),
                    None if buffer is None else buffer[index].clone(),
                )
            )
        optimizer.step()
        with torch.no_grad():
            for param, values, buffer in saved:
                param[index] = values
                state_buffer = optimizer.state.get(param, {}).get("momentum_buffer")
                if state_buffer is not None:
                    state_buffer[index] = 0 if buffer is None else buffer

    def _concat_frozen_mask(self, phase: str, old_classes: list[int]) -> torch.Tensor | None:
        """Classifier entries that sit out this step in concat mode (LO2LN).

        Old-class rows on the frozen coordinates never move. In the stability
        phase every column of the new branch is frozen as well, leaving only
        new-class weights on the frozen coordinates (and the logit scale).
        """

        if not (
            self.config.freeze_old_classifier_weights
            and getattr(self.model, "is_concat", False)
            and old_classes
            and self.frozen_feature_dim is not None
        ):
            return None
        weight = getattr(self.model.classifier, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return None
        old_dim = int(self.frozen_feature_dim)
        mask = torch.zeros(weight.shape, dtype=torch.bool, device=weight.device)
        rows = torch.as_tensor(sorted(int(c) for c in old_classes), dtype=torch.long, device=weight.device)
        mask[rows, :old_dim] = True
        if phase == "old":
            mask[:, old_dim:] = True
        return mask

    def _step_with_frozen_mask(
        self,
        optimizer: torch.optim.Optimizer,
        weight_mask: torch.Tensor,
        old_classes: list[int],
    ) -> None:
        """``optimizer.step()`` that leaves the masked classifier entries untouched.

        Like ``_step_with_frozen_rows``: values and momentum are restored, so
        weight decay and momentum do not move frozen entries either. A linear
        classifier's bias is frozen for the old rows.
        """

        classifier = self.model.classifier
        targets: list[tuple[torch.Tensor, torch.Tensor]] = []
        weight = getattr(classifier, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.requires_grad:
            targets.append((weight, weight_mask))
        bias = getattr(classifier, "bias", None)
        if isinstance(bias, torch.Tensor) and bias.requires_grad and old_classes:
            bias_mask = torch.zeros(bias.shape, dtype=torch.bool, device=bias.device)
            bias_mask[torch.as_tensor(sorted(old_classes), dtype=torch.long, device=bias.device)] = True
            targets.append((bias, bias_mask))
        saved = []
        for param, mask in targets:
            buffer = optimizer.state.get(param, {}).get("momentum_buffer")
            saved.append(
                (param, mask, param.detach().clone(), None if buffer is None else buffer.clone())
            )
        optimizer.step()
        with torch.no_grad():
            for param, mask, values, buffer in saved:
                param.copy_(torch.where(mask, values, param))
                state_buffer = optimizer.state.get(param, {}).get("momentum_buffer")
                if state_buffer is not None:
                    kept = torch.zeros_like(state_buffer) if buffer is None else buffer
                    state_buffer.copy_(torch.where(mask, kept, state_buffer))

    def _replay_memory_fraction(self, replay_dataset: ReplayDataset) -> float:
        """Share of each balanced batch reserved for exemplars."""

        if self.config.replay_fraction_mode == "fixed":
            return self.config.replay_memory_fraction
        # Proportional: n_old / n_seen, so every seen class gets about the same
        # number of slots per batch.
        new_classes = set(replay_dataset.current_targets)
        old_classes = set(replay_dataset.memory_targets) - new_classes
        if not old_classes:
            return 0.0
        return len(old_classes) / (len(old_classes) + len(new_classes))

    def _build_train_loader(
        self,
        current_dataset: Dataset,
        batch_size: int,
        num_workers: int,
    ) -> tuple[DataLoader, ReplayDataset]:
        memory_dataset = self.memory.as_dataset() if len(self.memory) else None
        replay_dataset = ReplayDataset(current_dataset, memory_dataset)
        use_balanced = (
            self.config.balanced_replay and replay_dataset.memory_size > 0
        ) or (
            self.config.balanced_base_sampling
            and replay_dataset.memory_size == 0
            and len(set(replay_dataset.current_targets)) > 1
        )
        if use_balanced:
            sampler = BalancedReplayBatchSampler(
                replay_dataset.current_targets,
                replay_dataset.memory_targets,
                batch_size=batch_size,
                memory_fraction=(
                    self._replay_memory_fraction(replay_dataset)
                    if replay_dataset.memory_size > 0
                    else 0.0
                ),
                seed=self.config.sampler_seed,
                epoch_length=self.config.replay_epoch_length,
            )
            loader = DataLoader(
                replay_dataset,
                batch_sampler=sampler,
                num_workers=num_workers,
            )
        else:
            loader = DataLoader(
                replay_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
            )
        return loader, replay_dataset

    def _effective_train_counts(
        self,
        loader: DataLoader,
        replay_dataset: ReplayDataset,
    ) -> dict[int, int]:
        """Expected per-class sample exposure per epoch under the active loader."""

        sampler = getattr(loader, "batch_sampler", None)
        if not isinstance(sampler, BalancedReplayBatchSampler):
            return self._count_classes(replay_dataset)

        num_batches = max(1, len(sampler))
        counts: dict[int, float] = {}
        if sampler._current_pools and sampler.current_per_batch > 0:
            per_cur = (num_batches * sampler.current_per_batch) / len(sampler._current_pools)
            for cls in sampler._current_pools:
                counts[int(cls)] = counts.get(int(cls), 0.0) + per_cur
        if sampler._memory_pools and sampler.memory_per_batch > 0:
            per_mem = (num_batches * sampler.memory_per_batch) / len(sampler._memory_pools)
            for cls in sampler._memory_pools:
                counts[int(cls)] = counts.get(int(cls), 0.0) + per_mem
        return {cls: max(1, int(round(val))) for cls, val in counts.items()}

    def _build_log_prior(
        self,
        class_counts: dict[int, int],
        active_classes: list[int],
        num_classes: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        prior = torch.zeros(num_classes, device=self.device, dtype=dtype)
        active = [int(c) for c in active_classes if 0 <= int(c) < num_classes and class_counts.get(int(c), 0) > 0]
        if not active:
            return prior
        counts = torch.tensor(
            [float(class_counts[c]) for c in active], device=self.device, dtype=dtype
        )
        probs = counts / counts.sum().clamp_min(1e-12)
        prior[torch.as_tensor(active, device=self.device, dtype=torch.long)] = torch.log(
            probs.clamp_min(1e-12)
        )
        return prior

    @torch.no_grad()
    def imprint_new_classes(
        self,
        dataset: Dataset,
        class_ids: list[int],
        batch_size: int,
        num_workers: int,
    ) -> None:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        features_all: list[torch.Tensor] = []
        latest_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        self.model.eval()
        for batch in loader:
            images, labels, _ = self._unpack_batch(batch)
            outputs = self.model.forward_details(images.to(self.device))
            features_all.append(outputs["features"].detach())
            latest_all.append(outputs["latest_features"].detach())
            labels_all.append(labels.to(self.device, dtype=torch.long))
        if features_all:
            self.model.imprint_classes(
                class_ids,
                torch.cat(features_all),
                torch.cat(labels_all),
                aux_features=torch.cat(latest_all),
            )

    def fit_scenario(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        scenario: ClassIncrementalScenario,
        epochs_per_task: int = 1,
        batch_size: int = 32,
        num_workers: int = 0,
        train_eval_dataset: Dataset | None = None,
        val_dataset: Dataset | None = None,
    ) -> dict[str, Any]:
        """Train through every task and return serializable continual metrics.

        ``train_eval_dataset`` holds the same samples as ``train_dataset``, in the
        same order, but with the deterministic evaluation transform. When given,
        weight imprinting, the prototype refresh and exemplar scoring see clean
        images instead of randomly augmented ones (LO2LN also extracts herding
        features with its test transform).
        """

        if train_eval_dataset is not None and len(train_eval_dataset) != len(train_dataset):
            raise ValueError("train_eval_dataset must hold the same samples as train_dataset")
        task_accuracy_matrix: list[list[float]] = []
        task_results: list[TaskResult] = []
        if self.config.replay_reaugment:
            # Exemplars are kept as indices into train_dataset and reloaded
            # through its training transform each time they are replayed.
            self.memory.source_dataset = train_dataset
        # Index-based exemplars are scored through the clean view when available.
        scoring_source = train_eval_dataset

        for task_idx, task_classes in enumerate(scenario.tasks):
            seen_classes = scenario.seen_classes_until(task_idx)
            old_classes = scenario.seen_classes_until(task_idx - 1) if task_idx > 0 else []
            self.current_seen_classes = seen_classes
            current_task_dataset = DatasetSubsetByClass(train_dataset, task_classes)
            current_scoring_dataset: Dataset = current_task_dataset
            if train_eval_dataset is not None:
                current_scoring_dataset = DatasetSubsetByClass(train_eval_dataset, task_classes)
                if current_scoring_dataset.indices != current_task_dataset.indices:
                    raise ValueError(
                        "train_eval_dataset must list the same samples as train_dataset"
                    )
            for class_id, count in self._count_classes(current_task_dataset).items():
                self.observed_class_counts[class_id] = (
                    self.observed_class_counts.get(class_id, 0) + count
                )

            # Snapshot before expansion so the teacher exactly represents t-1.
            if task_idx > 0:
                self.model.freeze_old_model()
                if self.config.dynamic_expansion:
                    dim_before = int(self.model.feature_dim)
                    self.model.expand_representation(
                        classifier_init=self.config.concat_classifier_init
                    )
                    self.model.reset_aux_classifier()
                    dim_after = int(self.model.feature_dim)
                    if dim_after != dim_before:
                        # concat: the old coordinates are frozen from here on.
                        self.frozen_feature_dim = dim_before
                        if self.gaussian_bank is not None:
                            self.gaussian_bank.lift(
                                lift_index(dim_before, dim_after, self.model.branch_dim)
                            )

            if self.config.imprint_new_classes:
                self.imprint_new_classes(
                    current_scoring_dataset,
                    list(task_classes),
                    batch_size,
                    num_workers,
                )

            self.model.configure_phase("new")
            optimizer = self.build_optimizer()
            scheduler = self.build_scheduler(optimizer, task_idx)
            train_loader, replay_dataset = self._build_train_loader(
                current_task_dataset,
                batch_size,
                num_workers,
            )
            available_counts = self._count_classes(replay_dataset)
            effective_counts = self._effective_train_counts(train_loader, replay_dataset)
            self.current_train_counts = {int(k): int(v) for k, v in available_counts.items()}
            self.current_effective_train_counts = {
                int(k): int(v) for k, v in effective_counts.items()
            }
            epoch_logs: list[dict[str, Any]] = []

            for epoch in range(epochs_per_task):
                use_old_phase = (
                    self.config.alternating_objectives
                    and task_idx > 0
                    and (epoch + 1) % self.config.old_phase_frequency == 0
                )
                phase = "old" if use_old_phase else "new"
                print(
                    f"Task {task_idx + 1}/{len(scenario.tasks)} - "
                    f"Epoch {epoch + 1}/{epochs_per_task} - phase={phase}"
                )
                logs = self.train_epoch(
                    train_loader,
                    optimizer,
                    seen_classes=seen_classes,
                    old_classes=old_classes,
                    new_classes=list(task_classes),
                    class_counts=effective_counts,
                    imbalance_counts=dict(self.observed_class_counts),
                    phase=phase,
                )
                logs["epoch"] = epoch + 1
                logs["phase"] = phase
                logs["lr"] = {
                    str(group.get("name", index)): float(group["lr"])
                    for index, group in enumerate(optimizer.param_groups)
                }
                epoch_logs.append(logs)
                if scheduler is not None:
                    scheduler.step()

            self.model.configure_phase("new")
            refresh_dataset: Dataset = replay_dataset
            if train_eval_dataset is not None:
                refresh_dataset = ReplayDataset(
                    current_scoring_dataset,
                    self.memory.as_dataset(source=scoring_source) if len(self.memory) else None,
                )
            refresh_loader = DataLoader(
                refresh_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            self.refresh_prototypes(refresh_loader)

            dcgr_logs = self._dcgr_after_task(
                task_idx=task_idx,
                task_classes=list(task_classes),
                old_classes=old_classes,
                seen_classes=seen_classes,
                current_dataset=current_scoring_dataset,
                memory_source=scoring_source,
                batch_size=batch_size,
                num_workers=num_workers,
            )

            row: list[float] = []
            metrics_by_task: dict[str, float] = {}
            for eval_task_idx in range(task_idx + 1):
                eval_classes = scenario.tasks[eval_task_idx]
                eval_loader = DataLoader(
                    DatasetSubsetByClass(test_dataset, eval_classes),
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                )
                eval_metrics = self.evaluate(eval_loader, seen_classes=seen_classes)
                row.append(float(eval_metrics["accuracy"]))
                for metric_name, metric_value in eval_metrics.items():
                    if isinstance(metric_value, float):
                        metrics_by_task[f"task_{eval_task_idx}_{metric_name}"] = metric_value
            task_accuracy_matrix.append(row)

            seen_eval_loader = DataLoader(
                DatasetSubsetByClass(test_dataset, seen_classes),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            seen_metrics = self.evaluate(
                seen_eval_loader,
                seen_classes=seen_classes,
                return_logits=self.config.save_logits,
            )
            if self.config.save_logits:
                self.record_logits(
                    task_idx,
                    "test",
                    seen_metrics,
                    seen_classes=seen_classes,
                    new_classes=list(task_classes),
                )
            class_scores = seen_metrics.get("per_class_accuracy", {})
            if self.config.report_all_heads:
                metrics_by_task.update(
                    self.evaluate_heads(
                        seen_eval_loader,
                        seen_classes=seen_classes,
                        old_classes=old_classes,
                        new_classes=list(task_classes),
                    )
                )
            metrics_by_task.update(dcgr_logs)
            forgetting_scores = class_scores
            if val_dataset is not None and self.config.forgetting_source in {"auto", "val"}:
                val_seen_loader = DataLoader(
                    DatasetSubsetByClass(val_dataset, seen_classes),
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                )
                val_metrics = self.evaluate(
                    val_seen_loader,
                    seen_classes=seen_classes,
                    return_logits=self.config.save_logits,
                )
                if self.config.save_logits:
                    self.record_logits(
                        task_idx,
                        "val",
                        val_metrics,
                        seen_classes=seen_classes,
                        new_classes=list(task_classes),
                    )
                forgetting_scores = val_metrics.get("per_class_accuracy", {})
            elif self.config.forgetting_source != "test":
                train_seen_metrics = self.evaluate(refresh_loader, seen_classes=seen_classes)
                forgetting_scores = train_seen_metrics.get("per_class_accuracy", {})
            self._update_forgetting_estimates(forgetting_scores)

            # Rebuild after evaluation so adaptive quotas use fresh forgetting.
            memory_before_update = (
                self.memory.as_dataset(source=scoring_source) if len(self.memory) else None
            )
            memory_candidates: Dataset = current_scoring_dataset
            if memory_before_update is not None:
                memory_candidates = ReplayDataset(current_scoring_dataset, memory_before_update)
            # Candidates are referenced by dataset index whenever that is enough
            # to recover them: with re-augmentation, or when the clean view can
            # reload the selected exemplars as fixed tensors. Only the selected
            # exemplars are then held in RAM, not every candidate image.
            # Same order as the unshuffled candidate loader: current task first,
            # then the previous exemplars.
            candidate_sources: list[int | None] | None = None
            if self.config.replay_reaugment or train_eval_dataset is not None:
                candidate_sources = list(current_task_dataset.indices)
                if memory_before_update is not None:
                    candidate_sources.extend(memory_before_update.source_indices)
            candidate_loader = DataLoader(
                memory_candidates,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            )
            self.update_memory(
                candidate_loader,
                replace=True,
                source_indices=candidate_sources,
                capacity=self._memory_capacity(len(seen_classes)),
                materialize_from=None if self.config.replay_reaugment else train_eval_dataset,
            )

            metrics_by_task.update(
                {
                    "seen_accuracy": float(seen_metrics["accuracy"]),
                    "seen_mae": float(seen_metrics["mae"]),
                    "seen_qwk": float(seen_metrics["qwk"]),
                    "seen_precision": float(seen_metrics.get("precision", 0.0)),
                    "seen_recall": float(seen_metrics.get("recall", 0.0)),
                    # Macro recall over the seen classes.
                    "seen_balanced_accuracy": float(seen_metrics.get("recall", 0.0)),
                    "seen_f1": float(seen_metrics.get("f1", 0.0)),
                    "old_to_new_confusion": old_to_new_confusion(
                        seen_metrics.get("confusion_matrix", []), old_classes, list(task_classes)
                    ),
                    "confusion_matrix": seen_metrics.get("confusion_matrix", []),
                    "last_loss": float(epoch_logs[-1]["loss"]) if epoch_logs else 0.0,
                }
            )
            task_results.append(
                TaskResult(
                    task_index=task_idx,
                    new_classes=list(task_classes),
                    seen_classes=seen_classes,
                    metrics=metrics_by_task,
                    per_class_accuracy={
                        int(key): float(value) for key, value in class_scores.items()
                    },
                    memory_quotas=dict(self.memory.quotas),
                    epoch_logs=epoch_logs,
                )
            )

        return {
            "task_results": [
                {
                    "task_index": result.task_index,
                    "new_classes": result.new_classes,
                    "seen_classes": result.seen_classes,
                    "metrics": result.metrics,
                    "per_class_accuracy": result.per_class_accuracy,
                    "memory_quotas": result.memory_quotas,
                    "epoch_logs": result.epoch_logs,
                }
                for result in task_results
            ],
            "accuracy_matrix": task_accuracy_matrix,
            # Task-weighted; kept for compatibility with 0.4.0 histories.
            "average_accuracy": average_accuracy(task_accuracy_matrix),
            # Sample-weighted, as reported by iCaRL/LO2LN.
            "average_incremental_accuracy": average_incremental_accuracy(
                [result.metrics["seen_accuracy"] for result in task_results]
            ),
            "average_old_to_new_confusion": (
                sum(result.metrics["old_to_new_confusion"] for result in task_results[1:])
                / max(1, len(task_results) - 1)
            ),
            "average_forgetting": average_forgetting(task_accuracy_matrix),
            "class_forgetting": dict(self.class_forgetting),
            "observed_class_counts": dict(self.observed_class_counts),
            "num_representation_branches": self.model.num_branches,
        }

    def _update_forgetting_estimates(self, class_scores: dict[int, float]) -> None:
        self.current_class_scores = {int(key): float(value) for key, value in class_scores.items()}
        for class_id, score in self.current_class_scores.items():
            best = self.best_class_scores.get(class_id, score)
            self.class_forgetting[class_id] = max(0.0, best - score)
            self.best_class_scores[class_id] = max(best, score)

    def train_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        seen_classes: list[int],
        old_classes: list[int],
        new_classes: list[int],
        class_counts: dict[int, int],
        phase: str = "new",
        imbalance_counts: dict[int, int] | None = None,
    ) -> dict[str, float]:
        self.model.train()
        self.model.configure_phase(phase)
        if self.model.old_model is not None:
            self.model.old_model.eval()

        metric_names = [
            "loss",
            "classification",
            "auxiliary",
            "distillation",
            "ranking",
            "prototype",
            "separation",
            "ordinal",
            "accuracy",
        ]
        running = {name: 0.0 for name in metric_names}
        batches = 0

        if self.config.class_weight_counts == "effective":
            # The sampler already decides how often each class is seen; weight
            # by that exposure so a balanced sampler is not corrected twice.
            weight_counts = class_counts
        else:
            weight_counts = imbalance_counts if imbalance_counts else class_counts
        beta = self.config.old_focal_beta if phase == "old" else self.config.focal_beta
        gamma = self.config.old_focal_gamma if phase == "old" else self.config.focal_gamma
        resolved_beta = resolve_focal_beta(
            weight_counts, beta, adaptive=self.config.adaptive_focal_beta
        )
        use_la = self.config.logit_adjust_tau > 0.0
        log_prior = (
            self._build_log_prior(
                weight_counts, seen_classes, self.model.num_classes, torch.float32
            )
            if use_la
            else None
        )
        distill_multiplier = self.config.old_phase_distill_multiplier if phase == "old" else 1.0
        ranking_multiplier = self.config.old_phase_ranking_multiplier if phase == "old" else 1.0

        epoch_feature_sums: dict[int, torch.Tensor] = {}
        epoch_feature_counts: dict[int, int] = {}
        frozen_mask = self._concat_frozen_mask(phase, old_classes)

        for batch in tqdm(loader, desc=f"train-{phase}", leave=False):
            images, labels, memory_flags = self._unpack_batch(batch)
            images = images.to(self.device)
            labels = labels.to(self.device, dtype=torch.long)
            memory_flags = memory_flags.to(self.device, dtype=torch.bool)
            optimizer.zero_grad(set_to_none=True)

            outputs = self.model.forward_details(images)
            logits_raw = outputs["logits"]
            logits = self._mask_logits(logits_raw, seen_classes)
            features = outputs["features"]

            if self.config.use_class_balanced_focal:
                loss_classification = class_balanced_focal_loss(
                    logits,
                    labels,
                    weight_counts,
                    beta=resolved_beta,
                    gamma=gamma,
                    logit_adjust_prior=log_prior,
                    logit_adjust_tau=self.config.logit_adjust_tau,
                )
            elif use_la and log_prior is not None:
                adjusted = logits + float(self.config.logit_adjust_tau) * log_prior.to(
                    dtype=logits.dtype
                )[None, :]
                loss_classification = nn.functional.cross_entropy(adjusted, labels)
            else:
                loss_classification = nn.functional.cross_entropy(logits, labels)

            zero = features.new_zeros(())
            loss_auxiliary = zero
            if (
                phase == "new"
                and old_classes
                and self.model.has_auxiliary_branch
                and self.config.lambda_aux > 0
            ):
                old_bucket = self.model.num_classes
                active_aux = sorted({int(c) for c in new_classes} | {old_bucket})
                aux_logits = self._mask_logits(
                    outputs["aux_logits"], active_aux, force=True
                )
                new_index = torch.as_tensor(new_classes, dtype=torch.long, device=labels.device)
                is_new = (labels[:, None] == new_index[None, :]).any(dim=1)
                aux_targets = torch.where(
                    is_new, labels, labels.new_full(labels.shape, old_bucket)
                )
                aux_counts = {int(c): int(weight_counts.get(int(c), 0)) for c in new_classes}
                aux_counts[old_bucket] = sum(
                    int(weight_counts.get(int(c), 0)) for c in old_classes
                )
                aux_beta = resolve_focal_beta(
                    aux_counts,
                    self.config.focal_beta,
                    adaptive=self.config.adaptive_focal_beta,
                )
                aux_prior = (
                    self._build_log_prior(
                        aux_counts, active_aux, aux_logits.shape[1], aux_logits.dtype
                    )
                    if use_la
                    else None
                )
                loss_auxiliary = class_balanced_focal_loss(
                    aux_logits,
                    aux_targets,
                    aux_counts,
                    beta=aux_beta,
                    gamma=self.config.focal_gamma,
                    logit_adjust_prior=aux_prior,
                    logit_adjust_tau=self.config.logit_adjust_tau,
                )

            loss_distillation = zero
            if self.model.old_model is not None:
                with torch.no_grad():
                    teacher_outputs = self.model.old_model.forward_details(images)
                distill_mask = memory_flags if self.config.distill_memory_only else None
                loss_distillation = logit_distillation_loss(
                    logits_raw,
                    teacher_outputs["logits"],
                    old_classes,
                    temperature=self.config.distill_temperature,
                    sample_mask=distill_mask,
                    confidence_threshold=self.config.distill_confidence_threshold,
                )

            ranking_scores = (
                outputs["cosine_logits"] if self.config.ranking_space == "cosine" else logits_raw
            )
            loss_ranking = old_new_margin_ranking_loss(
                ranking_scores,
                labels,
                old_classes,
                new_classes,
                margin=self.config.ranking_margin,
                topk=self.config.ranking_topk,
                ordinal_aware=self.config.ordinal_aware_margin and self.config.use_ordinal,
            )
            loss_prototype = self.model.prototypes.compactness_loss(features, labels)
            loss_separation = self.model.prototypes.differentiable_separation_loss(
                features,
                labels,
                seen_classes,
                ordinal_aware=self.config.ordinal_aware_margin and self.config.use_ordinal,
            )
            if self.config.use_ordinal:
                ordinal_weights = effective_number_weights(
                    weight_counts,
                    logits.shape[1],
                    resolved_beta,
                    device=logits.device,
                    dtype=logits.dtype,
                )
                loss_ordinal = ordinal_constraint_loss(
                    logits, labels, class_weights=ordinal_weights
                )
            else:
                loss_ordinal = zero

            total = (
                loss_classification
                + self.config.lambda_aux * loss_auxiliary
                + self.config.lambda_distill * distill_multiplier * loss_distillation
                + self.config.lambda_ranking * ranking_multiplier * loss_ranking
                + self.config.lambda_proto * loss_prototype
                + self.config.lambda_sep * loss_separation
                + self.config.lambda_ordinal * loss_ordinal
            )
            total.backward()
            self._clip_gradients()
            if frozen_mask is not None:
                # concat (LO2LN): old-class weights on frozen coordinates never
                # move; the stability phase trains new-class weights on them only.
                self._step_with_frozen_mask(optimizer, frozen_mask, old_classes)
            elif phase == "old":
                # New-class classifier rows sit out the stability phase entirely.
                self._step_with_frozen_rows(optimizer, new_classes)
            else:
                optimizer.step()

            with torch.no_grad():
                detached_features = features.detach()
                for cls_tensor in labels.unique():
                    cid = int(cls_tensor.item())
                    if 0 <= cid < self.model.prototypes.vectors.shape[0]:
                        cls_mask = labels == cid
                        cls_sum = detached_features[cls_mask].sum(dim=0)
                        cls_n = int(cls_mask.sum().item())
                        if cid not in epoch_feature_sums:
                            epoch_feature_sums[cid] = cls_sum
                            epoch_feature_counts[cid] = cls_n
                        else:
                            epoch_feature_sums[cid] = epoch_feature_sums[cid] + cls_sum
                            epoch_feature_counts[cid] += cls_n
                        if not bool(self.model.prototypes.initialized[cid]):
                            self.model.prototypes.update(
                                detached_features[cls_mask], labels[cls_mask]
                            )
                batch_accuracy = (logits.argmax(dim=1) == labels).float().mean()

            values = {
                "loss": total,
                "classification": loss_classification,
                "auxiliary": loss_auxiliary,
                "distillation": loss_distillation,
                "ranking": loss_ranking,
                "prototype": loss_prototype,
                "separation": loss_separation,
                "ordinal": loss_ordinal,
                "accuracy": batch_accuracy,
            }
            for name, value in values.items():
                running[name] += float(value.detach().cpu())
            batches += 1

        with torch.no_grad():
            if epoch_feature_sums:
                cls_ids = sorted(epoch_feature_sums)
                mean_feats = torch.stack(
                    [epoch_feature_sums[c] / float(epoch_feature_counts[c]) for c in cls_ids]
                )
                cls_tensor = torch.as_tensor(cls_ids, device=mean_feats.device, dtype=torch.long)
                self.model.prototypes.update(mean_feats, cls_tensor)

        return {name: value / max(batches, 1) for name, value in running.items()}

    @torch.no_grad()
    def refresh_prototypes(self, loader: DataLoader) -> None:
        self.model.eval()
        feature_sums: dict[int, torch.Tensor] = {}
        feature_counts: dict[int, int] = {}
        for batch in tqdm(loader, desc="refresh-prototypes", leave=False):
            images, labels, _ = self._unpack_batch(batch)
            outputs = self.model.forward_details(images.to(self.device))
            feats = outputs["features"]
            labs = labels.to(self.device, dtype=torch.long)
            for cls_tensor in labs.unique():
                cid = int(cls_tensor.item())
                if 0 <= cid < self.model.prototypes.vectors.shape[0]:
                    mask = labs == cid
                    cls_sum = feats[mask].sum(dim=0)
                    cls_n = int(mask.sum().item())
                    if cid not in feature_sums:
                        feature_sums[cid] = cls_sum
                        feature_counts[cid] = cls_n
                    else:
                        feature_sums[cid] = feature_sums[cid] + cls_sum
                        feature_counts[cid] += cls_n
        if feature_sums:
            cls_ids = sorted(feature_sums)
            means = torch.stack([feature_sums[c] / float(feature_counts[c]) for c in cls_ids])
            cls_tensor = torch.as_tensor(cls_ids, device=means.device, dtype=torch.long)
            self.model.prototypes.update(means, cls_tensor, reset=True)

    @torch.no_grad()
    def update_memory(
        self,
        loader: DataLoader,
        *,
        replace: bool = True,
        source_indices: list[int | None] | None = None,
        capacity: int | None = None,
        materialize_from: Dataset | None = None,
    ) -> None:
        self.model.eval()
        # With a source index for every candidate, the candidate images need not
        # be kept in RAM: exemplars are stored as indices, or reloaded from
        # `materialize_from` once selected.
        keep_images = source_indices is None or any(index is None for index in source_indices)
        images_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        logits_all: list[torch.Tensor] = []
        features_all: list[torch.Tensor] = []
        for batch in tqdm(loader, desc="update-memory", leave=False):
            images, labels, _ = self._unpack_batch(batch)
            images_device = images.to(self.device)
            labels_device = labels.to(self.device, dtype=torch.long)
            outputs = self.model.forward_details(images_device)
            logits = self._mask_logits(outputs["logits"], self.current_seen_classes)
            if keep_images:
                images_all.append(images.cpu())
            labels_all.append(labels_device.cpu())
            logits_all.append(logits.cpu())
            features_all.append(outputs["features"].cpu())

        if labels_all:
            self.memory.update_from_tensors(
                images=torch.cat(images_all) if keep_images else None,
                labels=torch.cat(labels_all),
                logits=torch.cat(logits_all),
                features=torch.cat(features_all),
                class_counts=self.observed_class_counts,
                forgetting=self.class_forgetting,
                replace=replace,
                selection=self.config.memory_selection,
                representative_fraction=self.config.memory_representative_fraction,
                uncertainty_fraction=self.config.memory_uncertainty_fraction,
                source_indices=source_indices,
                capacity=capacity,
                materialize_from=materialize_from,
            )

    def record_logits(
        self,
        task_idx: int,
        split: str,
        eval_output: dict[str, Any],
        *,
        seen_classes: list[int],
        new_classes: list[int],
    ) -> None:
        """Keep the masked logits of one evaluation for post-hoc calibration.

        ``eval_output`` must come from ``evaluate(..., return_logits=True)``.
        ``train_counts`` is the number of training samples per seen class in
        this task (current data plus exemplars), i.e. the prior that logit
        adjustment divides out.
        """

        if "logits" not in eval_output:
            raise ValueError("evaluate(..., return_logits=True) output is required")
        self.logit_records.append(
            {
                "task_index": int(task_idx),
                "split": str(split),
                "logits": eval_output["logits"],
                "labels": eval_output["labels"],
                "seen_classes": [int(c) for c in seen_classes],
                "new_classes": [int(c) for c in new_classes],
                "train_counts": dict(self.current_train_counts),
                "effective_train_counts": dict(self.current_effective_train_counts),
            }
        )

    def save_logit_records(self, directory: str | Path) -> list[Path]:
        """Write one ``task_<t>_<split>.npz`` per record and return the paths.

        Each file holds ``logits`` (float32, unseen classes masked to a very
        negative value), ``labels`` (int64), ``seen_classes``, ``new_classes``,
        ``train_counts``, and ``effective_train_counts`` as ``[num_classes]``
        arrays (0 for unseen).
        """

        import numpy as np

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for record in self.logit_records:
            counts = np.zeros(self.model.num_classes, dtype=np.int64)
            for class_id, count in record["train_counts"].items():
                counts[int(class_id)] = int(count)
            eff_counts = np.zeros(self.model.num_classes, dtype=np.int64)
            for class_id, count in record.get("effective_train_counts", {}).items():
                eff_counts[int(class_id)] = int(count)
            if not eff_counts.any():
                eff_counts = counts.copy()
            path = directory / f"task_{record['task_index']}_{record['split']}.npz"
            np.savez_compressed(
                path,
                logits=np.asarray(record["logits"], dtype=np.float32),
                labels=np.asarray(record["labels"], dtype=np.int64),
                seen_classes=np.asarray(record["seen_classes"], dtype=np.int64),
                new_classes=np.asarray(record["new_classes"], dtype=np.int64),
                train_counts=counts,
                effective_train_counts=eff_counts,
            )
            paths.append(path)
        return paths

    # ------------------------------------------------------------------
    # DCGR (0.7)
    # ------------------------------------------------------------------
    def _dcgr_after_task(
        self,
        *,
        task_idx: int,
        task_classes: list[int],
        old_classes: list[int],
        seen_classes: list[int],
        current_dataset: Dataset,
        memory_source: Dataset | None,
        batch_size: int,
        num_workers: int,
    ) -> dict[str, float]:
        """Fit new-class Gaussians, compensate old ones, rebalance the classifier.

        Runs after the task's training epochs and before evaluation and the
        memory update, so the exemplars of the old classes are still those the
        task trained with.
        """

        bank = self.gaussian_bank
        if bank is None:
            return {}
        logs: dict[str, float] = {}
        cur_feats, cur_labels = extract_features(
            self.model, current_dataset, self.device, batch_size, num_workers
        )
        bank.fit(cur_feats, cur_labels, task_classes)
        real: dict[int, torch.Tensor] = {
            int(c): cur_feats[cur_labels == int(c)] for c in task_classes
        }

        memory_dataset = self.memory.as_dataset(source=memory_source) if len(self.memory) else None
        if memory_dataset is not None and old_classes:
            mem_feats, mem_labels = extract_features(
                self.model, memory_dataset, self.device, batch_size, num_workers
            )
            if self.config.drift_compensation == "exemplar" and self.model.old_model is not None:
                old_feats, _ = extract_features(
                    self.model.old_model, memory_dataset, self.device, batch_size, num_workers
                )
                if old_feats.shape[1] != mem_feats.shape[1]:
                    # concat: the teacher has one branch less. Its feature is
                    # lifted the same way as the bank, so the shift is zero on
                    # every frozen coordinate and measures only the new branch.
                    old_feats = old_feats[
                        :, lift_index(old_feats.shape[1], mem_feats.shape[1], self.model.branch_dim)
                    ]
                norms = compensate_drift(
                    bank,
                    old_feats,
                    mem_feats,
                    mem_labels,
                    old_classes,
                    include_covariance=self.config.drift_compensate_covariance,
                )
                if norms:
                    logs["drift_shift_norm_mean"] = float(sum(norms.values()) / len(norms))
                    logs["drift_shift_norm_max"] = float(max(norms.values()))
            for class_id in old_classes:
                class_feats = mem_feats[mem_labels == int(class_id)]
                if class_feats.shape[0]:
                    real[int(class_id)] = class_feats

        if self.config.recalibrate_classifier and (
            task_idx > 0 or self.config.recalibrate_base_task
        ):
            logs.update(
                recalibrate_classifier(
                    self.model.classifier,
                    bank,
                    real,
                    seen_classes,
                    epochs=self.config.recalib_epochs,
                    samples_per_class=self.config.recalib_samples_per_class,
                    real_fraction=self.config.recalib_real_fraction,
                    lr=self.config.recalib_lr,
                    weight_decay=self.config.recalib_weight_decay,
                    batch_size=self.config.recalib_batch_size,
                    train_scale=self.config.recalib_train_scale,
                    seed=self.config.sampler_seed + task_idx,
                    device=self.device,
                )
            )
        return logs

    def _head_logits(
        self,
        features: torch.Tensor,
        classifier_logits: torch.Tensor,
        seen_classes: list[int] | None,
        head: str,
    ) -> torch.Tensor:
        """Scores of one prediction head, shaped like the classifier logits."""

        if head == "classifier" or self.gaussian_bank is None or not len(self.gaussian_bank):
            return classifier_logits
        seen = self.current_seen_classes if seen_classes is None else seen_classes
        classes = [int(c) for c in seen if int(c) in self.gaussian_bank]
        if not classes:
            return classifier_logits
        if head == "ncm":
            scale = getattr(self.model.classifier, "logit_scale", None)
            scale_value = float(scale.detach().clamp(1e-3, 100.0)) if scale is not None else 10.0
            scores = self.gaussian_bank.ncm_scores(features, classes) * scale_value
        elif head == "mahalanobis":
            scores = self.gaussian_bank.mahalanobis_scores(features, classes)
        else:
            raise ValueError(f"unknown head {head!r}")
        out = classifier_logits.new_full(
            classifier_logits.shape, torch.finfo(classifier_logits.dtype).min / 2
        )
        out[:, torch.as_tensor(classes, device=out.device)] = scores.to(out.dtype)
        return out

    @torch.no_grad()
    def evaluate_heads(
        self,
        loader: DataLoader,
        seen_classes: list[int],
        old_classes: list[int],
        new_classes: list[int],
    ) -> dict[str, float]:
        """Accuracy, balanced accuracy, macro F1 and old->new of every head."""

        self.model.eval()
        feats_all: list[torch.Tensor] = []
        logits_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        for batch in loader:
            images, labels, _ = self._unpack_batch(batch)
            outputs = self.model.forward_details(images.to(self.device))
            feats_all.append(outputs["features"].detach())
            logits_all.append(outputs["logits"].detach())
            labels_all.append(labels.to(self.device, dtype=torch.long))
        if not labels_all:
            return {}
        features = torch.cat(feats_all)
        classifier_logits = torch.cat(logits_all)
        labels = torch.cat(labels_all).cpu()
        heads = ["classifier"]
        if self.gaussian_bank is not None and len(self.gaussian_bank):
            heads += ["ncm", "mahalanobis"]
        from sklearn.metrics import confusion_matrix

        results: dict[str, float] = {}
        for head in heads:
            logits = self._mask_logits(
                self._head_logits(features, classifier_logits, seen_classes, head),
                seen_classes,
                force=True,
            )
            predictions = logits.argmax(dim=1).cpu()
            cls_metrics = classification_metrics(predictions, labels, average="macro")
            cm = confusion_matrix(
                labels.numpy(), predictions.numpy(), labels=list(range(self.model.num_classes))
            )
            results[f"head_{head}_accuracy"] = float((predictions == labels).float().mean())
            results[f"head_{head}_balanced_accuracy"] = float(cls_metrics["recall"])
            results[f"head_{head}_f1"] = float(cls_metrics["f1"])
            results[f"head_{head}_old_to_new"] = float(
                old_to_new_confusion(cm, old_classes, new_classes)
            )
        return results

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        seen_classes: list[int] | None = None,
        return_logits: bool = False,
    ) -> dict[str, Any]:
        self.model.eval()
        logits_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []
        for batch in tqdm(loader, desc="eval", leave=False):
            images, labels, _ = self._unpack_batch(batch)
            labels = labels.to(self.device, dtype=torch.long)
            outputs = self.model.forward_details(images.to(self.device))
            logits = self._head_logits(
                outputs["features"], outputs["logits"], seen_classes, self.config.inference_head
            )
            logits = self._mask_logits(logits, seen_classes)
            logits_all.append(logits.cpu())
            labels_all.append(labels.cpu())
        if not logits_all:
            return {
                "accuracy": 0.0,
                "mae": 0.0,
                "qwk": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "confusion_matrix": [],
                "per_class_accuracy": {},
            }
        logits = torch.cat(logits_all)
        labels = torch.cat(labels_all)
        predictions = logits.argmax(dim=1)
        cls_metrics = classification_metrics(predictions, labels, average="macro")
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(
            labels.numpy(),
            predictions.numpy(),
            labels=list(range(self.model.num_classes)),
        )
        extra: dict[str, Any] = {}
        if return_logits:
            extra = {"logits": logits.float().numpy(), "labels": labels.numpy()}
        return {
            **extra,
            "accuracy": accuracy(logits, labels),
            "mae": mean_absolute_error(predictions, labels),
            "qwk": quadratic_weighted_kappa(
                predictions,
                labels,
                num_classes=self.model.num_classes,
            ),
            "precision": cls_metrics["precision"],
            "recall": cls_metrics["recall"],
            "f1": cls_metrics["f1"],
            "confusion_matrix": cm.tolist(),
            "per_class_accuracy": per_class_accuracy(
                predictions,
                labels,
                classes=seen_classes,
            ),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 2,
                "model": self.model.state_dict(),
                "num_branches": self.model.num_branches,
                "config": self.config.to_dict(),
                "memory": self.memory.state_dict(),
                "best_class_scores": self.best_class_scores,
                "class_forgetting": self.class_forgetting,
                "observed_class_counts": self.observed_class_counts,
                "current_seen_classes": self.current_seen_classes,
                "frozen_feature_dim": self.frozen_feature_dim,
                "gaussian_bank": (
                    self.gaussian_bank.state_dict() if self.gaussian_bank is not None else None
                ),
            },
            path,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        map_location: str | torch.device | None = None,
    ) -> None:
        load_kwargs = {"map_location": map_location or self.device}
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals([Exemplar]):
                state = torch.load(path, weights_only=True, **load_kwargs)
        else:
            state = torch.load(path, **load_kwargs)

        self.model.ensure_num_branches(int(state.get("num_branches", 1)))
        self.model.load_state_dict(state["model"])
        self.model.clear_old_model()
        self.memory.load_state_dict(state["memory"])
        self.best_class_scores = {
            int(key): float(value) for key, value in state.get("best_class_scores", {}).items()
        }
        self.class_forgetting = {
            int(key): float(value) for key, value in state.get("class_forgetting", {}).items()
        }
        self.observed_class_counts = {
            int(key): int(value) for key, value in state.get("observed_class_counts", {}).items()
        }
        self.current_seen_classes = [
            int(value) for value in state.get("current_seen_classes", range(self.model.num_classes))
        ]
        frozen_dim = state.get("frozen_feature_dim")
        self.frozen_feature_dim = None if frozen_dim is None else int(frozen_dim)
        bank_state = state.get("gaussian_bank")
        if bank_state is not None:
            if self.gaussian_bank is None:
                self.gaussian_bank = GaussianClassBank(int(bank_state["feature_dim"]))
            self.gaussian_bank.load_state_dict(bank_state)
