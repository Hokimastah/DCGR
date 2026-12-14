"""DCGR: Drift-Compensated Gaussian Rebalancing.

Three pieces that work in the frozen-feature view of a finished task:

* ``GaussianClassBank`` keeps a mean and covariance per class. A class is
  fitted once, when it is new and all of its training data is still available,
  so a large class keeps its full distribution even when memory holds only a
  handful of its exemplars.
* ``compensate_drift`` moves the stored Gaussians of old classes into the
  feature space of the current model. With ADAIL's selective expansion the
  shared trunk and every previous branch are frozen after the base task, so
  the new feature is the old feature plus the gated output of the newest
  branch. The class-conditional mean of that difference is measured on the
  exemplars, for which both the frozen teacher and the current model can be
  evaluated.
* ``recalibrate_classifier`` retrains only the classifier on class-balanced
  batches in feature space: real features (new-class data, old-class
  exemplars) mixed with samples drawn from the Gaussians, the same number for
  every seen class. Bias towards new or frequent classes is removed in one
  place, instead of stacking a balanced sampler, re-weighting and logit
  adjustment.

The bank also provides nearest-class-mean and Mahalanobis heads, which do not
depend on classifier weights at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def _shrink(cov: torch.Tensor, shrinkage: float) -> torch.Tensor:
    """Shrink a covariance towards a scaled identity with the same trace."""

    dim = cov.shape[0]
    target = torch.eye(dim, dtype=cov.dtype, device=cov.device) * (cov.trace() / dim)
    shrunk = (1.0 - shrinkage) * cov + shrinkage * target
    # Keep it strictly positive definite for Cholesky and inversion.
    eps = 1e-6 * max(float(target[0, 0]), 1e-6)
    return shrunk + eps * torch.eye(dim, dtype=cov.dtype, device=cov.device)


class GaussianClassBank:
    """Per-class Gaussian statistics in the classifier's feature space."""

    def __init__(self, feature_dim: int, shrinkage: float = 0.1, cov_scale: float = 1.0) -> None:
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must be in [0, 1]")
        if cov_scale <= 0:
            raise ValueError("cov_scale must be positive")
        self.feature_dim = int(feature_dim)
        self.shrinkage = float(shrinkage)
        self.cov_scale = float(cov_scale)
        self.means: dict[int, torch.Tensor] = {}
        self.covs: dict[int, torch.Tensor] = {}
        self.counts: dict[int, int] = {}
        self._chol_cache: dict[int, torch.Tensor] = {}
        self._prec_cache: dict[int, torch.Tensor] = {}

    def __contains__(self, class_id: int) -> bool:
        return int(class_id) in self.means

    def __len__(self) -> int:
        return len(self.means)

    def classes(self) -> list[int]:
        return sorted(self.means)

    def _invalidate(self, class_id: int) -> None:
        self._chol_cache.pop(class_id, None)
        self._prec_cache.pop(class_id, None)

    @torch.no_grad()
    def fit_class(self, class_id: int, features: torch.Tensor) -> None:
        """Store the mean and covariance of one class from all its features."""

        class_id = int(class_id)
        feats = features.detach().double().cpu()
        if feats.ndim != 2 or feats.shape[1] != self.feature_dim:
            raise ValueError(f"features must have shape [n, {self.feature_dim}]")
        if feats.shape[0] == 0:
            return
        mean = feats.mean(dim=0)
        if feats.shape[0] > 1:
            centered = feats - mean
            cov = centered.T @ centered / float(feats.shape[0] - 1)
        else:
            cov = torch.zeros(self.feature_dim, self.feature_dim, dtype=torch.float64)
        self.means[class_id] = mean
        self.covs[class_id] = cov
        self.counts[class_id] = int(feats.shape[0])
        self._invalidate(class_id)

    @torch.no_grad()
    def fit(self, features: torch.Tensor, labels: torch.Tensor, classes: Iterable[int]) -> None:
        labels = labels.detach().cpu().long()
        for class_id in classes:
            mask = labels == int(class_id)
            if bool(mask.any()):
                self.fit_class(int(class_id), features[mask.to(features.device)])

    @torch.no_grad()
    def shift(
        self,
        class_id: int,
        delta_mean: torch.Tensor,
        delta_cov: torch.Tensor | None = None,
    ) -> None:
        """Translate one class Gaussian; optionally widen it by ``delta_cov``."""

        class_id = int(class_id)
        if class_id not in self.means:
            return
        self.means[class_id] = self.means[class_id] + delta_mean.detach().double().cpu()
        if delta_cov is not None:
            self.covs[class_id] = self.covs[class_id] + delta_cov.detach().double().cpu()
        self._invalidate(class_id)

    @torch.no_grad()
    def lift(self, index: torch.Tensor) -> None:
        """Re-index every stored Gaussian after a concat expansion.

        The new branch starts as a copy of the previous one, so a feature after
        expansion is ``x[index]`` of the feature before it and the lifted mean
        and covariance are exact (the covariance becomes singular across the
        copied block, which the shrinkage in ``covariance`` handles).
        """

        index = index.detach().long().cpu()
        self.means = {k: v.index_select(0, index).clone() for k, v in self.means.items()}
        self.covs = {
            k: v.index_select(0, index).index_select(1, index).clone() for k, v in self.covs.items()
        }
        self.feature_dim = int(index.numel())
        self._chol_cache = {}
        self._prec_cache = {}

    def covariance(self, class_id: int) -> torch.Tensor:
        """Shrunk, scaled covariance used for sampling and Mahalanobis distance."""

        return _shrink(self.covs[int(class_id)] * self.cov_scale, self.shrinkage)

    def _cholesky(self, class_id: int) -> torch.Tensor:
        if class_id not in self._chol_cache:
            self._chol_cache[class_id] = torch.linalg.cholesky(self.covariance(class_id))
        return self._chol_cache[class_id]

    def _precision(self, class_id: int) -> torch.Tensor:
        if class_id not in self._prec_cache:
            self._prec_cache[class_id] = torch.cholesky_inverse(self._cholesky(class_id))
        return self._prec_cache[class_id]

    @torch.no_grad()
    def sample(
        self,
        class_id: int,
        count: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw ``count`` synthetic features of one class (float32, CPU)."""

        class_id = int(class_id)
        if count <= 0:
            return torch.zeros(0, self.feature_dim)
        noise = torch.randn(count, self.feature_dim, generator=generator, dtype=torch.float64)
        samples = self.means[class_id][None, :] + noise @ self._cholesky(class_id).T
        return samples.float()

    @torch.no_grad()
    def ncm_scores(self, features: torch.Tensor, classes: Sequence[int]) -> torch.Tensor:
        """Cosine similarity to each class mean, shape [n, len(classes)]."""

        means = torch.stack([self.means[int(c)] for c in classes]).float().to(features.device)
        return F.normalize(features.float(), dim=1) @ F.normalize(means, dim=1).T

    @torch.no_grad()
    def mahalanobis_scores(self, features: torch.Tensor, classes: Sequence[int]) -> torch.Tensor:
        """Negative half squared Mahalanobis distance, shape [n, len(classes)]."""

        feats = features.detach().double().cpu()
        columns = []
        for class_id in classes:
            centered = feats - self.means[int(class_id)][None, :]
            precision = self._precision(int(class_id))
            columns.append(-0.5 * ((centered @ precision) * centered).sum(dim=1))
        return torch.stack(columns, dim=1).float().to(features.device)

    def state_dict(self) -> dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "shrinkage": self.shrinkage,
            "cov_scale": self.cov_scale,
            "means": {int(k): v.clone() for k, v in self.means.items()},
            "covs": {int(k): v.clone() for k, v in self.covs.items()},
            "counts": {int(k): int(v) for k, v in self.counts.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.feature_dim = int(state["feature_dim"])
        self.shrinkage = float(state.get("shrinkage", self.shrinkage))
        self.cov_scale = float(state.get("cov_scale", self.cov_scale))
        self.means = {int(k): v.double().cpu() for k, v in dict(state["means"]).items()}
        self.covs = {int(k): v.double().cpu() for k, v in dict(state["covs"]).items()}
        self.counts = {int(k): int(v) for k, v in dict(state.get("counts", {})).items()}
        self._chol_cache = {}
        self._prec_cache = {}


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device | str,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Features (``forward_details(...)["features"]``) and labels, on CPU."""

    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for batch in loader:
        images, targets = batch[0], batch[1]
        outputs = model.forward_details(images.to(device))
        feats.append(outputs["features"].detach().float().cpu())
        labels.append(torch.as_tensor(targets).reshape(-1).long().cpu())
    model.train(was_training)
    if not feats:
        return torch.zeros(0, 0), torch.zeros(0, dtype=torch.long)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def compensate_drift(
    bank: GaussianClassBank,
    old_features: torch.Tensor,
    new_features: torch.Tensor,
    labels: torch.Tensor,
    classes: Iterable[int],
    *,
    include_covariance: bool = True,
    min_samples: int = 1,
) -> dict[int, float]:
    """Shift each old class Gaussian by the mean feature change of its exemplars.

    ``old_features`` and ``new_features`` are the same images through the
    frozen teacher (the space the bank was fitted in) and the current model.
    Returns the norm of every applied shift.
    """

    labels = labels.detach().cpu().long()
    delta = (new_features.double() - old_features.double()).cpu()
    norms: dict[int, float] = {}
    for class_id in classes:
        class_id = int(class_id)
        if class_id not in bank:
            continue
        mask = labels == class_id
        n = int(mask.sum())
        if n < min_samples:
            continue
        class_delta = delta[mask]
        delta_mean = class_delta.mean(dim=0)
        delta_cov = None
        if include_covariance and n > 1:
            centered = class_delta - delta_mean
            delta_cov = centered.T @ centered / float(n - 1)
        bank.shift(class_id, delta_mean, delta_cov)
        norms[class_id] = float(delta_mean.norm())
    return norms


def recalibrate_classifier(
    classifier: nn.Module,
    bank: GaussianClassBank,
    real_features: dict[int, torch.Tensor],
    seen_classes: Sequence[int],
    *,
    epochs: int = 30,
    samples_per_class: int = 256,
    real_fraction: float = 0.5,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    batch_size: int = 128,
    train_scale: bool = True,
    seed: int = 1993,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Retrain the classifier on class-balanced real + Gaussian features.

    Every seen class contributes ``samples_per_class`` features per epoch:
    ``real_fraction`` of them drawn (with replacement) from its real features
    when it has any, the rest sampled from its Gaussian. A class with neither
    is skipped. Plain cross entropy is used, since the batches are balanced.
    """

    if not 0.0 <= real_fraction <= 1.0:
        raise ValueError("real_fraction must be in [0, 1]")
    classes = [
        int(c)
        for c in seen_classes
        if int(c) in bank or real_features.get(int(c)) is not None
    ]
    if len(classes) < 2 or epochs <= 0:
        return {"recalib_loss": 0.0, "recalib_epochs": 0.0}

    params: list[nn.Parameter] = []
    weight = getattr(classifier, "weight", None)
    if isinstance(weight, nn.Parameter):
        params.append(weight)
    bias = getattr(classifier, "bias", None)
    if isinstance(bias, nn.Parameter):
        params.append(bias)
    scale = getattr(classifier, "logit_scale", None)
    if train_scale and isinstance(scale, nn.Parameter):
        params.append(scale)
    previous_flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)

    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(int(seed))
    num_outputs = int(getattr(classifier, "out_features", 0) or weight.shape[0])
    allowed = torch.zeros(num_outputs, dtype=torch.bool)
    allowed[torch.as_tensor(classes)] = True
    allowed = allowed.to(device)

    was_training = classifier.training
    classifier.train()
    last_loss = 0.0
    for _ in range(int(epochs)):
        feats: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        for class_id in classes:
            real = real_features.get(class_id)
            has_real = real is not None and real.shape[0] > 0
            has_gauss = class_id in bank
            n_real = samples_per_class if not has_gauss else int(round(samples_per_class * real_fraction))
            n_real = n_real if has_real else 0
            n_gauss = samples_per_class - n_real if has_gauss else 0
            if has_real and n_real > 0:
                index = torch.randint(0, real.shape[0], (n_real,), generator=generator)
                feats.append(real[index].float())
            if n_gauss > 0:
                feats.append(bank.sample(class_id, n_gauss, generator=generator))
            labels.append(torch.full((n_real + n_gauss,), class_id, dtype=torch.long))
        x = torch.cat(feats)
        y = torch.cat(labels)
        order = torch.randperm(x.shape[0], generator=generator)
        x, y = x[order].to(device), y[order].to(device)
        running, steps = 0.0, 0
        for start in range(0, x.shape[0], batch_size):
            xb, yb = x[start : start + batch_size], y[start : start + batch_size]
            logits = classifier(xb)
            logits = logits.masked_fill(~allowed[None, :], torch.finfo(logits.dtype).min / 2)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            steps += 1
        last_loss = running / max(1, steps)

    classifier.train(was_training)
    for p, flag in zip(params, previous_flags, strict=False):
        p.requires_grad_(flag)
        p.grad = None
    return {"recalib_loss": last_loss, "recalib_epochs": float(epochs)}
