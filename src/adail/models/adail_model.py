from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from adail.modules import PrototypeBank

from .backbone import build_resnet18_backbone, build_selective_expandable_resnet18

if TYPE_CHECKING:
    from adail.config import ADAILConfig


def lift_index(old_dim: int, new_dim: int, block: int, device=None) -> torch.Tensor:
    """Coordinate map of a concat expansion: keep every old coordinate and fill
    each new ``block`` with a copy of the last one.

    A new concat branch starts as an exact copy of the previous branch, so a
    feature right after expansion is exactly ``x[:, lift_index(...)]`` of the
    feature before it. Prototypes, Gaussian statistics and teacher features are
    lifted with the same map, which keeps them exact in the new space.
    """

    old_dim, new_dim, block = int(old_dim), int(new_dim), int(block)
    if new_dim < old_dim or block <= 0 or old_dim < block:
        raise ValueError("invalid lift dimensions")
    index = list(range(old_dim))
    while len(index) < new_dim:
        index.extend(range(old_dim - block, old_dim))
    return torch.as_tensor(index[:new_dim], dtype=torch.long, device=device)


class CosineClassifier(nn.Module):
    """Normalized classifier with an optional learned logit scale."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        scale: float = 10.0,
        learnable_scale: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        scale_tensor = torch.tensor(float(scale))
        if learnable_scale:
            self.logit_scale = nn.Parameter(scale_tensor)
        else:
            self.register_buffer("logit_scale", scale_tensor)

    def cosine(self, features: torch.Tensor) -> torch.Tensor:
        """Cosine similarity to every class weight, before the learned scale."""

        features = F.normalize(features, dim=1)
        weights = F.normalize(self.weight, dim=1)
        return F.linear(features, weights)

    def scale_logits(self, cosine: torch.Tensor) -> torch.Tensor:
        return self.logit_scale.clamp(1e-3, 100.0) * cosine

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.scale_logits(self.cosine(features))

    @torch.no_grad()
    def imprint(self, class_ids: list[int], vectors: torch.Tensor) -> None:
        if not class_ids:
            return
        class_index = torch.as_tensor(class_ids, dtype=torch.long, device=self.weight.device)
        self.weight.index_copy_(
            0,
            class_index,
            F.normalize(vectors.to(self.weight.device), dim=1),
        )

    def expand(self, new_num_classes: int) -> None:
        if new_num_classes <= self.out_features:
            return
        self.resize(new_num_classes)

    @torch.no_grad()
    def lift_inputs(
        self, index: torch.Tensor, init: str = "copy", old_dim: int | None = None
    ) -> None:
        """Grow the input columns after a concat expansion (see ``lift_index``).

        ``init="copy"`` copies the last block into the new columns. With one
        old branch this leaves every cosine unchanged, because both the weight
        and the feature are duplicated. ``init="random"`` (LO2LN) fills the
        new columns with small uniform noise, so every class keeps relying on
        the frozen coordinates until training gives the new branch weight.
        """

        index = index.to(self.weight.device)
        weight = self.weight.detach().index_select(1, index).clone()
        if init == "random":
            if old_dim is None:
                raise ValueError("old_dim is required for random initialization")
            # LO2LN: U(-1/sqrt(dim), 1/sqrt(dim)), here relative to the row norm.
            bound = self.weight.detach().norm(dim=1).mean() / float(index.numel()) ** 0.5
            weight[:, old_dim:].uniform_(-1.0, 1.0).mul_(bound)
        elif init != "copy":
            raise ValueError("init must be 'copy' or 'random'")
        self.weight = nn.Parameter(weight)
        self.in_features = int(index.numel())

    def resize(self, num_classes: int) -> None:
        """Grow (new rows randomly initialized) or shrink to `num_classes` rows."""

        num_classes = int(num_classes)
        if num_classes == self.out_features:
            return
        old_weight = self.weight
        new_weight = old_weight.new_empty(num_classes, self.in_features)
        nn.init.kaiming_normal_(new_weight, nonlinearity="linear")
        kept = min(num_classes, self.out_features)
        with torch.no_grad():
            new_weight[:kept].copy_(old_weight[:kept])
        self.weight = nn.Parameter(new_weight)
        self.out_features = num_classes


class ADAILNet(nn.Module):
    """Backbone, classifier, and prototype bank for ADAIL."""

    def __init__(
        self,
        num_classes: int,
        backbone: nn.Module | None = None,
        feature_dim: int | None = None,
        pretrained_backbone: bool = True,
        prototype_momentum: float = 0.9,
        prototype_margin: float = 1.0,
        classifier_type: str = "cosine",
        cosine_scale: float = 10.0,
        learnable_cosine_scale: bool = True,
        dynamic_expansion: bool = True,
        dynamic_gate_init: float = -2.0,
        freeze_shared_after_base: bool = True,
        expansion_mode: str = "residual",
    ) -> None:
        super().__init__()
        if backbone is None:
            if dynamic_expansion:
                backbone, inferred_dim = build_selective_expandable_resnet18(
                    pretrained=pretrained_backbone,
                    gate_init=dynamic_gate_init,
                    freeze_shared_after_base=freeze_shared_after_base,
                    mode=expansion_mode,
                )
            else:
                backbone, inferred_dim = build_resnet18_backbone(pretrained=pretrained_backbone)
            feature_dim = inferred_dim if feature_dim is None else feature_dim
        if feature_dim is None:
            raise ValueError("feature_dim must be provided when using a custom backbone")

        self.backbone = backbone
        self.feature_dim = feature_dim
        # Width of one branch; the auxiliary head always sees one branch.
        self.branch_dim = int(getattr(backbone, "branch_dim", feature_dim))
        self.classifier_type = classifier_type
        if classifier_type == "cosine":
            self.classifier: nn.Module = CosineClassifier(
                feature_dim,
                num_classes,
                scale=cosine_scale,
                learnable_scale=learnable_cosine_scale,
            )
            self.aux_classifier: nn.Module = CosineClassifier(
                self.branch_dim,
                num_classes + 1,
                scale=cosine_scale,
                learnable_scale=learnable_cosine_scale,
            )
        elif classifier_type == "linear":
            self.classifier = nn.Linear(feature_dim, num_classes)
            self.aux_classifier = nn.Linear(self.branch_dim, num_classes + 1)
        else:
            raise ValueError("classifier_type must be 'cosine' or 'linear'")
        self.prototypes = PrototypeBank(
            num_classes=num_classes,
            feature_dim=feature_dim,
            momentum=prototype_momentum,
            margin=prototype_margin,
        )
        # Keep the frozen teacher out of PyTorch's module registry to avoid saving
        # a duplicated model in checkpoints or sending it to optimizers by accident.
        object.__setattr__(self, "_old_model", None)

    @classmethod
    def from_config(
        cls,
        config: ADAILConfig,
        *,
        backbone: nn.Module | None = None,
        pretrained_backbone: bool = True,
    ) -> ADAILNet:
        """Construct a model with every architecture option from a config."""

        return cls(
            num_classes=config.num_classes,
            backbone=backbone,
            feature_dim=config.feature_dim if backbone is not None else None,
            pretrained_backbone=pretrained_backbone,
            prototype_momentum=config.prototype_momentum,
            prototype_margin=config.prototype_margin,
            classifier_type=config.classifier_type,
            cosine_scale=config.cosine_scale,
            learnable_cosine_scale=config.learnable_cosine_scale,
            dynamic_expansion=config.dynamic_expansion,
            dynamic_gate_init=config.dynamic_gate_init,
            freeze_shared_after_base=config.freeze_shared_after_base,
            expansion_mode=config.expansion_mode,
        )

    @property
    def old_model(self) -> ADAILNet | None:
        return getattr(self, "_old_model", None)

    @property
    def num_classes(self) -> int:
        return self.classifier.out_features

    @property
    def num_branches(self) -> int:
        return int(getattr(self.backbone, "num_branches", 1))

    @property
    def is_concat(self) -> bool:
        return getattr(self.backbone, "mode", "residual") == "concat"

    def forward_details(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if hasattr(self.backbone, "forward_details"):
            features, latest_features = self.backbone.forward_details(x)
        else:
            features = self.backbone(x)
            latest_features = features
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        if latest_features.ndim > 2:
            latest_features = torch.flatten(latest_features, 1)
        logits, cosine_logits = self._classify(features)
        return {
            "logits": logits,
            # Unscaled cosine similarities for a cosine classifier (equal to
            # "logits" for a linear one); margins are measured in this space.
            "cosine_logits": cosine_logits,
            "features": features,
            "aux_logits": self.aux_classifier(latest_features),
            "latest_features": latest_features,
        }

    def _classify(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(self.classifier, CosineClassifier):
            cosine = self.classifier.cosine(features)
            return self.classifier.scale_logits(cosine), cosine
        logits = self.classifier(features)
        return logits, logits

    def forward(self, x: torch.Tensor, return_features: bool = False):
        outputs = self.forward_details(x)
        logits, features = outputs["logits"], outputs["features"]
        if return_features:
            return logits, features
        return logits

    @torch.no_grad()
    def freeze_old_model(self) -> None:
        """Snapshot the current model as frozen teacher for the next CIL task."""

        # Discard a teacher from t-2 before copying the t-1 student. The teacher
        # is intentionally not a registered submodule, but deepcopy would still
        # recursively duplicate it if the reference were left in place.
        object.__setattr__(self, "_old_model", None)
        old = copy.deepcopy(self)
        object.__setattr__(old, "_old_model", None)
        old.eval()
        for param in old.parameters():
            param.requires_grad = False
        object.__setattr__(self, "_old_model", old)

    def clear_old_model(self) -> None:
        """Remove the frozen teacher reference."""

        object.__setattr__(self, "_old_model", None)

    def reset_aux_classifier(self) -> None:
        """Reinitialize the separate auxiliary head for a new incremental task."""

        if isinstance(self.aux_classifier, CosineClassifier):
            nn.init.kaiming_normal_(self.aux_classifier.weight, nonlinearity="linear")
        else:
            nn.init.kaiming_uniform_(self.aux_classifier.weight, nonlinearity="linear")
            if self.aux_classifier.bias is not None:
                nn.init.zeros_(self.aux_classifier.bias)

    def expand_representation(self, classifier_init: str = "copy") -> bool:
        """Add a high-level feature branch when the backbone supports it.

        In concat mode the fused feature grows by one branch. Prototypes are
        lifted exactly with ``lift_index`` (the new branch is a copy of the
        previous one); the classifier's new columns are initialized as
        ``classifier_init`` says (see ``CosineClassifier.lift_inputs``).
        """

        if not hasattr(self.backbone, "expand"):
            return False
        old_dim = int(getattr(self.backbone, "feature_dim", self.feature_dim))
        self.backbone.expand()
        new_dim = int(getattr(self.backbone, "feature_dim", self.feature_dim))
        if new_dim != old_dim:
            index = lift_index(
                old_dim, new_dim, self.branch_dim, device=next(self.parameters()).device
            )
            if isinstance(self.classifier, CosineClassifier):
                self.classifier.lift_inputs(index, init=classifier_init, old_dim=old_dim)
            else:
                old = self.classifier
                new = nn.Linear(new_dim, old.out_features, bias=old.bias is not None).to(
                    old.weight.device
                )
                with torch.no_grad():
                    new.weight.copy_(old.weight.index_select(1, index))
                    if classifier_init == "random":
                        bound = 1.0 / float(new_dim) ** 0.5
                        new.weight[:, old_dim:].uniform_(-bound, bound)
                    if old.bias is not None:
                        new.bias.copy_(old.bias)
                self.classifier = new
            self.prototypes.lift(index)
            self.feature_dim = new_dim
        return True

    def ensure_num_branches(self, count: int) -> None:
        if not hasattr(self.backbone, "expand"):
            return
        while self.num_branches < int(count):
            self.expand_representation()

    def configure_phase(self, phase: str) -> None:
        """Toggle the newest representation for new/old alternating phases."""

        if phase not in {"new", "old"}:
            raise ValueError("phase must be 'new' or 'old'")
        if hasattr(self.backbone, "set_latest_branch_trainable"):
            self.backbone.set_latest_branch_trainable(phase == "new")
        self.aux_classifier.requires_grad_(phase == "new")

    @property
    def has_auxiliary_branch(self) -> bool:
        """Whether a distinct newest representation can support auxiliary CE."""

        return self.num_branches > 1 and hasattr(self.backbone, "forward_details")

    def mask_new_class_gradients(self, new_classes: list[int]) -> None:
        """Zero the gradient of new-class classifier rows.

        Zeroing the gradient alone does not freeze the rows under SGD with
        momentum or weight decay; the trainer restores them around the
        optimizer step instead (see ``ADAILTrainer._step_with_frozen_rows``).
        """

        weight = getattr(self.classifier, "weight", None)
        if weight is not None and weight.grad is not None and new_classes:
            weight.grad[new_classes] = 0
        bias = getattr(self.classifier, "bias", None)
        if bias is not None and bias.grad is not None and new_classes:
            bias.grad[new_classes] = 0

    @torch.no_grad()
    def imprint_classes(
        self,
        class_ids: list[int],
        features: torch.Tensor,
        labels: torch.Tensor,
        aux_features: torch.Tensor | None = None,
    ) -> None:
        """Initialize class weights and prototypes from feature centroids.

        ``aux_features`` (the newest branch only) imprint the auxiliary head when
        it is narrower than the fused feature, as in concat mode.
        """

        vectors = []
        aux_vectors = []
        valid_ids = []
        for class_id in class_ids:
            mask = labels == int(class_id)
            if bool(mask.any()):
                valid_ids.append(int(class_id))
                vectors.append(features[mask].mean(dim=0))
                if aux_features is not None:
                    aux_vectors.append(aux_features[mask].mean(dim=0))
        if not vectors:
            return
        stacked = torch.stack(vectors).to(next(self.parameters()).device)
        aux_stacked = torch.stack(aux_vectors).to(stacked.device) if aux_vectors else stacked
        label_tensor = torch.as_tensor(valid_ids, device=stacked.device, dtype=torch.long)
        self.prototypes.update(stacked, label_tensor)
        if isinstance(self.classifier, CosineClassifier):
            self.classifier.imprint(valid_ids, stacked)
        else:
            self.classifier.weight.index_copy_(0, label_tensor, F.normalize(stacked, dim=1))
            if self.classifier.bias is not None:
                self.classifier.bias.index_fill_(0, label_tensor, 0.0)
        if isinstance(self.aux_classifier, CosineClassifier):
            if aux_stacked.shape[1] == self.aux_classifier.in_features:
                self.aux_classifier.imprint(valid_ids, aux_stacked)
            elif stacked.shape[1] == self.aux_classifier.in_features:
                self.aux_classifier.imprint(valid_ids, stacked)

    def expand_classes(self, new_num_classes: int) -> None:
        """Expand classifier/prototypes while preserving old weights."""

        if new_num_classes <= self.num_classes:
            return
        self.resize_classes(new_num_classes)

    def resize_classes(self, num_classes: int) -> None:
        """Grow or shrink the classifier and prototype bank.

        Rows of classes that exist before and after are kept; new rows are
        freshly initialized and new prototypes start uninitialized.
        """

        num_classes = int(num_classes)
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        if num_classes == self.num_classes:
            return
        if isinstance(self.classifier, CosineClassifier):
            self.classifier.resize(num_classes)
            if isinstance(self.aux_classifier, CosineClassifier):
                self.aux_classifier.resize(num_classes + 1)
        else:
            old_classifier = self.classifier
            new_classifier = nn.Linear(
                self.feature_dim, num_classes, bias=old_classifier.bias is not None
            ).to(old_classifier.weight.device)
            kept = min(num_classes, old_classifier.out_features)
            with torch.no_grad():
                new_classifier.weight[:kept].copy_(old_classifier.weight[:kept])
                if old_classifier.bias is not None:
                    new_classifier.bias[:kept].copy_(old_classifier.bias[:kept])
            self.classifier = new_classifier
            old_aux = self.aux_classifier
            new_aux = nn.Linear(
                old_aux.in_features,
                num_classes + 1,
                bias=getattr(old_aux, "bias", None) is not None,
            ).to(old_aux.weight.device)
            kept_aux = min(num_classes + 1, old_aux.out_features)
            with torch.no_grad():
                new_aux.weight[:kept_aux].copy_(old_aux.weight[:kept_aux])
                if getattr(old_aux, "bias", None) is not None:
                    new_aux.bias[:kept_aux].copy_(old_aux.bias[:kept_aux])
            self.aux_classifier = new_aux
        self.prototypes.resize(num_classes)
