"""Regression tests for drift compensation, imbalance handling, and CIL logic."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from adail import ADAILConfig, ADAILNet, ADAILTrainer
from adail.calibration import calibrated_steps
from adail.data import ClassIncrementalScenario
from adail.memory import ExemplarMemory
from adail.modules import (
    PrototypeBank,
    effective_number_weights,
    ordinal_constraint_loss,
    resolve_focal_beta,
)


class TinyBackbone(nn.Module):
    def __init__(self, feature_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(12, feature_dim), nn.ReLU())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class ImbalancedDataset(Dataset):
    def __init__(self, counts: dict[int, int], seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for cls, n in counts.items():
            xs.append(torch.randn(n, 3, 2, 2, generator=gen) + cls * 1.5)
            ys.extend([cls] * n)
        self.images = torch.cat(xs)
        self.targets = ys

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.images[idx], self.targets[idx]


def test_compactness_loss_is_not_dimension_shrunk():
    bank = PrototypeBank(num_classes=2, feature_dim=512)
    proto = torch.zeros(1, 512)
    proto[0, 0] = 1.0
    bank.update(proto, torch.tensor([0]))
    feat = torch.zeros(1, 512, requires_grad=True)
    with torch.no_grad():
        feat_val = torch.zeros(1, 512)
        feat_val[0, 1] = 1.0
    feat = feat_val.clone().requires_grad_(True)
    loss = bank.compactness_loss(feat, torch.tensor([0]))
    assert float(loss) == pytest.approx(2.0, abs=1e-5)


def test_refresh_prototypes_is_order_and_batch_size_independent():
    dataset = ImbalancedDataset({0: 15, 1: 5}, seed=2)
    config = ADAILConfig(
        num_classes=2,
        feature_dim=8,
        memory_size=10,
        dynamic_expansion=False,
        prototype_momentum=0.9,
    )
    model_a = ADAILNet.from_config(config, backbone=TinyBackbone(8), pretrained_backbone=False)
    model_b = ADAILNet.from_config(config, backbone=TinyBackbone(8), pretrained_backbone=False)
    model_b.load_state_dict(model_a.state_dict())

    trainer_a = ADAILTrainer(model_a, config)
    trainer_b = ADAILTrainer(model_b, config)
    loader_a = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
    loader_b = torch.utils.data.DataLoader(dataset, batch_size=13, shuffle=False)
    trainer_a.refresh_prototypes(loader_a)
    trainer_b.refresh_prototypes(loader_b)
    assert torch.allclose(
        trainer_a.model.prototypes.vectors, trainer_b.model.prototypes.vectors, atol=1e-5
    )


def test_auxiliary_classifier_is_separate_from_main_classifier():
    model = ADAILNet(
        num_classes=4,
        backbone=TinyBackbone(8),
        feature_dim=8,
        pretrained_backbone=False,
        dynamic_expansion=False,
    )
    assert model.aux_classifier is not model.classifier
    assert model.aux_classifier.out_features == 5
    details = model.forward_details(torch.randn(3, 3, 2, 2))
    assert details["logits"].shape == (3, 4)
    assert details["aux_logits"].shape == (3, 5)

    # Grad on aux_logits must not touch main classifier parameters.
    details["aux_logits"].sum().backward()
    assert model.classifier.weight.grad is None
    assert model.aux_classifier.weight.grad is not None


def test_effective_train_counts_prevents_inverted_weighting_under_balanced_replay():
    dataset = ImbalancedDataset({0: 30, 1: 10, 2: 20}, seed=4)
    config = ADAILConfig(
        num_classes=3,
        feature_dim=8,
        memory_size=12,
        dynamic_expansion=False,
        alternating_objectives=False,
        logit_adjust_tau=0.0,
    )
    model = ADAILNet.from_config(config, backbone=TinyBackbone(8), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    scenario = ClassIncrementalScenario.from_string(3, "2-1")
    trainer.fit_scenario(dataset, dataset, scenario, epochs_per_task=1, batch_size=6)

    # In task 1 (proportional balanced replay), every seen class should have
    # nearly equal effective exposure regardless of memory quota differences.
    eff = list(trainer.current_effective_train_counts.values())
    assert len(eff) == 3
    assert max(eff) - min(eff) <= max(2, int(0.15 * max(eff)))


def test_adaptive_focal_beta_and_weighted_ordinal_loss():
    counts = {0: 25000, 1: 700}
    beta_adaptive = resolve_focal_beta(counts, 0.999, adaptive=True)
    assert beta_adaptive > 0.999
    weights = effective_number_weights(counts, num_classes=2, beta=beta_adaptive)
    assert float(weights[1] / weights[0]) > 5.0

    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0, 2])
    weighted = ordinal_constraint_loss(
        logits, labels, class_weights=torch.tensor([0.2, 1.0, 2.0])
    )
    assert weighted.ndim == 0 and torch.isfinite(weighted)


def test_forgetting_does_not_leak_test_set_and_memory_respects_floor():
    train_ds = ImbalancedDataset({0: 20, 1: 6, 2: 8}, seed=7)
    test_a = ImbalancedDataset({0: 10, 1: 10, 2: 10}, seed=8)
    # Deliberately flip test labels to verify test_dataset does not alter quotas.
    test_b = ImbalancedDataset({0: 10, 1: 10, 2: 10}, seed=8)
    test_b.targets = [(y + 1) % 3 for y in test_b.targets]

    scenario = ClassIncrementalScenario.from_string(3, "2-1")
    cfg = ADAILConfig(
        num_classes=3,
        feature_dim=8,
        memory_size=9,
        dynamic_expansion=False,
        alternating_objectives=False,
        memory_selection="random",
    )

    torch.manual_seed(11)
    t_a = ADAILTrainer(
        ADAILNet.from_config(cfg, backbone=TinyBackbone(8), pretrained_backbone=False), cfg
    )
    hist_a = t_a.fit_scenario(train_ds, test_a, scenario, epochs_per_task=1, batch_size=4)

    torch.manual_seed(11)
    t_b = ADAILTrainer(
        ADAILNet.from_config(cfg, backbone=TinyBackbone(8), pretrained_backbone=False), cfg
    )
    hist_b = t_b.fit_scenario(train_ds, test_b, scenario, epochs_per_task=1, batch_size=4)

    assert hist_a["class_forgetting"] == hist_b["class_forgetting"]
    assert t_a.memory.quotas == t_b.memory.quotas

    mem = ExemplarMemory(max_size=10)
    quotas = mem.compute_quotas([0, 1, 2], class_counts={0: 10000, 1: 10000, 2: 10}, total=10)
    assert all(q >= 1 for q in quotas.values())


def test_saved_logits_use_effective_counts_for_calibration(tmp_path):
    ds = ImbalancedDataset({0: 24, 1: 8, 2: 16}, seed=5)
    cfg = ADAILConfig(
        num_classes=3,
        feature_dim=8,
        memory_size=6,
        dynamic_expansion=False,
        alternating_objectives=False,
        save_logits=True,
    )
    model = ADAILNet.from_config(cfg, backbone=TinyBackbone(8), pretrained_backbone=False)
    trainer = ADAILTrainer(model, cfg)
    trainer.fit_scenario(
        ds,
        ds,
        ClassIncrementalScenario.from_string(3, "2-1"),
        epochs_per_task=1,
        batch_size=4,
        val_dataset=ds,
    )
    paths = trainer.save_logit_records(tmp_path / "logits")
    assert any(p.name == "task_1_val.npz" for p in paths)
    data = np.load(tmp_path / "logits" / "task_1_test.npz")
    assert "effective_train_counts" in data
    steps = calibrated_steps(tmp_path / "logits", tau=1.0, num_classes=3)
    assert len(steps) == 2
