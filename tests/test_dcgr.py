"""Tests for DCGR: equal quotas, Gaussian bank, drift compensation, recalibration."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from adail import ADAILConfig, ADAILNet, ADAILTrainer
from adail.data import ClassIncrementalScenario
from adail.memory import ExemplarMemory
from adail.models.adail_model import CosineClassifier
from adail.rebalance import (
    GaussianClassBank,
    compensate_drift,
    recalibrate_classifier,
)


class TinyBackbone(nn.Module):
    def __init__(self, feature_dim: int = 16):
        super().__init__()
        self.feature_dim = feature_dim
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


def dcgr_config(**overrides) -> ADAILConfig:
    params = dict(
        num_classes=4,
        feature_dim=16,
        memory_size=16,
        dynamic_expansion=False,
        memory_quota_mode="equal",
        memory_selection="herding",
        class_weight_counts="effective",
        use_class_balanced_focal=False,
        logit_adjust_tau=0.0,
        gaussian_bank=True,
        drift_compensation="exemplar",
        recalibrate_classifier=True,
        recalib_epochs=3,
        recalib_samples_per_class=32,
        report_all_heads=True,
    )
    params.update(overrides)
    return ADAILConfig(**params)


def test_equal_quotas_ignore_rarity_and_uncertainty():
    memory = ExemplarMemory(max_size=20, quota_mode="equal")
    quotas = memory.compute_quotas(
        [0, 1, 2],
        uncertainty={0: 0.9, 1: 0.0, 2: 0.1},
        forgetting={1: 0.8},
        class_counts={0: 5000, 1: 10, 2: 300},
    )
    assert quotas == {0: 7, 1: 7, 2: 6}


def test_adaptive_quotas_still_default():
    memory = ExemplarMemory(max_size=20)
    quotas = memory.compute_quotas([0, 1], class_counts={0: 5000, 1: 10})
    assert quotas[1] > quotas[0]


def test_gaussian_bank_fit_sample_and_scores():
    gen = torch.Generator().manual_seed(0)
    bank = GaussianClassBank(feature_dim=4, shrinkage=0.0)
    feats = torch.cat([torch.randn(500, 4, generator=gen) + 3.0, torch.randn(500, 4, generator=gen) - 3.0])
    labels = torch.tensor([0] * 500 + [1] * 500)
    bank.fit(feats, labels, [0, 1])
    assert torch.allclose(bank.means[0].float(), torch.full((4,), 3.0), atol=0.2)
    samples = bank.sample(1, 2000, generator=gen)
    assert samples.shape == (2000, 4)
    assert torch.allclose(samples.mean(0), torch.full((4,), -3.0), atol=0.15)
    probe = torch.tensor([[3.0, 3.0, 3.0, 3.0], [-3.0, -3.0, -3.0, -3.0]])
    assert bank.mahalanobis_scores(probe, [0, 1]).argmax(1).tolist() == [0, 1]
    assert bank.ncm_scores(probe, [0, 1]).argmax(1).tolist() == [0, 1]


def test_shrinkage_keeps_rank_deficient_class_usable():
    bank = GaussianClassBank(feature_dim=32, shrinkage=0.1)
    bank.fit_class(0, torch.randn(5, 32))  # far fewer samples than dimensions
    assert torch.isfinite(bank.sample(0, 10)).all()
    assert torch.isfinite(bank.mahalanobis_scores(torch.randn(3, 32), [0])).all()


def test_drift_compensation_recovers_an_additive_shift():
    gen = torch.Generator().manual_seed(1)
    bank = GaussianClassBank(feature_dim=3, shrinkage=0.0)
    old_space = torch.randn(400, 3, generator=gen)
    bank.fit_class(0, old_space)
    shift = torch.tensor([2.0, -1.0, 0.5])
    exemplars_old = old_space[:20]
    exemplars_new = exemplars_old + shift
    norms = compensate_drift(
        bank, exemplars_old, exemplars_new, torch.zeros(20, dtype=torch.long), [0],
        include_covariance=False,
    )
    expected_mean = old_space.double().mean(0) + shift.double()
    assert torch.allclose(bank.means[0], expected_mean, atol=1e-6)
    assert norms[0] == pytest.approx(float(shift.norm()), rel=1e-5)


def test_recalibration_removes_bias_towards_a_new_class():
    gen = torch.Generator().manual_seed(2)
    dim = 8
    centers = torch.eye(dim)[:3] * 4.0
    bank = GaussianClassBank(feature_dim=dim, shrinkage=0.1)
    real = {}
    for c in range(3):
        feats = centers[c] + torch.randn(300, dim, generator=gen)
        bank.fit_class(c, feats)
        real[c] = feats[:10] if c < 2 else feats  # old classes: few exemplars
    classifier = CosineClassifier(dim, 3, scale=10.0)
    with torch.no_grad():
        # Biased start: the new class row covers the old classes' region, the
        # old rows point nowhere useful, so old samples are called "new".
        biased = torch.randn(3, dim, generator=gen) * 0.1
        biased[2] = centers.sum(0)
        classifier.weight.copy_(biased)
    test = torch.cat([centers[c] + torch.randn(200, dim, generator=gen) for c in range(3)])
    labels = torch.arange(3).repeat_interleave(200)

    def recall_old():
        pred = classifier(test).argmax(1)
        return float((pred[labels < 2] == labels[labels < 2]).float().mean())

    before = recall_old()
    recalibrate_classifier(classifier, bank, real, [0, 1, 2], epochs=40, samples_per_class=128)
    after = recall_old()
    assert after > before + 0.2
    assert after > 0.9


def test_dcgr_trainer_end_to_end_with_heads_and_checkpoint(tmp_path):
    config = dcgr_config()
    model = ADAILNet.from_config(config, backbone=TinyBackbone(16), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    train = ImbalancedDataset({0: 60, 1: 8, 2: 30, 3: 6}, seed=0)
    test = ImbalancedDataset({0: 20, 1: 20, 2: 20, 3: 20}, seed=1)
    scenario = ClassIncrementalScenario.from_string(4, "2-1")
    history = trainer.fit_scenario(
        train, test, scenario, epochs_per_task=2, batch_size=8, train_eval_dataset=train
    )
    last = history["task_results"][-1]
    # Equal quotas: memory_size 16 over 4 classes, 4 each.
    assert last["memory_quotas"] == {0: 4, 1: 4, 2: 4, 3: 4}
    for head in ("classifier", "ncm", "mahalanobis"):
        assert 0.0 <= last["metrics"][f"head_{head}_balanced_accuracy"] <= 1.0
    assert "recalib_loss" in last["metrics"]
    assert "drift_shift_norm_mean" in last["metrics"]
    assert sorted(trainer.gaussian_bank.classes()) == [0, 1, 2, 3]

    path = tmp_path / "dcgr.pt"
    trainer.save_checkpoint(path)
    restored = ADAILTrainer(
        ADAILNet.from_config(config, backbone=TinyBackbone(16), pretrained_backbone=False),
        config,
    )
    restored.load_checkpoint(path)
    for class_id in trainer.gaussian_bank.classes():
        assert torch.equal(
            trainer.gaussian_bank.means[class_id], restored.gaussian_bank.means[class_id]
        )


def test_ncm_head_drives_reported_metrics():
    config = dcgr_config(inference_head="ncm", recalibrate_classifier=False)
    model = ADAILNet.from_config(config, backbone=TinyBackbone(16), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    train = ImbalancedDataset({0: 30, 1: 30, 2: 30, 3: 30}, seed=0)
    scenario = ClassIncrementalScenario.from_string(4, "2-2")
    history = trainer.fit_scenario(train, train, scenario, epochs_per_task=1, batch_size=8)
    metrics = history["task_results"][-1]["metrics"]
    assert metrics["seen_accuracy"] == pytest.approx(metrics["head_ncm_accuracy"])


def test_effective_class_weights_use_sampler_exposure(monkeypatch):
    captured = {}
    import adail.trainer as trainer_module

    original = trainer_module.class_balanced_focal_loss

    def spy(logits, targets, class_counts, **kwargs):
        captured.setdefault("counts", dict(class_counts))
        return original(logits, targets, class_counts, **kwargs)

    monkeypatch.setattr(trainer_module, "class_balanced_focal_loss", spy)
    config = dcgr_config(use_class_balanced_focal=True, gaussian_bank=False,
                         drift_compensation="none", recalibrate_classifier=False,
                         report_all_heads=False)
    model = ADAILNet.from_config(config, backbone=TinyBackbone(16), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    train = ImbalancedDataset({0: 60, 1: 6, 2: 10, 3: 10}, seed=0)
    scenario = ClassIncrementalScenario.from_string(4, "2-2")
    trainer.fit_scenario(train, train, scenario, epochs_per_task=1, batch_size=8)
    counts = captured["counts"]  # first call: the base task
    # Balanced base sampler: both classes drawn about equally, not 60 vs 6.
    assert abs(counts[0] - counts[1]) <= 1


def test_config_requires_bank_for_dcgr_parts():
    with pytest.raises(ValueError):
        ADAILConfig(num_classes=3, recalibrate_classifier=True)
    with pytest.raises(ValueError):
        ADAILConfig(num_classes=3, inference_head="mahalanobis")


def test_dcgr_preset_turns_everything_on():
    from adail import DCGR_DEFAULTS

    config = ADAILConfig.dcgr(7, memory_size=140)
    for key, value in DCGR_DEFAULTS.items():
        assert getattr(config, key) == value
    assert config.memory_size == 140
