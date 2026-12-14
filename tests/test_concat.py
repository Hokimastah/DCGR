"""Tests for the 0.8 concat (DER/LO2LN) expansion mode."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import Dataset

from adail import DCGR_CONCAT_DEFAULTS, ADAILConfig, ADAILNet, ADAILTrainer
from adail.data import ClassIncrementalScenario
from adail.models.adail_model import lift_index
from adail.rebalance import GaussianClassBank, compensate_drift, extract_features


class TinyImages(Dataset):
    def __init__(self, per_class: dict[int, int], seed: int = 0, size: int = 32):
        gen = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for cls, n in per_class.items():
            xs.append(torch.randn(n, 3, size, size, generator=gen) * 0.5 + 0.3 * cls)
            ys.extend([cls] * n)
        self.images = torch.cat(xs)
        self.targets = ys

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.images[idx], self.targets[idx]


def concat_model(num_classes: int = 4, init: str = "random") -> ADAILNet:
    torch.manual_seed(0)
    config = ADAILConfig.dcgr_concat(num_classes, concat_classifier_init=init)
    return ADAILNet.from_config(config, pretrained_backbone=False)


def test_lift_index_keeps_old_coordinates_and_copies_last_block():
    index = lift_index(4, 6, 2)
    assert index.tolist() == [0, 1, 2, 3, 2, 3]
    with pytest.raises(ValueError):
        lift_index(4, 2, 2)


def test_concat_features_grow_and_old_coordinates_never_change():
    model = concat_model().eval()
    images = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        before = model.forward_details(images)["features"]
    assert before.shape == (3, 512)

    model.expand_representation()
    model.eval()
    assert model.feature_dim == 1024 and model.num_branches == 2
    with torch.no_grad():
        out = model.forward_details(images)
    assert out["features"].shape == (3, 1024)
    assert out["latest_features"].shape == (3, 512)
    # Copied branch: both halves equal the old feature right after expansion.
    assert torch.allclose(out["features"][:, :512], before, atol=1e-6)
    assert torch.allclose(out["features"][:, 512:], before, atol=1e-6)
    assert out["aux_logits"].shape == (3, 5)

    # Training the new branch must not touch the old coordinates.
    model.train()
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    assert trainable, "the new branch must be trainable"
    assert not any(p.requires_grad for p in model.backbone.branches[0].parameters())
    assert not any(p.requires_grad for p in model.backbone.shared.parameters())
    optimizer = torch.optim.SGD(trainable, lr=0.5)
    for _ in range(2):
        optimizer.zero_grad()
        model.forward_details(torch.randn(4, 3, 32, 32))["features"].pow(2).sum().backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = model.forward_details(images)["features"]
    assert torch.allclose(after[:, :512], before, atol=1e-6)
    assert not torch.allclose(after[:, 512:], before, atol=1e-3)


def test_copy_init_preserves_cosine_logits_at_first_expansion():
    model = concat_model(init="copy").eval()
    images = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        before = model.forward_details(images)["cosine_logits"]
    model.expand_representation(classifier_init="copy")
    model.eval()
    with torch.no_grad():
        after = model.forward_details(images)["cosine_logits"]
    assert torch.allclose(before, after, atol=1e-5)


def test_random_init_keeps_old_columns_and_starts_new_columns_small():
    model = concat_model(init="random")
    old_weight = model.classifier.weight.detach().clone()
    model.expand_representation(classifier_init="random")
    weight = model.classifier.weight.detach()
    assert weight.shape == (4, 1024)
    assert torch.equal(weight[:, :512], old_weight)
    assert bool((weight[:, 512:].norm(dim=1) < weight[:, :512].norm(dim=1)).all())
    assert model.prototypes.vectors.shape == (4, 1024)


def test_gaussian_bank_lift_matches_fitting_lifted_features():
    gen = torch.Generator().manual_seed(1)
    feats = torch.randn(40, 6, generator=gen)
    labels = torch.tensor([0] * 20 + [1] * 20)
    index = lift_index(6, 9, 3)

    lifted = GaussianClassBank(6)
    lifted.fit(feats, labels, [0, 1])
    lifted.lift(index)
    direct = GaussianClassBank(9)
    direct.fit(feats[:, index], labels, [0, 1])

    assert lifted.feature_dim == 9
    for cls in (0, 1):
        assert torch.allclose(lifted.means[cls], direct.means[cls])
        assert torch.allclose(lifted.covs[cls], direct.covs[cls])
    # The duplicated block is singular; shrinkage must keep scoring usable.
    scores = lifted.mahalanobis_scores(feats[:, index], [0, 1])
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize("phase", ["new", "old"])
def test_frozen_mask_step_follows_lo2ln(phase):
    model = concat_model()
    config = ADAILConfig.dcgr_concat(4)
    trainer = ADAILTrainer(model, config)
    model.expand_representation()
    trainer.frozen_feature_dim = 512
    model.configure_phase(phase)
    optimizer = trainer.build_optimizer()
    weight = model.classifier.weight
    before = weight.detach().clone()
    old_classes = [0, 1]
    mask = trainer._concat_frozen_mask(phase, old_classes)
    for _ in range(3):
        optimizer.zero_grad()
        weight.grad = torch.ones_like(weight)
        trainer._step_with_frozen_mask(optimizer, mask, old_classes)

    after = weight.detach()
    # Old-class weights on the frozen coordinates never move.
    assert torch.equal(after[:2, :512], before[:2, :512])
    # New-class weights on the frozen coordinates always train.
    assert not torch.equal(after[2:, :512], before[2:, :512])
    if phase == "new":
        assert not torch.equal(after[:, 512:], before[:, 512:])
    else:
        # Stability phase: every weight on the new branch is frozen.
        assert torch.equal(after[:, 512:], before[:, 512:])
    buffer = optimizer.state[weight]["momentum_buffer"]
    assert torch.equal(buffer[mask], torch.zeros_like(buffer[mask]))


def test_residual_mode_has_no_concat_mask():
    config = ADAILConfig.dcgr(4)
    model = ADAILNet.from_config(config, pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    model.expand_representation()
    assert model.feature_dim == 512
    assert trainer._concat_frozen_mask("old", [0, 1]) is None


def test_dcgr_concat_preset_and_validation():
    config = ADAILConfig.dcgr_concat(5, lambda_ranking=3.0)
    assert config.expansion_mode == "concat"
    assert config.lambda_ranking == 3.0
    assert config.ranking_margin == 0.4 and not config.ordinal_aware_margin
    assert not config.distill_memory_only and not config.recalibrate_classifier
    assert config.gaussian_bank and config.memory_quota_mode == "equal"
    assert DCGR_CONCAT_DEFAULTS["expansion_mode"] == "concat"
    assert ADAILConfig.from_dict(config.to_dict()).expansion_mode == "concat"
    with pytest.raises(ValueError):
        ADAILConfig(num_classes=3, expansion_mode="stack")
    with pytest.raises(ValueError):
        ADAILConfig(num_classes=3, concat_classifier_init="zeros")


class RecordingTrainer(ADAILTrainer):
    def _dcgr_after_task(self, **kwargs):
        self.bank_means_before = {k: v.clone() for k, v in self.gaussian_bank.means.items()}
        logs = super()._dcgr_after_task(**kwargs)
        self.bank_means_after = {k: v.clone() for k, v in self.gaussian_bank.means.items()}
        return logs


def test_concat_fit_scenario_end_to_end(tmp_path):
    torch.manual_seed(0)
    config = ADAILConfig.dcgr_concat(
        3,
        memory_size=6,
        use_ordinal=True,
        report_all_heads=True,
        sampler_seed=0,
    )
    config.optimizer.backbone_lr = 0.001
    config.optimizer.head_lr = 0.01
    model = ADAILNet.from_config(config, pretrained_backbone=False)
    trainer = RecordingTrainer(model, config)
    train = TinyImages({0: 6, 1: 6, 2: 6}, seed=0)
    test = TinyImages({0: 3, 1: 3, 2: 3}, seed=1)
    scenario = ClassIncrementalScenario.from_string(3, "2-1")

    result = trainer.fit_scenario(train, test, scenario, epochs_per_task=2, batch_size=6)

    assert result["num_representation_branches"] == 2
    assert model.feature_dim == 1024 and trainer.frozen_feature_dim == 512
    assert trainer.gaussian_bank.feature_dim == 1024
    teacher = model.old_model
    # Old-class classifier weights on the frozen coordinates are untouched by task 2.
    assert torch.equal(
        model.classifier.weight[:2, :512].detach(), teacher.classifier.weight[:2, :512]
    )
    for p_student, p_teacher in zip(
        model.backbone.branches[0].parameters(),
        teacher.backbone.branches[0].parameters(),
        strict=True,
    ):
        assert torch.equal(p_student, p_teacher)
    # Drift compensation only moves the new-branch coordinates of old classes.
    for cls in (0, 1):
        before = trainer.bank_means_before[cls]
        after = trainer.bank_means_after[cls]
        assert torch.allclose(before[:512], after[:512], atol=1e-5)
    metrics = result["task_results"][-1]["metrics"]
    assert "head_ncm_balanced_accuracy" in metrics
    assert "head_mahalanobis_balanced_accuracy" in metrics

    # Checkpoint round trip rebuilds the wider classifier and the frozen dim.
    path = tmp_path / "concat.pt"
    trainer.save_checkpoint(path)
    restored_model = ADAILNet.from_config(config, pretrained_backbone=False)
    restored = ADAILTrainer(restored_model, config)
    restored.load_checkpoint(path)
    assert restored_model.feature_dim == 1024 and restored.frozen_feature_dim == 512
    images = test.images[:4]
    model.eval()
    restored_model.eval()
    with torch.no_grad():
        assert torch.allclose(model(images), restored_model(images), atol=1e-5)


def test_concat_drift_delta_is_zero_on_frozen_coordinates():
    model = concat_model()
    data = TinyImages({0: 4, 1: 4}, seed=2)
    teacher_feats, _ = extract_features(model, data, "cpu", batch_size=4)
    model.freeze_old_model()
    model.expand_representation()
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.5)
    model.train()
    optimizer.zero_grad()
    model.forward_details(data.images)["features"].pow(2).sum().backward()
    optimizer.step()
    student_feats, labels = extract_features(model, data, "cpu", batch_size=4)
    lifted = teacher_feats[:, lift_index(512, 1024, 512)]

    bank = GaussianClassBank(512)
    bank.fit(teacher_feats, labels, [0, 1])
    bank.lift(lift_index(512, 1024, 512))
    means_before = {k: v.clone() for k, v in bank.means.items()}
    norms = compensate_drift(bank, lifted, student_feats, labels, [0, 1])
    for cls in (0, 1):
        assert torch.allclose(bank.means[cls][:512], means_before[cls][:512], atol=1e-6)
        assert norms[cls] > 0
