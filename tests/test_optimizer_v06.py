import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from adail import ADAILConfig, ADAILNet, ADAILTrainer, OptimConfig
from adail.data import ClassIncrementalScenario


class TinyBackbone(nn.Module):
    def __init__(self, feature_dim=8):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(12, feature_dim), nn.ReLU())

    def forward(self, images):
        return self.net(images)


def make_dataset():
    generator = torch.Generator().manual_seed(7)
    images, labels = [], []
    for class_id in range(3):
        images.append(torch.randn(6, 3, 2, 2, generator=generator) + class_id)
        labels.append(torch.full((6,), class_id, dtype=torch.long))
    return TensorDataset(torch.cat(images), torch.cat(labels))


def build(**optim):
    config = ADAILConfig(
        num_classes=3,
        feature_dim=8,
        memory_size=6,
        memory_budget="per_seen_class",
        dynamic_expansion=False,
        alternating_objectives=False,
        save_logits=True,
        optimizer=OptimConfig(**optim),
    )
    model = ADAILNet.from_config(config, backbone=TinyBackbone(), pretrained_backbone=False)
    return ADAILTrainer(model, config), config


def test_default_is_single_group_constant_lr():
    trainer, _ = build()
    groups = trainer.parameter_groups()
    assert len(groups) == 1 and groups[0]["lr"] == 0.01
    optimizer = trainer.build_optimizer()
    assert trainer.build_scheduler(optimizer, 0) is None


def test_groups_cover_every_trainable_parameter_once():
    trainer, _ = build(head_lr=0.1, backbone_lr=0.01)
    groups = trainer.parameter_groups()
    by_name = {group["name"]: group for group in groups}
    assert by_name["head"]["lr"] == 0.1 and by_name["backbone"]["lr"] == 0.01
    grouped = [id(p) for group in groups for p in group["params"]]
    trainable = [id(p) for p in trainer.model.parameters() if p.requires_grad]
    assert sorted(grouped) == sorted(trainable)
    assert len(grouped) == len(set(grouped))
    head_ids = {id(p) for p in by_name["head"]["params"]}
    assert all(id(p) in head_ids for p in trainer.model.classifier.parameters())
    assert all(id(p) not in head_ids for p in trainer.model.backbone.parameters())


def test_scheduler_decays_at_milestones():
    trainer, _ = build(head_lr=0.1, backbone_lr=0.01, base_milestones=[2], incremental_milestones=[1])
    optimizer = trainer.build_optimizer()
    scheduler = trainer.build_scheduler(optimizer, 0)
    lrs = []
    for _ in range(3):
        lrs.append([group["lr"] for group in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
    assert lrs[0] == pytest.approx([0.01, 0.1])
    assert lrs[2] == pytest.approx([0.001, 0.01])
    assert trainer.build_scheduler(trainer.build_optimizer(), 1).milestones == {1: 1}


def test_invalid_optimizer_options_are_refused():
    with pytest.raises(ValueError):
        OptimConfig(base_milestones=[5, 3])
    with pytest.raises(ValueError):
        OptimConfig(grad_clip_value=0)
    with pytest.raises(ValueError):
        OptimConfig(head_lr=-1)


def test_gradient_clamp():
    trainer, _ = build(grad_clip_value=0.5)
    for parameter in trainer.model.parameters():
        parameter.grad = torch.full_like(parameter, 3.0)
    trainer._clip_gradients()
    assert all(float(p.grad.abs().max()) <= 0.5 for p in trainer.model.parameters())


def test_fit_logs_lr_and_saves_logits(tmp_path):
    trainer, _ = build(head_lr=0.1, backbone_lr=0.01, base_milestones=[1], incremental_milestones=[1],
                       grad_clip_value=5.0)
    dataset = make_dataset()
    history = trainer.fit_scenario(
        dataset, dataset, ClassIncrementalScenario.from_string(3, "2-1"),
        epochs_per_task=2, batch_size=4, num_workers=0,
    )
    logs = history["task_results"][0]["epoch_logs"]
    assert logs[0]["lr"] == pytest.approx({"backbone": 0.01, "head": 0.1})
    assert logs[1]["lr"] == pytest.approx({"backbone": 0.001, "head": 0.01})

    assert [(r["task_index"], r["split"]) for r in trainer.logit_records] == [(0, "test"), (1, "test")]
    paths = trainer.save_logit_records(tmp_path / "logits")
    data = np.load(paths[1])
    assert data["logits"].shape == (18, 3)
    assert data["new_classes"].tolist() == [2]
    # Task 1 trains on the 6 images of class 2 plus the 4 exemplars kept for classes 0 and 1.
    counts = data["train_counts"].tolist()
    assert counts[2] == 6 and counts[0] + counts[1] == 4

    # The saved logits reproduce the stored confusion matrix.
    from adail.calibration import confusion_from_logits

    matrix = confusion_from_logits(data["logits"], data["labels"], data["seen_classes"], 3)
    assert matrix.tolist() == history["task_results"][1]["metrics"]["confusion_matrix"]


def test_default_config_does_not_record_logits():
    config = ADAILConfig(num_classes=3, feature_dim=8, memory_size=6, dynamic_expansion=False)
    model = ADAILNet.from_config(config, backbone=TinyBackbone(), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    dataset = make_dataset()
    trainer.fit_scenario(dataset, dataset, ClassIncrementalScenario.from_string(3, "2-1"),
                         epochs_per_task=1, batch_size=4, num_workers=0)
    assert trainer.logit_records == []
