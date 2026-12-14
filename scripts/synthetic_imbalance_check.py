"""Synthetic long-tail CIL sanity check: ADAIL 0.6 defaults vs DCGR ablations.

This is NOT evidence about HAM10000 or RetinaMNIST. It only checks, on a
small CPU-sized problem with a HAM-like long tail, that each DCGR component
moves balanced accuracy and old->new confusion in the expected direction.

    python scripts/synthetic_imbalance_check.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from torch import nn
from torch.utils.data import Dataset

from adail import ADAILConfig, ADAILNet, ADAILTrainer
from adail.data import ClassIncrementalScenario

# HAM10000-like long tail (NV-like class 0 dominates), 7 classes.
TRAIN_COUNTS = [800, 90, 70, 40, 110, 30, 35]
TEST_FRACTION = 0.25
MEAN_SCALE = 0.25


class SyntheticImages(Dataset):
    def __init__(self, counts, means, noise, seed):
        gen = torch.Generator().manual_seed(seed)
        xs, ys = [], []
        for cls, n in enumerate(counts):
            xs.append(means[cls] + noise * torch.randn(n, *means.shape[1:], generator=gen))
            ys += [cls] * n
        self.images = torch.cat(xs)
        self.targets = ys

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.images[i], self.targets[i]


class SmallNet(nn.Module):
    def __init__(self, feature_dim=64):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, feature_dim), nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


ARMS = {
    "v0.6 default": {},
    "A1 equal memory + plain CE": dict(
        memory_quota_mode="equal",
        memory_selection="herding",
        class_weight_counts="effective",
        use_class_balanced_focal=False,
        logit_adjust_tau=0.0,
    ),
    "A2 A1 + Gaussian recalibration": dict(
        memory_quota_mode="equal",
        memory_selection="herding",
        class_weight_counts="effective",
        use_class_balanced_focal=False,
        logit_adjust_tau=0.0,
        gaussian_bank=True,
        recalibrate_classifier=True,
    ),
    "A3 DCGR (A2 + drift compensation)": dict(
        memory_quota_mode="equal",
        memory_selection="herding",
        class_weight_counts="effective",
        use_class_balanced_focal=False,
        logit_adjust_tau=0.0,
        gaussian_bank=True,
        recalibrate_classifier=True,
        drift_compensation="exemplar",
        report_all_heads=True,
    ),
}


def run(arm: dict, seed: int, order: list[int], epochs: int) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(100 + seed)
    means = torch.randn(7, 3, 8, 8, generator=gen) * MEAN_SCALE
    train = SyntheticImages(TRAIN_COUNTS, means, 1.0, seed)
    test = SyntheticImages([max(8, int(c * TEST_FRACTION)) for c in TRAIN_COUNTS], means, 1.0, 1000 + seed)
    config = ADAILConfig(
        num_classes=7,
        feature_dim=64,
        memory_size=70,
        dynamic_expansion=False,
        sampler_seed=seed,
        **arm,
    )
    model = ADAILNet.from_config(config, backbone=SmallNet(64), pretrained_backbone=False)
    trainer = ADAILTrainer(model, config)
    scenario = ClassIncrementalScenario.from_string(7, "3-1", class_order=order)
    history = trainer.fit_scenario(
        train, test, scenario, epochs_per_task=epochs, batch_size=32, train_eval_dataset=train
    )
    last = history["task_results"][-1]["metrics"]
    out = {
        "final_accuracy": last["seen_accuracy"],
        "final_balanced_accuracy": last["seen_balanced_accuracy"],
        "avg_old_to_new": history["average_old_to_new_confusion"],
    }
    for head in ("ncm", "mahalanobis"):
        key = f"head_{head}_balanced_accuracy"
        if key in last:
            out[f"final_BA_{head}"] = last[key]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    orders = [[0, 1, 2, 3, 4, 5, 6], [3, 5, 1, 0, 2, 6, 4], [6, 4, 2, 5, 3, 1, 0]]
    import contextlib
    import io

    summary = {}
    for name, arm in ARMS.items():
        rows = []
        for seed in args.seeds:
            with contextlib.redirect_stdout(io.StringIO()):
                rows.append(run(arm, seed, orders[seed % len(orders)], args.epochs))
        keys = rows[0].keys()
        summary[name] = {
            k: (round(100 * statistics.mean(r[k] for r in rows), 1),
                round(100 * statistics.pstdev([r[k] for r in rows]), 1))
            for k in keys
        }
        print(name, json.dumps(summary[name]), flush=True)


if __name__ == "__main__":
    main()
