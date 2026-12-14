import json

import numpy as np
import pytest

from adail.calibration import (
    adjust_logits,
    balanced_accuracy,
    calibrated_steps,
    confusion_from_logits,
    log_prior,
    macro_f1,
    select_tau,
)


def _write_task(directory, task, split, logits, labels, seen, new, counts):
    np.savez_compressed(
        directory / f"task_{task}_{split}.npz",
        logits=np.asarray(logits, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        seen_classes=np.asarray(seen, dtype=np.int64),
        new_classes=np.asarray(new, dtype=np.int64),
        train_counts=np.asarray(counts, dtype=np.int64),
    )


def _biased_run(directory, seed=0):
    """Two tasks; in task 1 the new class 2 gets a logit bonus equal to its log prior."""

    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    masked = np.finfo(np.float32).min / 2
    for split in ("val", "test"):
        labels = np.repeat([0, 1], 20)
        logits = rng.normal(0, 0.3, (40, 3))
        logits[np.arange(40), labels] += 1.0
        logits[:, 2] = masked
        _write_task(directory, 0, split, logits, labels, [0, 1], [0, 1], [100, 100, 0])

        labels = np.repeat([0, 1, 2], 20)
        counts = np.array([20, 20, 400])
        prior = np.log(counts / counts.sum())
        logits = rng.normal(0, 0.3, (60, 3))
        logits[np.arange(60), labels] += 1.0
        logits = logits + prior  # the bias logit adjustment should remove
        _write_task(directory, 1, split, logits, labels, [0, 1, 2], [2], counts)
    return directory


def test_tau_zero_is_identity():
    logits = np.array([[1.0, 2.0, -5.0]])
    out = adjust_logits(logits, np.array([10, 30, 0]), [0, 1], 0.0)
    assert np.array_equal(out, logits)


def test_log_prior_ignores_unseen_and_rejects_empty_seen_class():
    prior = log_prior(np.array([10, 30, 0]), [0, 1])
    assert prior[2] == 0
    assert np.isclose(np.exp(prior[:2]).sum(), 1.0)
    with pytest.raises(ValueError):
        log_prior(np.array([10, 0, 5]), [0, 1])


def test_confusion_uses_seen_classes_only():
    logits = np.array([[0.0, 1.0, 99.0], [2.0, 1.0, 99.0]])
    matrix = confusion_from_logits(logits, np.array([1, 0]), [0, 1], 3)
    assert matrix.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]


def test_metrics_from_confusion():
    matrix = np.array([[8, 2, 0], [4, 6, 0], [0, 0, 0]])
    assert balanced_accuracy(matrix, [0, 1]) == pytest.approx(70.0)
    precision = np.array([8 / 12, 6 / 8])
    recall = np.array([0.8, 0.6])
    f1 = 2 * precision * recall / (precision + recall)
    assert macro_f1(matrix, [0, 1]) == pytest.approx(100 * f1.mean())


def test_adjustment_removes_new_class_bias(tmp_path):
    run = _biased_run(tmp_path / "run")
    raw = calibrated_steps(run, 0.0, 3)
    fixed = calibrated_steps(run, 1.0, 3)
    raw_new = np.asarray(raw[1]["confusion_matrix"]["test"])[:, 2].sum()
    fixed_new = np.asarray(fixed[1]["confusion_matrix"]["test"])[:, 2].sum()
    assert raw_new > 30  # biased: most predictions go to class 2
    assert fixed_new < raw_new
    assert balanced_accuracy(fixed[1]["confusion_matrix"]["test"], [0, 1, 2]) > balanced_accuracy(
        raw[1]["confusion_matrix"]["test"], [0, 1, 2]
    )
    # Steps keep the format run_metrics expects.
    assert set(fixed[0]) == {"confusion_matrix", "seen_classes", "new_classes"}
    assert set(fixed[0]["confusion_matrix"]) == {"test", "val"}
    json.dumps(fixed)


def test_select_tau_prefers_correction_and_reports_every_tau(tmp_path):
    runs = [_biased_run(tmp_path / f"run{i}", seed=i) for i in range(3)]
    tau, rows = select_tau(runs, 3, tau_grid=(0.0, 0.5, 1.0), split="val")
    assert tau > 0
    assert [row["tau"] for row in rows] == [0.0, 0.5, 1.0]
    assert all(row["runs"] == 3 for row in rows)


def test_missing_task_is_refused(tmp_path):
    run = _biased_run(tmp_path / "run")
    (run / "task_0_val.npz").unlink()
    (run / "task_0_test.npz").unlink()
    with pytest.raises(ValueError):
        calibrated_steps(run, 0.5, 3)
