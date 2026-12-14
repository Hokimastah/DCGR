"""Post-hoc calibration of saved logits (NumPy only, no training).

Class-incremental learners trained on current data plus a small exemplar
memory see far more images of the newest classes than of the old ones. Their
logits then carry that training prior, and the newest classes are predicted
too often. Logit adjustment (Menon et al., ICLR 2021) removes the prior after
training::

    z'_c = z_c - tau * log(pi_c)

where ``pi_c`` is the share of class ``c`` among the training samples of the
task (current data plus exemplars) and ``tau`` is chosen on validation data.
``tau = 0`` leaves the predictions unchanged.

The functions here read the ``task_<t>_<split>.npz`` files written by
``ADAILTrainer.save_logit_records`` and rebuild confusion matrices with the
original class ids on both axes, so the calibrated runs can be scored by the
same metric code as every other run.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TAU_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def log_prior(train_counts: np.ndarray, seen_classes: Iterable[int]) -> np.ndarray:
    """``log(pi_c)`` over all classes; unseen classes get 0 (they stay masked).

    A seen class without training samples would have an infinite adjustment,
    which is refused rather than silently clipped.
    """

    counts = np.asarray(train_counts, dtype=np.float64)
    seen = np.asarray(sorted(int(c) for c in seen_classes), dtype=np.int64)
    if seen.size == 0:
        raise ValueError("seen_classes is empty")
    if np.any(counts[seen] <= 0):
        missing = seen[counts[seen] <= 0].tolist()
        raise ValueError(f"seen classes without training samples: {missing}")
    result = np.zeros_like(counts)
    result[seen] = np.log(counts[seen] / counts[seen].sum())
    return result


def adjust_logits(
    logits: np.ndarray,
    train_counts: np.ndarray,
    seen_classes: Iterable[int],
    tau: float,
) -> np.ndarray:
    """Return ``logits - tau * log(prior)``; unseen columns are left untouched."""

    if tau < 0:
        raise ValueError("tau must be non-negative")
    logits = np.asarray(logits, dtype=np.float64)
    if tau == 0:
        return logits.copy()
    return logits - float(tau) * log_prior(train_counts, seen_classes)[None, :]


def confusion_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
    seen_classes: Iterable[int],
    num_classes: int,
) -> np.ndarray:
    """Confusion matrix (rows = truth, columns = prediction) over original ids.

    Predictions are restricted to the seen classes, whatever the logits of the
    unseen ones, so masking mistakes cannot leak into the matrix.
    """

    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    seen = np.asarray(sorted(int(c) for c in seen_classes), dtype=np.int64)
    if logits.ndim != 2 or logits.shape[0] != labels.shape[0]:
        raise ValueError("logits must be [n, num_classes] and match labels")
    if not np.isin(labels, seen).all():
        raise ValueError("labels outside the seen classes")
    predictions = seen[np.argmax(logits[:, seen], axis=1)]
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def load_logit_file(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as data:
        return {key: data[key] for key in data.files}


def find_logit_files(directory: str | Path) -> dict[tuple[int, str], Path]:
    """Map ``(task_index, split)`` to the npz file in ``directory``."""

    found: dict[tuple[int, str], Path] = {}
    for path in sorted(Path(directory).glob("task_*_*.npz")):
        _, task, split = path.stem.split("_", 2)
        found[(int(task), split)] = path
    return found


def prior_counts(
    data: Mapping[str, np.ndarray],
    prior_source: str = "effective",
) -> np.ndarray:
    """Return class counts matching the sampling prior used during training."""

    if prior_source == "effective" and "effective_train_counts" in data:
        return np.asarray(data["effective_train_counts"])
    return np.asarray(data["train_counts"])


def calibrated_steps(
    directory: str | Path,
    tau: float,
    num_classes: int,
    splits: Iterable[str] = ("test", "val"),
    prior_source: str = "effective",
) -> list[dict[str, Any]]:
    """Steps in the comparison notebooks' format, recomputed at ``tau``.

    Every step holds ``new_classes``, ``seen_classes`` and a
    ``confusion_matrix`` dict keyed by split, as ``brail.metrics.run_metrics``
    expects. A split is included only when every task has logits for it.
    """

    files = find_logit_files(directory)
    tasks = sorted({task for task, _ in files})
    if not tasks or tasks != list(range(len(tasks))):
        raise ValueError(f"missing or non-contiguous task logits in {directory}: {tasks}")
    usable = [s for s in splits if all((t, s) in files for t in tasks)]
    if not usable:
        raise ValueError(f"no split has logits for every task in {directory}")
    steps = []
    for task in tasks:
        step: dict[str, Any] = {"confusion_matrix": {}}
        for split in usable:
            data = load_logit_file(files[(task, split)])
            seen = [int(c) for c in data["seen_classes"]]
            counts = prior_counts(data, prior_source=prior_source)
            adjusted = adjust_logits(data["logits"], counts, seen, tau)
            step["confusion_matrix"][split] = confusion_from_logits(
                adjusted, data["labels"], seen, num_classes
            ).tolist()
            step["seen_classes"] = seen
            step["new_classes"] = [int(c) for c in data["new_classes"]]
        steps.append(step)
    return steps


def balanced_accuracy(matrix: np.ndarray, seen_classes: Iterable[int]) -> float:
    """Macro recall over the seen classes, in percent."""

    matrix = np.asarray(matrix, dtype=np.float64)
    seen = sorted(int(c) for c in seen_classes)
    sub = matrix[np.ix_(seen, seen)]
    support = sub.sum(axis=1)
    if np.any(support <= 0):
        raise ValueError("a seen class has no samples")
    return float(100 * np.mean(np.diag(sub) / support))


def macro_f1(matrix: np.ndarray, seen_classes: Iterable[int]) -> float:
    """Macro F1 over the seen classes, in percent (precision 0 when undefined)."""

    matrix = np.asarray(matrix, dtype=np.float64)
    seen = sorted(int(c) for c in seen_classes)
    sub = matrix[np.ix_(seen, seen)]
    tp = np.diag(sub)
    predicted = sub.sum(axis=0)
    support = sub.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(100 * f1.mean())


def summarize_steps(steps: list[dict[str, Any]], split: str) -> dict[str, float]:
    """BA averaged over tasks, final BA and final macro F1 for one split."""

    ba = [balanced_accuracy(s["confusion_matrix"][split], s["seen_classes"]) for s in steps]
    return {
        "avg_balanced_accuracy": float(np.mean(ba)),
        "final_balanced_accuracy": ba[-1],
        "final_macro_f1": macro_f1(steps[-1]["confusion_matrix"][split], steps[-1]["seen_classes"]),
    }


def select_tau(
    run_directories: Iterable[str | Path],
    num_classes: int,
    tau_grid: Iterable[float] = DEFAULT_TAU_GRID,
    split: str = "val",
    tie_tolerance: float = 0.5,
) -> tuple[float, list[dict[str, float]]]:
    """Choose one tau for a set of runs (e.g. three class orders) on ``split``.

    The criterion is the validation BA averaged over tasks, then over runs.
    Values within ``tie_tolerance`` points of the best count as tied; among
    them the highest final macro F1 wins, then the smallest tau (the least
    intervention). Returns the chosen tau and one summary row per tau.
    """

    directories = [Path(d) for d in run_directories]
    if not directories:
        raise ValueError("no run directories")
    rows = []
    for tau in tau_grid:
        per_run = [summarize_steps(calibrated_steps(d, tau, num_classes), split) for d in directories]
        rows.append(
            {
                "tau": float(tau),
                "avg_balanced_accuracy": float(np.mean([r["avg_balanced_accuracy"] for r in per_run])),
                "final_balanced_accuracy": float(
                    np.mean([r["final_balanced_accuracy"] for r in per_run])
                ),
                "final_macro_f1": float(np.mean([r["final_macro_f1"] for r in per_run])),
                "runs": len(per_run),
            }
        )
    best = max(row["avg_balanced_accuracy"] for row in rows)
    tied = [row for row in rows if row["avg_balanced_accuracy"] >= best - tie_tolerance]
    chosen = sorted(tied, key=lambda row: (-row["final_macro_f1"], row["tau"]))[0]
    return chosen["tau"], rows
