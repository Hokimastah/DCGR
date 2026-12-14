"""Choose a logit-adjustment tau on validation logits and report the effect.

Usage::

    python scripts/calibrate_logit_adjustment.py \
        --runs results/R4/retinamnist_3-2/order_*/seed_1993/logits \
        --num-classes 5 --out calibration_R4.json

Each ``--runs`` entry is a directory written by
``ADAILTrainer.save_logit_records`` that holds ``task_<t>_test.npz`` and
``task_<t>_val.npz`` for every task. One tau is chosen for all the runs given
(e.g. the three class orders of one configuration), on validation only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adail.calibration import (  # noqa: E402
    DEFAULT_TAU_GRID,
    calibrated_steps,
    select_tau,
    summarize_steps,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", required=True, help="logit directories, one per run")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--taus", nargs="+", type=float, default=list(DEFAULT_TAU_GRID))
    parser.add_argument("--tie", type=float, default=0.5, help="tie tolerance, BA points")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report")
    args = parser.parse_args()

    tau, rows = select_tau(args.runs, args.num_classes, args.taus, split="val", tie_tolerance=args.tie)
    print("validation, mean over runs")
    print(f"{'tau':>6} {'BA avg':>8} {'BA final':>9} {'F1 final':>9}")
    for row in rows:
        mark = "  <- chosen" if row["tau"] == tau else ""
        print(
            f"{row['tau']:>6.2f} {row['avg_balanced_accuracy']:>8.2f} "
            f"{row['final_balanced_accuracy']:>9.2f} {row['final_macro_f1']:>9.2f}{mark}"
        )

    report = {"chosen_tau": tau, "validation": rows, "test": {}}
    for label, value in (("tau_0", 0.0), ("chosen", tau)):
        per_run = [summarize_steps(calibrated_steps(d, value, args.num_classes), "test") for d in args.runs]
        report["test"][label] = per_run
        mean_ba = sum(r["avg_balanced_accuracy"] for r in per_run) / len(per_run)
        print(f"test {label} (tau={value:g}): BA avg {mean_ba:.2f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
