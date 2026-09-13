"""Evaluate FARMerge pair predictions from measured JSONL records."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from farmerge.metrics import (
    bootstrap_interference_drop_metrics,
    bootstrap_interference_metrics,
    family_disjoint_metrics,
    interference_drop_metrics,
    interference_metrics,
    validate_family_disjoint_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL records with prediction and target")
    parser.add_argument("--output", default="interference_metrics.json")
    parser.add_argument("--prediction_field", default="prediction")
    parser.add_argument("--target_field", default="target")
    parser.add_argument("--harm_threshold", type=float, default=0.25)
    parser.add_argument(
        "--target_kind", choices=("nonadditivity", "drop_points"), default="nonadditivity"
    )
    parser.add_argument("--calibration_slope", type=float, default=None)
    parser.add_argument("--calibration_intercept", type=float, default=None)
    parser.add_argument("--calibration_bins", type=int, default=10)
    parser.add_argument("--bootstrap_samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require_family_disjoint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.input)
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"empty interaction file: {source}")
    normalized = []
    for record in records:
        row = dict(record)
        row["prediction"] = float(record[args.prediction_field])
        row["target"] = float(record[args.target_field])
        normalized.append(row)
    if args.require_family_disjoint:
        validate_family_disjoint_records(normalized)

    predictions = [row["prediction"] for row in normalized]
    targets = [row["target"] for row in normalized]
    if args.target_kind == "drop_points":
        if args.calibration_slope is None or args.calibration_intercept is None:
            raise ValueError("drop_points requires fixed calibration slope and intercept")
        metrics = interference_drop_metrics(
            predictions,
            targets,
            calibration_slope=args.calibration_slope,
            calibration_intercept=args.calibration_intercept,
            harm_threshold_points=args.harm_threshold,
            calibration_bins=args.calibration_bins,
        )
    else:
        metrics = interference_metrics(
            predictions,
            targets,
            harm_threshold=args.harm_threshold,
            calibration_bins=args.calibration_bins,
        )
    report = {
        "input": str(source),
        "harm_threshold": args.harm_threshold,
        "calibration_bins": args.calibration_bins,
        "target_kind": args.target_kind,
        "metrics": metrics,
    }
    if args.target_kind == "drop_points":
        report["fixed_calibration"] = {
            "slope": args.calibration_slope,
            "intercept": args.calibration_intercept,
        }
    if args.target_kind == "nonadditivity":
        report["pair_bootstrap"] = bootstrap_interference_metrics(
            predictions,
            targets,
            harm_threshold=args.harm_threshold,
            calibration_bins=args.calibration_bins,
            samples=args.bootstrap_samples,
            seed=args.seed,
        )
    else:
        report["pair_bootstrap"] = bootstrap_interference_drop_metrics(
            predictions,
            targets,
            calibration_slope=args.calibration_slope,
            calibration_intercept=args.calibration_intercept,
            harm_threshold_points=args.harm_threshold,
            calibration_bins=args.calibration_bins,
            samples=args.bootstrap_samples,
            seed=args.seed,
        )
    if args.require_family_disjoint:
        if args.target_kind == "nonadditivity":
            report["held_out_families"] = family_disjoint_metrics(
                normalized,
                harm_threshold=args.harm_threshold,
                calibration_bins=args.calibration_bins,
            )
        else:
            folds = defaultdict(list)
            for row in normalized:
                folds[str(row["held_out_family"])].append(row)
            report["held_out_families"] = {
                family: interference_drop_metrics(
                    [row["prediction"] for row in rows],
                    [row["target"] for row in rows],
                    calibration_slope=args.calibration_slope,
                    calibration_intercept=args.calibration_intercept,
                    harm_threshold_points=args.harm_threshold,
                    calibration_bins=args.calibration_bins,
                )
                for family, rows in sorted(folds.items())
            }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Interference audit: {destination}")


if __name__ == "__main__":
    main()
