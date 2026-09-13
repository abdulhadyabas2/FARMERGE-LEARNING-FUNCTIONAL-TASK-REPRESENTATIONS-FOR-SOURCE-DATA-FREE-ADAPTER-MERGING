"""Aggregate real FARMerge evaluation runs into an auditable CSV.

This script never synthesizes scores or adds random noise. Every output row is
traceable to an ``evaluate.py`` JSON file and a single-task-oracle JSON file.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run_manifest",
        required=True,
        help="JSONL rows: model_family, method, seed, evaluation_file, oracle_file",
    )
    parser.add_argument("--output", default="data/results.csv")
    return parser.parse_args()


def jsonl(path: Path) -> list[Mapping[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"empty run manifest: {path}")
    return records


def resolve(parent: Path, value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else parent / path


def task_scores(path: Path) -> Mapping[str, Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError(f"evaluation file has no task scores: {path}")
    for task, record in tasks.items():
        if not isinstance(record, Mapping) or "score" not in record:
            raise ValueError(f"task {task!r} lacks a score in {path}")
    return tasks


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.run_manifest)
    rows = []
    for index, run in enumerate(jsonl(manifest_path)):
        required = {"model_family", "method", "seed", "evaluation_file", "oracle_file"}
        missing = sorted(required - set(run))
        if missing:
            raise ValueError(f"manifest row {index} lacks: {missing}")
        evaluation_path = resolve(manifest_path.parent, run["evaluation_file"])
        oracle_path = resolve(manifest_path.parent, run["oracle_file"])
        measured = task_scores(evaluation_path)
        oracle = task_scores(oracle_path)
        if set(measured) != set(oracle):
            raise ValueError(
                f"task mismatch between {evaluation_path} and {oracle_path}: "
                f"measured-only={sorted(set(measured)-set(oracle))}, "
                f"oracle-only={sorted(set(oracle)-set(measured))}"
            )
        for task in sorted(measured):
            measured_score = float(measured[task]["score"])
            oracle_score = float(oracle[task]["score"])
            if oracle_score <= 0:
                raise ValueError(f"oracle score for {task} must be positive")
            metric = str(measured[task].get("metric", ""))
            oracle_metric = str(oracle[task].get("metric", metric))
            if metric != oracle_metric:
                raise ValueError(f"metric mismatch for {task}: {metric!r} vs {oracle_metric!r}")
            rows.append(
                {
                    "model_family": str(run["model_family"]),
                    "method": str(run["method"]),
                    "seed": int(run["seed"]),
                    "task": task,
                    "metric": metric,
                    "raw_score": measured_score,
                    "oracle_score": oracle_score,
                    "retention": 100.0 * measured_score / oracle_score,
                    "sample_count": int(measured[task].get("sample_count", 0)),
                    "evaluation_file": str(evaluation_path),
                    "oracle_file": str(oracle_path),
                }
            )

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_family"]), str(row["method"]))].append(
            float(row["retention"])
        )
    for (family, method), values in sorted(grouped.items()):
        print(
            f"{family} | {method}: retention={mean(values):.4f}% "
            f"(row sd={pstdev(values):.4f}, n={len(values)})"
        )
    print(f"Auditable results CSV: {destination}")


if __name__ == "__main__":
    main()
