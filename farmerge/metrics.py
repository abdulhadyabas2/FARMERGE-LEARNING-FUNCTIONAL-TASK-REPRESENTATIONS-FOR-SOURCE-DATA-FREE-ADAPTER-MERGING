"""Auditable metrics for pairwise interference prediction.

The manuscript's correlation plot is useful but incomplete.  This module adds
regression error, ranking quality for harmful-pair detection, calibration, and
bootstrap confidence intervals without depending on scikit-learn.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Mapping, Sequence

import numpy as np


def _as_vector(values: Sequence[float], name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError(f"{name} must be a one-dimensional sequence with at least two values")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} contains non-finite values")
    return vector


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    return float(np.dot(first_centered, second_centered) / denominator) if denominator else float("nan")


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = _average_ranks(scores)
    positive_rank_sum = ranks[labels].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order].astype(np.float64)
    precision = np.cumsum(sorted_labels) / np.arange(1, labels.size + 1)
    return float((precision * sorted_labels).sum() / positives)


def calibration_error(
    predictions: Sequence[float],
    targets: Sequence[float],
    bins: int = 10,
) -> float:
    """Equal-width expected calibration error for bounded continuous targets."""

    predicted = _as_vector(predictions, "predictions")
    observed = _as_vector(targets, "targets")
    if predicted.shape != observed.shape:
        raise ValueError("predictions and targets must have identical lengths")
    if bins <= 0:
        raise ValueError("bins must be positive")
    if np.any((predicted < 0) | (predicted > 1) | (observed < 0) | (observed > 1)):
        raise ValueError("calibration requires predictions and targets in [0,1]")
    indices = np.minimum((predicted * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = indices == index
        if mask.any():
            error += float(mask.mean()) * abs(float(predicted[mask].mean() - observed[mask].mean()))
    return error


def interference_metrics(
    predictions: Sequence[float],
    targets: Sequence[float],
    harm_threshold: float = 0.25,
    calibration_bins: int = 10,
) -> Dict[str, float]:
    """Compute regression, ranking, and calibration diagnostics.

    ``predictions`` and ``targets`` are bounded non-additivity values.  AUROC
    and AUPRC treat targets at or above ``harm_threshold`` as harmful pairs.
    ECE is continuous calibration error between predicted and observed
    non-additivity, not a post-hoc fitted probability.
    """

    predicted = _as_vector(predictions, "predictions")
    observed = _as_vector(targets, "targets")
    if predicted.shape != observed.shape:
        raise ValueError("predictions and targets must have identical lengths")
    if not 0 <= harm_threshold <= 1:
        raise ValueError("harm_threshold must be in [0,1]")
    residual = predicted - observed
    labels = observed >= harm_threshold
    return {
        "count": float(predicted.size),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "pearson_r": _pearson(predicted, observed),
        "spearman_rho": _pearson(_average_ranks(predicted), _average_ranks(observed)),
        "auroc": _auroc(predicted, labels),
        "auprc": _average_precision(predicted, labels),
        "ece": calibration_error(predicted, observed, bins=calibration_bins),
        "harm_prevalence": float(labels.mean()),
    }


def interference_drop_metrics(
    predictions: Sequence[float],
    drop_points: Sequence[float],
    calibration_slope: float,
    calibration_intercept: float,
    harm_threshold_points: float = 5.0,
    calibration_bins: int = 10,
) -> Dict[str, float]:
    """Evaluate non-additivity scores against empirical performance drops.

    The supplied linear calibration must be fixed on validation data before a
    held-out test fold.  Passing coefficients fit on the same rows is allowed
    only for an explicitly labelled in-family diagnostic.
    """

    predicted = _as_vector(predictions, "predictions")
    observed = _as_vector(drop_points, "drop_points")
    if predicted.shape != observed.shape:
        raise ValueError("predictions and drop_points must have identical lengths")
    if calibration_bins <= 0 or harm_threshold_points < 0:
        raise ValueError("calibration bins must be positive and harm threshold non-negative")
    predicted_drop = calibration_slope * predicted + calibration_intercept
    labels = observed >= harm_threshold_points
    residual = predicted_drop - observed
    indices = np.minimum(np.maximum((predicted * calibration_bins).astype(int), 0), calibration_bins - 1)
    calibration = 0.0
    for index in range(calibration_bins):
        mask = indices == index
        if mask.any():
            calibration += float(mask.mean()) * abs(
                float(predicted_drop[mask].mean() - observed[mask].mean())
            )
    return {
        "count": float(predicted.size),
        "mae_points": float(np.mean(np.abs(residual))),
        "rmse_points": float(np.sqrt(np.mean(residual**2))),
        "pearson_r": _pearson(predicted, observed),
        "spearman_rho": _pearson(_average_ranks(predicted), _average_ranks(observed)),
        "auroc": _auroc(predicted, labels),
        "auprc": _average_precision(predicted, labels),
        "calibration_error_points": calibration,
        "harm_prevalence": float(labels.mean()),
    }


def bootstrap_interference_drop_metrics(
    predictions: Sequence[float],
    drop_points: Sequence[float],
    calibration_slope: float,
    calibration_intercept: float,
    harm_threshold_points: float = 5.0,
    calibration_bins: int = 10,
    samples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Pair-bootstrap intervals for fixed-calibration performance-drop metrics."""

    predicted = _as_vector(predictions, "predictions")
    observed = _as_vector(drop_points, "drop_points")
    if predicted.shape != observed.shape:
        raise ValueError("predictions and drop_points must have identical lengths")
    if samples <= 0 or not 0 < confidence < 1:
        raise ValueError("samples must be positive and confidence must lie in (0,1)")
    estimate = interference_drop_metrics(
        predicted,
        observed,
        calibration_slope,
        calibration_intercept,
        harm_threshold_points,
        calibration_bins,
    )
    draws: Dict[str, list[float]] = defaultdict(list)
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        indices = rng.integers(0, predicted.size, size=predicted.size)
        values = interference_drop_metrics(
            predicted[indices],
            observed[indices],
            calibration_slope,
            calibration_intercept,
            harm_threshold_points,
            calibration_bins,
        )
        for name, value in values.items():
            if name != "count" and np.isfinite(value):
                draws[name].append(float(value))
    tail = (1.0 - confidence) / 2.0
    return {
        name: {
            "estimate": float(value),
            "ci_low": float(np.quantile(draws[name], tail)) if draws[name] else float("nan"),
            "ci_high": float(np.quantile(draws[name], 1.0 - tail)) if draws[name] else float("nan"),
        }
        for name, value in estimate.items()
        if name != "count"
    }


def bootstrap_interference_metrics(
    predictions: Sequence[float],
    targets: Sequence[float],
    harm_threshold: float = 0.25,
    calibration_bins: int = 10,
    samples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Return pair-bootstrap confidence intervals for every finite metric."""

    predicted = _as_vector(predictions, "predictions")
    observed = _as_vector(targets, "targets")
    if predicted.shape != observed.shape:
        raise ValueError("predictions and targets must have identical lengths")
    if samples <= 0 or not 0 < confidence < 1:
        raise ValueError("samples must be positive and confidence must lie in (0,1)")
    estimate = interference_metrics(
        predicted, observed, harm_threshold=harm_threshold, calibration_bins=calibration_bins
    )
    draws: Dict[str, list[float]] = defaultdict(list)
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        indices = rng.integers(0, predicted.size, size=predicted.size)
        values = interference_metrics(
            predicted[indices],
            observed[indices],
            harm_threshold=harm_threshold,
            calibration_bins=calibration_bins,
        )
        for name, value in values.items():
            if name != "count" and np.isfinite(value):
                draws[name].append(float(value))
    tail = (1.0 - confidence) / 2.0
    result: Dict[str, Dict[str, float]] = {}
    for name, value in estimate.items():
        if name == "count":
            continue
        distribution = np.asarray(draws[name], dtype=np.float64)
        result[name] = {
            "estimate": float(value),
            "ci_low": float(np.quantile(distribution, tail)) if distribution.size else float("nan"),
            "ci_high": float(np.quantile(distribution, 1.0 - tail)) if distribution.size else float("nan"),
        }
    return result


def validate_family_disjoint_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Reject evaluation rows that leak a held-out family into training.

    Every row must name ``family``, ``held_out_family``, and ``train_families``.
    This makes leave-one-model-family-out claims machine-checkable instead of
    relying on a filename or prose convention.
    """

    if not records:
        raise ValueError("at least one family-disjoint record is required")
    for index, record in enumerate(records):
        family = str(record.get("family", ""))
        held_out = str(record.get("held_out_family", ""))
        train_families = {str(value) for value in record.get("train_families", [])}
        if not family or not held_out or not train_families:
            raise ValueError(f"record {index} lacks family-disjoint split metadata")
        if family != held_out:
            raise ValueError(f"record {index} is not from its declared held-out family")
        if held_out in train_families:
            raise ValueError(f"record {index} leaks held-out family {held_out!r} into training")


def family_disjoint_metrics(
    records: Sequence[Mapping[str, Any]],
    harm_threshold: float = 0.25,
    calibration_bins: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Compute one metric block per machine-validated held-out family."""

    validate_family_disjoint_records(records)
    grouped: Dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["held_out_family"])].append(record)
    return {
        family: interference_metrics(
            [float(row["prediction"]) for row in rows],
            [float(row["target"]) for row in rows],
            harm_threshold=harm_threshold,
            calibration_bins=calibration_bins,
        )
        for family, rows in sorted(grouped.items())
    }
