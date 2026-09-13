"""Ground-truth interaction targets for FARMerge meta-training.

Unlike the former placeholder, this module never fabricates a joint signature
from two individual signatures. Non-additivity requires activations measured
from the actual pair-merged adapter.
"""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple

import torch


def signed_relative_retention(
    merged_score_i: torch.Tensor,
    oracle_score_i: torch.Tensor,
    merged_score_j: torch.Tensor,
    oracle_score_j: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compute Eq. 7's symmetric signed relative-retention target."""

    change_i = (merged_score_i - oracle_score_i) / (oracle_score_i.abs() + epsilon)
    change_j = (merged_score_j - oracle_score_j) / (oracle_score_j.abs() + epsilon)
    return (0.5 * (change_i + change_j)).clamp(-1.0, 1.0)


def normalized_nonadditivity(
    delta_h_i: torch.Tensor,
    delta_h_j: torch.Tensor,
    delta_h_ij: torch.Tensor,
    epsilon: float = 1e-8,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute the bounded activation non-additivity target from Eq. 8.

    The first dimensions normally represent layers and probes. Any remaining
    dimensions (tokens and/or hidden width) are treated as feature dimensions.
    For token-averaged signatures this is typically ``[L,N,d]``.
    """

    if delta_h_i.shape != delta_h_j.shape or delta_h_i.shape != delta_h_ij.shape:
        raise ValueError("all activation tensors must have identical shapes")
    if delta_h_i.ndim < 2:
        raise ValueError("activation tensors must include sample and feature dimensions")

    additive_baseline = 0.5 * (delta_h_i + delta_h_j)
    feature_dims = tuple(range(2, delta_h_i.ndim)) if delta_h_i.ndim > 2 else (-1,)
    numerator = (delta_h_ij - additive_baseline).pow(2).sum(dim=feature_dims)
    denominator = 2.0 * (
        delta_h_ij.pow(2).sum(dim=feature_dims)
        + additive_baseline.pow(2).sum(dim=feature_dims)
    )
    values = numerator / (denominator + epsilon)
    values = values.clamp(0.0, 1.0)
    if reduction == "none":
        return values
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    raise ValueError("reduction must be one of: none, mean, sum")


class FunctionalInterferenceEstimator:
    """Build an empirical interaction matrix from measured pair signatures."""

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = epsilon

    def compute_layer_interference(
        self,
        delta_h_i: torch.Tensor,
        delta_h_j: torch.Tensor,
        delta_h_ij: torch.Tensor,
    ) -> torch.Tensor:
        return normalized_nonadditivity(
            delta_h_i,
            delta_h_j,
            delta_h_ij,
            epsilon=self.epsilon,
            reduction="mean",
        )

    def compute_interference_matrix(
        self,
        signatures: Sequence[torch.Tensor],
        pair_signatures: Mapping[Tuple[int, int], torch.Tensor],
    ) -> torch.Tensor:
        """Return ``K x K`` scores using real pair-merged signatures.

        ``pair_signatures[(i,j)]`` must contain the residual activation measured
        with the actual temporary merge ``0.5 * (adapter_i + adapter_j)``.
        Missing pairs are rejected instead of being approximated.
        """

        tasks = len(signatures)
        if tasks == 0:
            raise ValueError("at least one signature is required")
        matrix = signatures[0].new_zeros((tasks, tasks), dtype=torch.float32)
        for i in range(tasks):
            for j in range(i + 1, tasks):
                pair = (i, j) if (i, j) in pair_signatures else (j, i)
                if pair not in pair_signatures:
                    raise KeyError(f"missing measured pair signature for ({i}, {j})")
                value = self.compute_layer_interference(
                    signatures[i], signatures[j], pair_signatures[pair]
                ).float()
                matrix[i, j] = value
                matrix[j, i] = value
        return matrix
