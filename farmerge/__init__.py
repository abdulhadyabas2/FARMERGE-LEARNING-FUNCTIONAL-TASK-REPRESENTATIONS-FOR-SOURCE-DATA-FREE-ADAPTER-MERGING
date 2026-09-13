"""FARMerge: functional task representations for LoRA adapter merging.

Public symbols are loaded lazily so lightweight audit utilities do not import
PyTorch, Transformers, or PEFT unless a model-facing API is actually used.
"""

from __future__ import annotations

from importlib import import_module

__version__ = "1.0.0"
__author__ = "Anonymous Authors"

_EXPORTS = {
    "FunctionalProber": ("probing", "FunctionalProber"),
    "FunctionalSetEncoder": ("encoder", "FunctionalSetEncoder"),
    "SymmetricInteractionHeads": ("encoder", "SymmetricInteractionHeads"),
    "ComponentGate": ("encoder", "ComponentGate"),
    "FARMergeConfig": ("encoder", "FARMergeConfig"),
    "FARMergeModel": ("encoder", "FARMergeModel"),
    "FunctionalInterferenceEstimator": (
        "interference",
        "FunctionalInterferenceEstimator",
    ),
    "normalized_nonadditivity": ("interference", "normalized_nonadditivity"),
    "signed_relative_retention": ("interference", "signed_relative_retention"),
    "FARMergeSynthesizer": ("merging", "FARMergeSynthesizer"),
    "FARMergeOutput": ("merging", "FARMergeOutput"),
    "compact_svd_from_lora": ("merging", "compact_svd_from_lora"),
    "compact_truncated_synthesis": ("merging", "compact_truncated_synthesis"),
    "collision_descriptors": ("merging", "collision_descriptors"),
    "functional_contribution_ratio": ("merging", "functional_contribution_ratio"),
    "straight_through_truncated_svd": (
        "merging",
        "straight_through_truncated_svd",
    ),
    "FARMergeMetaTrainer": ("training", "FARMergeMetaTrainer"),
    "GateEpisode": ("training", "GateEpisode"),
    "GateEpisodeBank": ("training", "GateEpisodeBank"),
    "InteractionDataset": ("training", "InteractionDataset"),
    "InteractionTrainingConfig": ("training", "InteractionTrainingConfig"),
    "ModuleComponents": ("training", "ModuleComponents"),
    "build_gate_episode": ("training", "build_gate_episode"),
    "match_base_weight_name": ("training", "match_base_weight_name"),
    "ste_gated_linear": ("training", "ste_gated_linear"),
    "FunctionalAuditor": ("audit", "FunctionalAuditor"),
    "calibration_error": ("metrics", "calibration_error"),
    "interference_metrics": ("metrics", "interference_metrics"),
    "interference_drop_metrics": ("metrics", "interference_drop_metrics"),
    "bootstrap_interference_metrics": (
        "metrics",
        "bootstrap_interference_metrics",
    ),
    "bootstrap_interference_drop_metrics": (
        "metrics",
        "bootstrap_interference_drop_metrics",
    ),
    "validate_family_disjoint_records": (
        "metrics",
        "validate_family_disjoint_records",
    ),
    "family_disjoint_metrics": ("metrics", "family_disjoint_metrics"),
    "TADAConfig": ("tada", "TADAConfig"),
    "TADAOutput": ("tada", "TADAOutput"),
    "TADAPairSynthesizer": ("tada", "TADAPairSynthesizer"),
    "TADAKWaySynthesizer": ("tada", "TADAKWaySynthesizer"),
    "joint_uv_overlap": ("tada", "joint_uv_overlap"),
    "tada_pair_calibrated_scores": ("tada", "tada_pair_calibrated_scores"),
    "tada_kway_component_weights": ("tada", "tada_kway_component_weights"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Resolve a public API symbol on first access and cache the result."""

    try:
        module_name, symbol_name = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(f".{module_name}", __name__), symbol_name)
    globals()[name] = value
    return value
