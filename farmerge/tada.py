"""Reproducible TaDA baselines for LoRA merging.

``TADAPairSynthesizer`` implements the asymmetric task/domain algorithm from
To et al. (2026).  ``TADAKWaySynthesizer`` is deliberately labelled as an
extension: original TaDA accepts exactly two adapters and does not define a
homogeneous K-task merge.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch

from .adapters import get_lora_factors, infer_layer_index, iter_lora_layers
from .merging import (
    CompactSVD,
    ModuleMergeDiagnostics,
    compact_svd_from_lora,
    compact_truncated_synthesis,
    functional_contribution_ratio,
)


@dataclass(frozen=True)
class TADAConfig:
    target_rank: int = 16
    beta: float = 5.0
    overlap_threshold: float = 0.10
    overlap_mix: float = 0.50
    utility_threshold: float = 0.15
    utility_temperature: float = 0.05
    epsilon: float = 1e-8

    def validate(self) -> None:
        if self.target_rank <= 0 or self.beta <= 0 or self.utility_temperature <= 0:
            raise ValueError("rank, beta, and utility temperature must be positive")
        if not 0 <= self.overlap_threshold <= 1 or not 0 <= self.overlap_mix <= 1:
            raise ValueError("overlap threshold and mix must lie in [0,1]")
        if not 0 <= self.utility_threshold <= 1:
            raise ValueError("utility threshold must lie in [0,1]")


@dataclass
class TADAOutput:
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    adapter_names: Sequence[str]
    variant: str
    diagnostics: Dict[str, ModuleMergeDiagnostics]
    config: TADAConfig

    def json_summary(self) -> Dict[str, object]:
        return {
            "variant": self.variant,
            "adapter_names": list(self.adapter_names),
            "config": asdict(self.config),
            "modules": {name: asdict(value) for name, value in self.diagnostics.items()},
        }


def module_threshold(module_name: str) -> float:
    """TaDA's module-type-aware task-weight threshold tau_m."""

    leaf = module_name.rsplit(".", 1)[-1]
    if leaf in {"o_proj", "out_proj", "dense"}:
        return 1.5
    if leaf in {"v_proj", "value"}:
        return 1.2
    return 1.0


def component_response(
    decomposition: CompactSVD,
    activations: torch.Tensor,
) -> torch.Tensor:
    """Mean component output norm on base-model module inputs."""

    if activations.ndim != 2 or activations.shape[1] != decomposition.v.shape[0]:
        raise ValueError("activation width does not match the LoRA input width")
    return (
        torch.abs(activations.float() @ decomposition.v)
        * decomposition.s.unsqueeze(0)
    ).mean(dim=0)


def joint_uv_overlap(
    source: CompactSVD,
    peer: CompactSVD,
    mix: float = 0.5,
) -> torch.Tensor:
    """TaDA Eq. 5 joint input/output singular-direction overlap matrix."""

    if not 0 <= mix <= 1:
        raise ValueError("mix must lie in [0,1]")
    output_overlap = torch.abs(source.u.transpose(0, 1) @ peer.u)
    input_overlap = torch.abs(source.v.transpose(0, 1) @ peer.v)
    return mix * output_overlap + (1.0 - mix) * input_overlap


def tada_pair_calibrated_scores(
    task: CompactSVD,
    domain: CompactSVD,
    domain_activations: torch.Tensor,
    general_activations: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Component-level analog of TaDA Eqs. 1--2.

    Standardized comparison banks use equal source ranks.  Requiring equal
    numerical component counts avoids an undocumented index-matching rule.
    """

    if task.s.numel() != domain.s.numel():
        raise ValueError("official component-level TaDA requires equal source ranks")
    domain_on_domain = component_response(domain, domain_activations)
    task_on_domain = component_response(task, domain_activations)
    domain_on_general = component_response(domain, general_activations)
    task_on_general = component_response(task, general_activations)
    raw_domain = domain_on_domain / task_on_domain.clamp_min(epsilon)
    raw_general = domain_on_general / task_on_general.clamp_min(epsilon)
    return raw_domain / raw_general.clamp_min(epsilon)


def _pair_keep_weights(
    current: CompactSVD,
    peers: Sequence[CompactSVD],
    threshold: float,
    mix: float,
) -> torch.Tensor:
    """Average TaDA Eq. 5 keep decision over peers."""

    decisions = [
        (joint_uv_overlap(current, peer, mix=mix).max(dim=1).values < threshold).float()
        for peer in peers
    ]
    if not decisions:
        return current.s.new_ones(current.s.shape)
    return torch.stack(decisions).mean(dim=0)


def tada_kway_component_weights(
    current: CompactSVD,
    peers: Sequence[CompactSVD],
    activations: torch.Tensor,
    config: TADAConfig,
) -> torch.Tensor:
    """Weights for the explicitly defined symmetric K-way extension.

    The utility term gates normalized generic-probe contribution at threshold
    ``tau_u``.  The second term is the mean pairwise TaDA keep decision.  Their
    product is averaged over peers before fixed-rank recomposition.
    """

    utility = functional_contribution_ratio(current, activations, config.epsilon)
    utility_gate = torch.sigmoid(
        (utility - config.utility_threshold) / config.utility_temperature
    )
    keep_rate = _pair_keep_weights(
        current,
        peers,
        threshold=config.overlap_threshold,
        mix=config.overlap_mix,
    )
    return utility_gate * keep_rate


class _TADABaseSynthesizer:
    def __init__(
        self,
        config: Optional[TADAConfig] = None,
        compute_device: Optional[str | torch.device] = None,
    ) -> None:
        self.config = config or TADAConfig()
        self.config.validate()
        self.compute_device = torch.device(compute_device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _decompose(
        self,
        module: torch.nn.Module,
        adapter_names: Sequence[str],
    ) -> list[CompactSVD]:
        values = []
        for adapter_name in adapter_names:
            b_factor, a_factor, scaling = get_lora_factors(module, adapter_name)
            values.append(
                compact_svd_from_lora(
                    b_factor.to(self.compute_device),
                    a_factor.to(self.compute_device),
                    scaling,
                    epsilon=self.config.epsilon,
                )
            )
        return values

    @staticmethod
    def _diagnostics(layer_index: int, gates: torch.Tensor) -> ModuleMergeDiagnostics:
        return ModuleMergeDiagnostics(
            layer_index=layer_index,
            source_components=int(gates.numel()),
            mean_gate=float(gates.mean().item()),
            min_gate=float(gates.min().item()),
            max_gate=float(gates.max().item()),
            active_fraction_at_half=float((gates >= 0.5).float().mean().item()),
        )


class TADAPairSynthesizer(_TADABaseSynthesizer):
    """Official asymmetric TaDA for one task and one domain adapter."""

    def merge(
        self,
        peft_model: torch.nn.Module,
        task_adapter: str,
        domain_adapter: str,
        domain_activation_bank: Mapping[str, torch.Tensor],
        general_activation_bank: Mapping[str, torch.Tensor],
    ) -> TADAOutput:
        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        diagnostics: Dict[str, ModuleMergeDiagnostics] = {}
        with torch.inference_mode():
            for module_name, module in iter_lora_layers(peft_model):
                if module_name not in domain_activation_bank or module_name not in general_activation_bank:
                    raise KeyError(f"missing TaDA activation bank for module {module_name}")
                task, domain = self._decompose(module, [task_adapter, domain_adapter])
                domain_activations = domain_activation_bank[module_name].to(self.compute_device)
                general_activations = general_activation_bank[module_name].to(self.compute_device)
                score = tada_pair_calibrated_scores(
                    task,
                    domain,
                    domain_activations,
                    general_activations,
                    epsilon=self.config.epsilon,
                )
                alpha = torch.sigmoid(
                    self.config.beta * (module_threshold(module_name) - score)
                )
                task_keep = _pair_keep_weights(
                    task, [domain], self.config.overlap_threshold, self.config.overlap_mix
                )
                domain_keep = _pair_keep_weights(
                    domain, [task], self.config.overlap_threshold, self.config.overlap_mix
                )
                task_gate = alpha * task_keep
                domain_gate = (1.0 - alpha) * domain_keep
                left = torch.cat(
                    (
                        task.u * (task.s * task_gate).unsqueeze(0),
                        domain.u * (domain.s * domain_gate).unsqueeze(0),
                    ),
                    dim=1,
                )
                right = torch.cat((task.v, domain.v), dim=1)
                b_star, a_star = compact_truncated_synthesis(
                    left, right, self.config.target_rank
                )
                factors[module_name] = (b_star.cpu(), a_star.cpu())
                gates = torch.cat((task_gate, domain_gate))
                diagnostics[module_name] = self._diagnostics(
                    infer_layer_index(module_name), gates
                )
        return TADAOutput(
            factors=factors,
            adapter_names=[task_adapter, domain_adapter],
            variant="official-pair-task-domain",
            diagnostics=diagnostics,
            config=self.config,
        )


class TADAKWaySynthesizer(_TADABaseSynthesizer):
    """Symmetric, source-data-free TaDA-inspired extension for K task LoRAs."""

    def merge(
        self,
        peft_model: torch.nn.Module,
        adapter_names: Sequence[str],
        activation_bank: Mapping[str, torch.Tensor],
    ) -> TADAOutput:
        if len(adapter_names) < 2:
            raise ValueError("K-way TaDA extension requires at least two adapters")
        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        diagnostics: Dict[str, ModuleMergeDiagnostics] = {}
        with torch.inference_mode():
            for module_name, module in iter_lora_layers(peft_model):
                if module_name not in activation_bank:
                    raise KeyError(f"missing generic-probe activations for module {module_name}")
                decompositions = self._decompose(module, adapter_names)
                activations = activation_bank[module_name].to(self.compute_device)
                left_columns, right_columns, gate_values = [], [], []
                for index, current in enumerate(decompositions):
                    peers = [peer for peer_index, peer in enumerate(decompositions) if peer_index != index]
                    gates = tada_kway_component_weights(
                        current, peers, activations, self.config
                    )
                    left_columns.append(current.u * (current.s * gates).unsqueeze(0))
                    right_columns.append(current.v)
                    gate_values.append(gates)
                b_star, a_star = compact_truncated_synthesis(
                    torch.cat(left_columns, dim=1),
                    torch.cat(right_columns, dim=1),
                    self.config.target_rank,
                )
                factors[module_name] = (b_star.cpu(), a_star.cpu())
                diagnostics[module_name] = self._diagnostics(
                    infer_layer_index(module_name), torch.cat(gate_values)
                )
        return TADAOutput(
            factors=factors,
            adapter_names=list(adapter_names),
            variant="tada-inspired-symmetric-kway",
            diagnostics=diagnostics,
            config=self.config,
        )
