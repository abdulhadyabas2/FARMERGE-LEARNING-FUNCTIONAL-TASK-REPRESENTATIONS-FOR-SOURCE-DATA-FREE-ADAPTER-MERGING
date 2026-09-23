"""Learned component gating and fixed-rank LoRA synthesis for FARMerge."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .adapters import get_lora_factors, infer_layer_index, iter_lora_layers
from .encoder import FARMergeModel


@dataclass
class CompactSVD:
    """Thin decomposition ``U diag(s) V^T`` with ``V`` stored by columns."""

    u: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor


@dataclass
class ModuleMergeDiagnostics:
    layer_index: int
    source_components: int
    mean_gate: float
    min_gate: float
    max_gate: float
    active_fraction_at_half: float


@dataclass
class FARMergeOutput:
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    adapter_names: Sequence[str]
    retention_matrix: torch.Tensor
    nonadditivity_matrix: torch.Tensor
    diagnostics: Dict[str, ModuleMergeDiagnostics]

    def json_summary(self) -> Dict[str, object]:
        return {
            "adapter_names": list(self.adapter_names),
            "predicted_retention": self.retention_matrix.detach().cpu().tolist(),
            "predicted_nonadditivity": self.nonadditivity_matrix.detach().cpu().tolist(),
            "modules": {name: asdict(value) for name, value in self.diagnostics.items()},
        }


def _canonicalise_svd(u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Resolve reflection ambiguity using the largest-magnitude coordinate of U."""

    pivot = torch.argmax(torch.abs(u), dim=0)
    columns = torch.arange(u.shape[1], device=u.device)
    signs = torch.sign(u[pivot, columns])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return u * signs.unsqueeze(0), v * signs.unsqueeze(0)


def compact_svd_from_lora(
    b_factor: torch.Tensor,
    a_factor: torch.Tensor,
    scaling: float,
    epsilon: float = 1e-8,
) -> CompactSVD:
    """SVD of ``scaling * B @ A`` via a rank-sized core matrix."""

    if b_factor.ndim != 2 or a_factor.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if b_factor.shape[1] != a_factor.shape[0]:
        raise ValueError("incompatible LoRA factor shapes")
    b = b_factor.float()
    a_t = a_factor.transpose(0, 1).float()
    q_b, r_b = torch.linalg.qr(b, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_t, mode="reduced")
    core = float(scaling) * (r_b @ r_a.transpose(0, 1))
    u_core, singular, vh_core = torch.linalg.svd(core, full_matrices=False)
    u = q_b @ u_core
    v = q_a @ vh_core.transpose(0, 1)
    if singular.numel() == 0:
        raise ValueError("LoRA update has zero rank")
    threshold = epsilon * singular.max().clamp_min(epsilon)
    keep = singular > threshold
    if not torch.any(keep):
        keep[0] = True
    u, singular, v = u[:, keep], singular[keep], v[:, keep]
    u, v = _canonicalise_svd(u, v)
    return CompactSVD(u=u, s=singular, v=v)


def compact_truncated_synthesis(
    left: torch.Tensor,
    right: torch.Tensor,
    target_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Factorize ``left @ right.T`` without forming a full update matrix.

    Returned PEFT factors are padded with zeros when the numerical rank is below
    ``target_rank`` so the serialized adapter always has the promised rank.
    """

    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("left and right must be matrices with equal column counts")
    if target_rank <= 0:
        raise ValueError("target_rank must be positive")
    q_left, r_left = torch.linalg.qr(left.float(), mode="reduced")
    q_right, r_right = torch.linalg.qr(right.float(), mode="reduced")
    core = r_left @ r_right.transpose(0, 1)
    u_core, singular, vh_core = torch.linalg.svd(core, full_matrices=False)
    retained = min(target_rank, singular.numel())
    u = (q_left @ u_core[:, :retained])
    v = (q_right @ vh_core[:retained].transpose(0, 1))
    singular = singular[:retained].clamp_min(0)
    root = torch.sqrt(singular)
    b_star = u * root.unsqueeze(0)
    a_star = root.unsqueeze(1) * v.transpose(0, 1)
    if retained < target_rank:
        b_padding = b_star.new_zeros((b_star.shape[0], target_rank - retained))
        a_padding = a_star.new_zeros((target_rank - retained, a_star.shape[1]))
        b_star = torch.cat((b_star, b_padding), dim=1)
        a_star = torch.cat((a_star, a_padding), dim=0)
    return b_star, a_star


def functional_contribution_ratio(
    decomposition: CompactSVD,
    activations: torch.Tensor,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compute Eq. 9 for every SVD component of one adapter module."""

    if activations.ndim != 2 or activations.shape[1] != decomposition.v.shape[0]:
        raise ValueError("module activation width does not match LoRA input width")
    # ||sigma*u*(v^T a)||_2 = sigma*|v^T a| because ||u||_2 = 1.
    magnitude = torch.abs(activations @ decomposition.v) * decomposition.s.unsqueeze(0)
    component_mean = magnitude.mean(dim=0)
    return component_mean / component_mean.sum().clamp_min(epsilon)


def collision_descriptors(
    current: CompactSVD,
    peers: Sequence[CompactSVD],
) -> torch.Tensor:
    """Compute Eq. 10's positive, negative, and absolute collision terms."""

    if not peers:
        return current.s.new_zeros((current.s.numel(), 3))
    positive, negative, absolute = [], [], []
    for peer in peers:
        q = (current.u.transpose(0, 1) @ peer.u) * (
            current.v.transpose(0, 1) @ peer.v
        )
        positive.append(q.max(dim=1).values)
        negative.append(q.min(dim=1).values)
        absolute.append(q.abs().max(dim=1).values)
    return torch.stack(
        (
            torch.stack(positive).mean(dim=0),
            torch.stack(negative).mean(dim=0),
            torch.stack(absolute).mean(dim=0),
        ),
        dim=1,
    )


class _StraightThroughTSVD(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, matrix: torch.Tensor, rank: int) -> torch.Tensor:
        u, singular, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
        retained = min(int(rank), singular.numel())
        projected = (u[:, :retained] * singular[:retained].unsqueeze(0)) @ vh[:retained]
        return projected.to(matrix.dtype)

    @staticmethod
    def backward(ctx: object, gradient: torch.Tensor) -> Tuple[torch.Tensor, None]:
        # Eqs. 12-13 straight-through approximation d(TSVD(W))/dW ~= I.
        return gradient, None


def straight_through_truncated_svd(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    """Dense STE projection used only during episodic gate meta-training."""

    return _StraightThroughTSVD.apply(matrix, rank)


class FARMergeSynthesizer:
    """Merge a loaded PEFT adapter bank with a trained FARMerge checkpoint."""

    def __init__(
        self,
        target_rank: int = 16,
        epsilon: float = 1e-8,
        compute_device: Optional[str | torch.device] = None,
    ) -> None:
        if target_rank <= 0:
            raise ValueError("target_rank must be positive")
        self.target_rank = target_rank
        self.epsilon = epsilon
        self.compute_device = torch.device(compute_device) if compute_device is not None else None

    def _device(self, learned_model: FARMergeModel) -> torch.device:
        if self.compute_device is not None:
            return self.compute_device
        return next(learned_model.parameters()).device

    def _decompose_module(
        self,
        module: torch.nn.Module,
        adapter_names: Sequence[str],
        device: torch.device,
    ) -> List[CompactSVD]:
        decompositions: List[CompactSVD] = []
        for adapter_name in adapter_names:
            b_factor, a_factor, scaling = get_lora_factors(module, adapter_name)
            decompositions.append(
                compact_svd_from_lora(
                    b_factor.to(device),
                    a_factor.to(device),
                    scaling,
                    epsilon=self.epsilon,
                )
            )
        return decompositions

    def _functional_contribution(
        self,
        decomposition: CompactSVD,
        activations: torch.Tensor,
    ) -> torch.Tensor:
        return functional_contribution_ratio(decomposition, activations, self.epsilon)

    @staticmethod
    def _collision_descriptors(
        current: CompactSVD,
        peers: Sequence[CompactSVD],
    ) -> torch.Tensor:
        return collision_descriptors(current, peers)

    def merge(
        self,
        peft_model: torch.nn.Module,
        adapter_names: Sequence[str],
        signatures: Mapping[str, torch.Tensor] | torch.Tensor,
        activation_bank: Mapping[str, torch.Tensor],
        learned_model: FARMergeModel,
    ) -> FARMergeOutput:
        """Run Algorithm 1 and return rank-matched LoRA factors."""

        if len(adapter_names) < 2:
            raise ValueError("at least two adapters are required")
        device = self._device(learned_model)
        learned_model = learned_model.to(device)
        learned_model.eval()
        if isinstance(signatures, Mapping):
            missing = [name for name in adapter_names if name not in signatures]
            if missing:
                raise KeyError(f"missing signatures for adapters: {missing}")
            signature_tensor = torch.stack([signatures[name] for name in adapter_names])
        else:
            signature_tensor = signatures
        if signature_tensor.ndim != 4 or signature_tensor.shape[0] != len(adapter_names):
            raise ValueError("signatures must have shape [K,L,N,d]")

        factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        diagnostics: Dict[str, ModuleMergeDiagnostics] = {}
        with torch.inference_mode():
            embeddings = learned_model.encode(signature_tensor.to(device, dtype=torch.float32))
            retention, nonadditivity = learned_model.pairwise_matrices(embeddings)
            divisor = float(len(adapter_names) - 1)
            mean_retention = retention.sum(dim=1) / divisor
            mean_nonadditivity = nonadditivity.sum(dim=1) / divisor

            lora_layers = list(iter_lora_layers(peft_model))
            if not lora_layers:
                raise ValueError("the PEFT model contains no standard LoRA layers")
            for module_name, module in lora_layers:
                if module_name not in activation_bank:
                    raise KeyError(f"missing base activation sample for module {module_name}")
                layer_index_value = infer_layer_index(module_name)
                if layer_index_value >= learned_model.config.max_layers:
                    raise ValueError(
                        f"module {module_name} has layer {layer_index_value}, exceeding checkpoint capacity"
                    )
                decompositions = self._decompose_module(module, adapter_names, device)
                activations = activation_bank[module_name].to(device, dtype=torch.float32)
                left_columns: List[torch.Tensor] = []
                right_columns: List[torch.Tensor] = []
                all_gates: List[torch.Tensor] = []
                layer_index = torch.tensor(layer_index_value, device=device, dtype=torch.long)
                shared_layer_embedding = learned_model.encoder.layer_embeddings(layer_index)

                for adapter_index, decomposition in enumerate(decompositions):
                    gamma = self._functional_contribution(decomposition, activations)
                    peers = [peer for index, peer in enumerate(decompositions) if index != adapter_index]
                    rho = self._collision_descriptors(decomposition, peers)
                    components = decomposition.s.numel()
                    gates = learned_model.gate(
                        gamma=gamma,
                        rho=rho,
                        task_embedding=embeddings[adapter_index],
                        mean_retention=mean_retention[adapter_index].expand(components),
                        mean_nonadditivity=mean_nonadditivity[adapter_index].expand(components),
                        layer_index=layer_index.expand(components),
                        layer_embedding=shared_layer_embedding,
                    )
                    left_columns.append(
                        decomposition.u * (gates * decomposition.s).unsqueeze(0)
                    )
                    right_columns.append(decomposition.v)
                    all_gates.append(gates)

                left = torch.cat(left_columns, dim=1)
                right = torch.cat(right_columns, dim=1)
                b_star, a_star = compact_truncated_synthesis(left, right, self.target_rank)
                factors[module_name] = (b_star.cpu(), a_star.cpu())
                gate_tensor = torch.cat(all_gates)
                diagnostics[module_name] = ModuleMergeDiagnostics(
                    layer_index=layer_index_value,
                    source_components=gate_tensor.numel(),
                    mean_gate=float(gate_tensor.mean().item()),
                    min_gate=float(gate_tensor.min().item()),
                    max_gate=float(gate_tensor.max().item()),
                    active_fraction_at_half=float((gate_tensor >= 0.5).float().mean().item()),
                )

        return FARMergeOutput(
            factors=factors,
            adapter_names=list(adapter_names),
            retention_matrix=retention.detach().cpu(),
            nonadditivity_matrix=nonadditivity.detach().cpu(),
            diagnostics=diagnostics,
        )
