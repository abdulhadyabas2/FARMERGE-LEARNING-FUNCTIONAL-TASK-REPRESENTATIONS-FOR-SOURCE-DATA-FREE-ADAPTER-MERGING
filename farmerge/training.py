"""Meta-training utilities for FARMerge's interaction model and component gate."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from .adapters import get_lora_factors, infer_layer_index, iter_lora_layers
from .encoder import FARMergeModel
from .merging import (
    CompactSVD,
    collision_descriptors,
    compact_svd_from_lora,
    compact_truncated_synthesis,
    functional_contribution_ratio,
)


@dataclass(frozen=True)
class InteractionTrainingConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 20
    batch_size: int = 8
    lambda_interference: float = 0.5
    gradient_clip: float = 1.0
    patience: int = 4


class InteractionDataset(Dataset):
    """Measured pair targets for representation meta-training."""

    def __init__(
        self,
        signature_i: Sequence[torch.Tensor],
        signature_j: Sequence[torch.Tensor],
        retention: Sequence[float],
        nonadditivity: Sequence[float],
    ) -> None:
        lengths = {len(signature_i), len(signature_j), len(retention), len(nonadditivity)}
        if len(lengths) != 1 or not signature_i:
            raise ValueError("all interaction fields must have the same non-zero length")
        self.signature_i = list(signature_i)
        self.signature_j = list(signature_j)
        self.retention = list(retention)
        self.nonadditivity = list(nonadditivity)

    def __len__(self) -> int:
        return len(self.retention)

    def __getitem__(self, index: int) -> Mapping[str, torch.Tensor]:
        return {
            "signature_i": self.signature_i[index],
            "signature_j": self.signature_j[index],
            "retention": torch.tensor(self.retention[index], dtype=torch.float32),
            "nonadditivity": torch.tensor(self.nonadditivity[index], dtype=torch.float32),
        }


@dataclass
class ModuleComponents:
    """Rank-one components for one base weight in a gate-training episode."""

    left: torch.Tensor  # [C_module, d_out], normally sigma*u
    right: torch.Tensor  # [C_module, d_in], normally v
    gate_indices: torch.Tensor  # [C_module] into the episode-wide gate vector


@dataclass
class GateEpisode:
    """One variable-K episodic validation problem from the development bank."""

    signatures: torch.Tensor  # [K,L,N,d]
    gamma: torch.Tensor  # [C]
    rho: torch.Tensor  # [C,3]
    adapter_index: torch.Tensor  # [C]
    layer_index: torch.Tensor  # [C]
    modules: Mapping[str, ModuleComponents]  # Keys are base-model weight parameter names.
    validation_batches: Sequence[Mapping[str, torch.Tensor]]
    retention_targets: Optional[torch.Tensor] = None  # [K,K]
    nonadditivity_targets: Optional[torch.Tensor] = None  # [K,K]
    pair_mask: Optional[torch.Tensor] = None  # [K,K]

    def validate(self) -> None:
        if self.signatures.ndim != 4 or self.signatures.shape[0] < 2:
            raise ValueError("episode signatures must have shape [K,L,N,d] with K>=2")
        components = self.gamma.numel()
        if self.gamma.shape != (components,) or self.rho.shape != (components, 3):
            raise ValueError("invalid gamma or rho shape")
        if self.adapter_index.shape != (components,) or self.layer_index.shape != (components,):
            raise ValueError("adapter_index and layer_index must have one value per component")
        if not self.modules or not self.validation_batches:
            raise ValueError("gate episodes require modules and validation batches")


def match_base_weight_name(module_name: str, parameter_names: Sequence[str]) -> str:
    candidates = [
        name
        for name in parameter_names
        if name.endswith(".weight") and module_name.endswith(name[: -len(".weight")])
    ]
    if not candidates:
        raise KeyError(f"cannot map PEFT module {module_name!r} to a base-model weight")
    longest = max(len(name) for name in candidates)
    candidates = [name for name in candidates if len(name) == longest]
    if len(candidates) != 1:
        raise KeyError(f"ambiguous base-model weight for PEFT module {module_name!r}")
    return candidates[0]


def build_gate_episode(
    peft_model: torch.nn.Module,
    adapter_names: Sequence[str],
    signatures: Mapping[str, torch.Tensor] | torch.Tensor,
    activation_bank: Mapping[str, torch.Tensor],
    validation_batches: Sequence[Mapping[str, torch.Tensor]],
    base_parameter_names: Sequence[str],
    retention_targets: Optional[torch.Tensor] = None,
    nonadditivity_targets: Optional[torch.Tensor] = None,
    pair_mask: Optional[torch.Tensor] = None,
    compute_device: str | torch.device = "cpu",
    epsilon: float = 1e-8,
) -> GateEpisode:
    """Construct a tensor-only Eq. 12 episode from a loaded development bank."""

    if len(adapter_names) < 2:
        raise ValueError("a gate episode requires at least two adapters")
    if isinstance(signatures, Mapping):
        missing = [name for name in adapter_names if name not in signatures]
        if missing:
            raise KeyError(f"missing signatures for adapters: {missing}")
        signature_tensor = torch.stack([signatures[name] for name in adapter_names])
    else:
        signature_tensor = signatures
    if signature_tensor.ndim != 4 or signature_tensor.shape[0] != len(adapter_names):
        raise ValueError("episode signatures must have shape [K,L,N,d]")

    device = torch.device(compute_device)
    gamma_rows: List[torch.Tensor] = []
    rho_rows: List[torch.Tensor] = []
    adapter_rows: List[torch.Tensor] = []
    layer_rows: List[torch.Tensor] = []
    modules: dict[str, ModuleComponents] = {}
    global_offset = 0

    for module_name, module in iter_lora_layers(peft_model):
        if module_name not in activation_bank:
            raise KeyError(f"missing base activation sample for module {module_name}")
        layer_index = infer_layer_index(module_name)
        decompositions = []
        for adapter_name in adapter_names:
            b_factor, a_factor, scaling = get_lora_factors(module, adapter_name)
            decompositions.append(
                compact_svd_from_lora(
                    b_factor.to(device),
                    a_factor.to(device),
                    scaling,
                    epsilon=epsilon,
                )
            )
        activations = activation_bank[module_name].to(device, dtype=torch.float32)
        local_left: List[torch.Tensor] = []
        local_right: List[torch.Tensor] = []
        local_indices: List[torch.Tensor] = []
        for adapter_index, decomposition in enumerate(decompositions):
            components = decomposition.s.numel()
            gamma_rows.append(
                functional_contribution_ratio(decomposition, activations, epsilon).cpu()
            )
            peers = [peer for index, peer in enumerate(decompositions) if index != adapter_index]
            rho_rows.append(collision_descriptors(decomposition, peers).cpu())
            adapter_rows.append(torch.full((components,), adapter_index, dtype=torch.long))
            layer_rows.append(torch.full((components,), layer_index, dtype=torch.long))
            indices = torch.arange(global_offset, global_offset + components, dtype=torch.long)
            local_indices.append(indices)
            global_offset += components
            local_left.append((decomposition.u * decomposition.s.unsqueeze(0)).T.cpu())
            local_right.append(decomposition.v.T.cpu())

        parameter_name = match_base_weight_name(module_name, base_parameter_names)
        if parameter_name in modules:
            raise KeyError(f"multiple PEFT modules map to {parameter_name}")
        modules[parameter_name] = ModuleComponents(
            left=torch.cat(local_left, dim=0),
            right=torch.cat(local_right, dim=0),
            gate_indices=torch.cat(local_indices),
        )

    if not modules:
        raise ValueError("the PEFT model contains no standard LoRA modules")
    episode = GateEpisode(
        signatures=signature_tensor.detach().cpu().float(),
        gamma=torch.cat(gamma_rows),
        rho=torch.cat(rho_rows),
        adapter_index=torch.cat(adapter_rows),
        layer_index=torch.cat(layer_rows),
        modules=modules,
        validation_batches=validation_batches,
        retention_targets=retention_targets,
        nonadditivity_targets=nonadditivity_targets,
        pair_mask=pair_mask,
    )
    episode.validate()
    return episode


class GateEpisodeBank(Sequence[GateEpisode]):
    """Lazy, de-duplicated gate episodes backed by one canonical component bank."""

    def __init__(
        self,
        signatures: torch.Tensor,
        modules: Mapping[str, Mapping[str, object]],
        episode_records: Sequence[Mapping[str, object]],
    ) -> None:
        if signatures.ndim != 4 or signatures.shape[0] < 2:
            raise ValueError("component-bank signatures must have shape [T,L,N,d]")
        if not modules or not episode_records:
            raise ValueError("component bank needs modules and episodes")
        self.signatures = signatures.float()
        self.modules = modules
        self.episode_records = list(episode_records)

    def __len__(self) -> int:
        return len(self.episode_records)

    def __getitem__(self, index: int) -> GateEpisode:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record = self.episode_records[index]
        selected = torch.as_tensor(record["task_indices"], dtype=torch.long)
        if selected.ndim != 1 or selected.numel() < 2:
            raise ValueError("episode task_indices must contain at least two tasks")

        gamma_rows: List[torch.Tensor] = []
        rho_rows: List[torch.Tensor] = []
        adapter_rows: List[torch.Tensor] = []
        layer_rows: List[torch.Tensor] = []
        episode_modules: dict[str, ModuleComponents] = {}
        global_offset = 0
        for parameter_name, module_record in self.modules.items():
            all_left = module_record["left"]
            all_right = module_record["right"]
            all_gamma = module_record["gamma"]
            layer_index = int(module_record["layer_index"])
            if not isinstance(all_left, list) or not isinstance(all_right, list) or not isinstance(all_gamma, list):
                raise TypeError("component-bank module fields must be tensor lists")
            decompositions = []
            selected_left, selected_right = [], []
            for source_index in selected.tolist():
                left = all_left[source_index].float()
                right = all_right[source_index].float()
                singular = torch.linalg.vector_norm(left, dim=1).clamp_min(1e-12)
                u = (left / singular.unsqueeze(1)).T
                v = right.T
                # left rows are sigma*u and right rows are v.
                decompositions.append(CompactSVD(u=u, s=singular, v=v))
                selected_left.append(left)
                selected_right.append(right)

            local_indices = []
            for adapter_index, (source_index, decomposition) in enumerate(
                zip(selected.tolist(), decompositions)
            ):
                components = decomposition.s.numel()
                gamma_rows.append(all_gamma[source_index].float())
                peers = [peer for peer_index, peer in enumerate(decompositions) if peer_index != adapter_index]
                rho_rows.append(collision_descriptors(decomposition, peers))
                adapter_rows.append(torch.full((components,), adapter_index, dtype=torch.long))
                layer_rows.append(torch.full((components,), layer_index, dtype=torch.long))
                local_indices.append(
                    torch.arange(global_offset, global_offset + components, dtype=torch.long)
                )
                global_offset += components
            episode_modules[parameter_name] = ModuleComponents(
                left=torch.cat(selected_left, dim=0),
                right=torch.cat(selected_right, dim=0),
                gate_indices=torch.cat(local_indices),
            )

        episode = GateEpisode(
            signatures=self.signatures[selected],
            gamma=torch.cat(gamma_rows),
            rho=torch.cat(rho_rows),
            adapter_index=torch.cat(adapter_rows),
            layer_index=torch.cat(layer_rows),
            modules=episode_modules,
            validation_batches=record["validation_batches"],
            retention_targets=record.get("retention_targets"),
            nonadditivity_targets=record.get("nonadditivity_targets"),
            pair_mask=record.get("pair_mask"),
        )
        episode.validate()
        return episode


class _STEGatedLinear(torch.autograd.Function):
    """Low-memory TSVD forward with identity-projection gate gradients."""

    @staticmethod
    def forward(
        ctx: object,
        inputs: torch.Tensor,
        gates: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        b_star: torch.Tensor,
        a_star: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(inputs, left, right, b_star, a_star)
        flat_inputs = inputs.reshape(-1, inputs.shape[-1]).float()
        flat_output = (flat_inputs @ a_star.T) @ b_star.T
        return flat_output.reshape(*inputs.shape[:-1], b_star.shape[0]).to(inputs.dtype)

    @staticmethod
    def backward(
        ctx: object,
        gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None, None]:
        inputs, left, right, b_star, a_star = ctx.saved_tensors
        flat_inputs = inputs.reshape(-1, inputs.shape[-1]).float()
        flat_gradient = gradient.reshape(-1, gradient.shape[-1]).float()

        # Forward activations use the rank-R projection. Input gradients must
        # therefore follow the projected matrix so earlier gated layers receive
        # the correct chain-rule signal.
        gradient_inputs = (flat_gradient @ b_star) @ a_star
        gradient_inputs = gradient_inputs.reshape_as(inputs).to(inputs.dtype)

        # The paper's STE treats d TSVD(W) / dW as identity. For component
        # W_c=g_c*l_c*r_c^T this gives <dL/dW, l_c*r_c^T> without materializing
        # either W or its dense gradient.
        input_projection = flat_inputs @ right.T
        output_projection = flat_gradient @ left.T
        gradient_gates = (input_projection * output_projection).sum(dim=0)
        return gradient_inputs, gradient_gates, None, None, None, None


def ste_gated_linear(
    inputs: torch.Tensor,
    gates: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    b_star: torch.Tensor,
    a_star: torch.Tensor,
) -> torch.Tensor:
    return _STEGatedLinear.apply(inputs, gates, left, right, b_star, a_star)


class FARMergeMetaTrainer:
    """Two-stage trainer matching Eqs. 7 and 12."""

    def __init__(self, model: FARMergeModel, device: str | torch.device = "cuda") -> None:
        self.model = model.to(device)
        self.device = torch.device(device)

    @staticmethod
    def _interaction_loss(
        model: FARMergeModel,
        batch: Mapping[str, torch.Tensor],
        device: torch.device,
        lambda_interference: float,
    ) -> torch.Tensor:
        signature_i = batch["signature_i"].to(device, dtype=torch.float32)
        signature_j = batch["signature_j"].to(device, dtype=torch.float32)
        z_i = model.encode(signature_i)
        z_j = model.encode(signature_j)
        predicted_retention, predicted_nonadditivity = model.interactions(z_i, z_j)
        target_retention = batch["retention"].to(device, dtype=torch.float32)
        target_nonadditivity = batch["nonadditivity"].to(device, dtype=torch.float32)
        return functional.smooth_l1_loss(predicted_retention, target_retention) + (
            lambda_interference
            * functional.smooth_l1_loss(predicted_nonadditivity, target_nonadditivity)
        )

    def fit_interactions(
        self,
        train_dataset: Dataset,
        validation_dataset: Optional[Dataset] = None,
        config: InteractionTrainingConfig = InteractionTrainingConfig(),
    ) -> List[Mapping[str, float]]:
        """Train the set encoder and symmetric interaction heads on measured pairs."""

        parameters = list(self.model.encoder.parameters()) + list(self.model.interactions.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        validation_loader = (
            DataLoader(validation_dataset, batch_size=config.batch_size)
            if validation_dataset is not None
            else None
        )
        best_state = copy.deepcopy(self.model.state_dict())
        best_validation = float("inf")
        stale_epochs = 0
        history: List[Mapping[str, float]] = []

        for epoch in range(config.epochs):
            self.model.train()
            train_total = 0.0
            train_count = 0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self._interaction_loss(
                    self.model, batch, self.device, config.lambda_interference
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip)
                optimizer.step()
                train_total += float(loss.detach().item())
                train_count += 1

            validation_value = train_total / max(train_count, 1)
            if validation_loader is not None:
                self.model.eval()
                validation_total = 0.0
                validation_count = 0
                with torch.inference_mode():
                    for batch in validation_loader:
                        validation_total += float(
                            self._interaction_loss(
                                self.model,
                                batch,
                                self.device,
                                config.lambda_interference,
                            ).item()
                        )
                        validation_count += 1
                validation_value = validation_total / max(validation_count, 1)

            history.append(
                {
                    "epoch": float(epoch + 1),
                    "train_loss": train_total / max(train_count, 1),
                    "validation_loss": validation_value,
                }
            )
            if validation_value < best_validation:
                best_validation = validation_value
                best_state = copy.deepcopy(self.model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if validation_loader is not None and stale_epochs >= config.patience:
                    break
        self.model.load_state_dict(best_state)
        return history

    def _episode_gates(
        self,
        episode: GateEpisode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        signatures = episode.signatures.to(self.device, dtype=torch.float32)
        embeddings = self.model.encode(signatures)
        retention, nonadditivity = self.model.pairwise_matrices(embeddings)
        tasks = signatures.shape[0]
        mean_retention = retention.sum(dim=1) / float(tasks - 1)
        mean_nonadditivity = nonadditivity.sum(dim=1) / float(tasks - 1)
        adapter_index = episode.adapter_index.to(self.device, dtype=torch.long)
        layer_index = episode.layer_index.to(self.device, dtype=torch.long)
        shared_layer_embeddings = self.model.encoder.layer_embeddings(layer_index)
        gates = self.model.gate(
            gamma=episode.gamma.to(self.device, dtype=torch.float32),
            rho=episode.rho.to(self.device, dtype=torch.float32),
            task_embedding=embeddings[adapter_index],
            mean_retention=mean_retention[adapter_index],
            mean_nonadditivity=mean_nonadditivity[adapter_index],
            layer_index=layer_index,
            layer_embedding=shared_layer_embeddings,
        )
        return gates, retention, nonadditivity

    def episodic_gate_loss(
        self,
        base_model: torch.nn.Module,
        episode: GateEpisode,
        target_rank: int = 16,
        lambda_sparse: float = 1e-4,
        lambda_interference: float = 0.5,
    ) -> torch.Tensor:
        """Compute Eq. 12 with real development-task validation batches."""

        episode.validate()
        gates, predicted_retention, predicted_nonadditivity = self._episode_gates(episode)
        compute_gate_gradients = torch.is_grad_enabled() and gates.requires_grad
        # The base-model passes differentiate w.r.t. a detached leaf copy of the
        # gates; the exact averaged dL_CE/dg is routed back through the encoder
        # via the surrogate below, so the encoder graph is traversed only once.
        gate_leaf = gates.detach().requires_grad_(compute_gate_gradients)
        module_updates = {}
        for parameter_name, module in episode.modules.items():
            if not parameter_name.endswith(".weight"):
                raise ValueError(f"episode target is not a weight parameter: {parameter_name}")
            module_name = parameter_name[: -len(".weight")]
            try:
                target_module = base_model.get_submodule(module_name)
            except AttributeError as exc:
                raise KeyError(f"unknown base-model module: {module_name}") from exc
            left = module.left.to(self.device, dtype=torch.float32)
            right = module.right.to(self.device, dtype=torch.float32)
            indices = module.gate_indices.to(self.device, dtype=torch.long)
            if left.shape[0] != right.shape[0] or left.shape[0] != indices.numel():
                raise ValueError(f"invalid component factors for {parameter_name}")
            target_weight = getattr(target_module, "weight", None)
            if target_weight is None or tuple(target_weight.shape) != (left.shape[1], right.shape[1]):
                raise ValueError(f"base weight shape does not match components for {parameter_name}")
            component_gates = gate_leaf[indices]
            with torch.no_grad():
                b_star, a_star = compact_truncated_synthesis(
                    (left * component_gates.detach().unsqueeze(1)).T,
                    right.T,
                    target_rank,
                )
            module_updates[target_module] = (
                component_gates,
                left,
                right,
                b_star,
                a_star,
            )

        handles = []
        for target_module, update in module_updates.items():
            component_gates, left, right, b_star, a_star = update

            def add_delta(
                _module: torch.nn.Module,
                inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                component_gates: torch.Tensor = component_gates,
                left: torch.Tensor = left,
                right: torch.Tensor = right,
                b_star: torch.Tensor = b_star,
                a_star: torch.Tensor = a_star,
            ) -> torch.Tensor:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    raise TypeError("a gated linear module did not receive a tensor input")
                if not isinstance(output, torch.Tensor):
                    raise TypeError("a gated linear module did not return a tensor")
                delta = ste_gated_linear(
                    inputs[0], component_gates, left, right, b_star, a_star
                )
                return output + delta.to(output.dtype)

            handles.append(target_module.register_forward_hook(add_delta))

        task_loss_values = []
        task_gate_gradients = []
        try:
            for batch in episode.validation_batches:
                prepared = {
                    key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                    for key, value in batch.items()
                }
                output = base_model(**prepared)
                loss = getattr(output, "loss", None)
                if loss is None:
                    raise RuntimeError("base model did not return a validation cross-entropy loss")
                task_loss_values.append(loss.detach())
                if compute_gate_gradients:
                    task_gate_gradients.append(
                        torch.autograd.grad(loss, gate_leaf, retain_graph=True)[0]
                    )
                # Release this batch's base-model graph before the next batch.
                del output, loss
        finally:
            for handle in handles:
                handle.remove()
        ce_value = torch.stack(task_loss_values).mean()
        if task_gate_gradients:
            # Each large base-model graph is released immediately above. This
            # scalar surrogate carries the exact averaged dL_CE/dg through the
            # compact gate/encoder graph during the caller's backward pass.
            mean_gate_gradient = torch.stack(task_gate_gradients).mean(dim=0)
            ce_surrogate = (gates * mean_gate_gradient.detach()).sum()
            ce_term = ce_surrogate + (ce_value - ce_surrogate.detach())
        else:
            ce_term = ce_value
        total = ce_term + lambda_sparse * gates.abs().mean()

        if episode.retention_targets is not None and episode.nonadditivity_targets is not None:
            target_retention = episode.retention_targets.to(self.device, dtype=torch.float32)
            target_nonadditivity = episode.nonadditivity_targets.to(
                self.device, dtype=torch.float32
            )
            if episode.pair_mask is None:
                mask = torch.triu(
                    torch.ones_like(target_retention, dtype=torch.bool), diagonal=1
                )
            else:
                mask = episode.pair_mask.to(self.device, dtype=torch.bool)
            representation_loss = functional.smooth_l1_loss(
                predicted_retention[mask], target_retention[mask]
            ) + lambda_interference * functional.smooth_l1_loss(
                predicted_nonadditivity[mask], target_nonadditivity[mask]
            )
            total = total + representation_loss
        return total

    def fit_gate(
        self,
        base_model: torch.nn.Module,
        episodes: Iterable[GateEpisode],
        validation_episodes: Optional[Iterable[GateEpisode]] = None,
        epochs: int = 20,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        target_rank: int = 16,
        lambda_sparse: float = 1e-4,
        gradient_clip: float = 1.0,
        patience: int = 4,
    ) -> List[Mapping[str, float]]:
        """Jointly optimize representation geometry and G_omega over episodes."""

        episode_list = episodes if isinstance(episodes, Sequence) else list(episodes)
        if not episode_list:
            raise ValueError("at least one gate-training episode is required")
        if validation_episodes is None:
            validation_list: Sequence[GateEpisode] = []
        else:
            validation_list = (
                validation_episodes
                if isinstance(validation_episodes, Sequence)
                else list(validation_episodes)
            )
        base_model = base_model.to(self.device)
        base_model.eval()
        for parameter in base_model.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        history: List[Mapping[str, float]] = []
        best_state = copy.deepcopy(self.model.state_dict())
        best_validation = float("inf")
        stale_epochs = 0
        for epoch in range(epochs):
            self.model.train()
            epoch_total = 0.0
            order = torch.randperm(len(episode_list)).tolist()
            for index in order:
                optimizer.zero_grad(set_to_none=True)
                loss = self.episodic_gate_loss(
                    base_model,
                    episode_list[index],
                    target_rank=target_rank,
                    lambda_sparse=lambda_sparse,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                optimizer.step()
                epoch_total += float(loss.detach().item())
            train_value = epoch_total / len(episode_list)
            validation_value = train_value
            if validation_list:
                self.model.eval()
                with torch.inference_mode():
                    validation_value = sum(
                        float(
                            self.episodic_gate_loss(
                                base_model,
                                episode,
                                target_rank=target_rank,
                                lambda_sparse=lambda_sparse,
                            ).item()
                        )
                        for episode in validation_list
                    ) / len(validation_list)
            history.append(
                {
                    "epoch": float(epoch + 1),
                    "gate_loss": train_value,
                    "validation_gate_loss": validation_value,
                }
            )
            if validation_value < best_validation:
                best_validation = validation_value
                best_state = copy.deepcopy(self.model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if validation_list and stale_epochs >= patience:
                    break
        self.model.load_state_dict(best_state)
        return history
