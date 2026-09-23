"""Learned functional representation and gating networks used by FARMerge.

This module implements the architecture described in the paper. Probe order is
treated as a set, layer identity is retained with learned depth embeddings, and
pairwise interaction predictions are symmetric by construction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class FARMergeConfig:
    """Serializable architecture configuration for a FARMerge checkpoint."""

    input_dim: int
    hidden_dim: int = 256
    embed_dim: int = 128
    transformer_layers: int = 4
    num_heads: int = 4
    interaction_hidden_dim: int = 128
    gate_hidden_dim: int = 0
    max_layers: int = 128
    dropout: float = 0.1

    def validate(self) -> None:
        if self.input_dim <= 0 or self.hidden_dim <= 0 or self.embed_dim <= 0:
            raise ValueError("input_dim, hidden_dim, and embed_dim must be positive")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.transformer_layers <= 0 or self.max_layers <= 0:
            raise ValueError("transformer_layers and max_layers must be positive")


class FunctionalSetEncoder(nn.Module):
    """Layer-aware encoder for signatures with shape ``[B, L, N, d]``.

    A Transformer processes model depth independently for every probe. The
    resulting representations are then mean-pooled over probes, making the
    encoder invariant to probe ordering while preserving layer identity.
    """

    def __init__(
        self,
        input_dim: int = 4096,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        max_layers: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.max_layers = max_layers

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layer_embeddings = nn.Embedding(max_layers, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.depth_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    @staticmethod
    def _normalise_mask(
        mask: Optional[torch.Tensor],
        batch: int,
        length: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        if mask is None:
            return torch.ones(batch, length, dtype=torch.bool, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand(batch, -1)
        if mask.shape != (batch, length):
            raise ValueError(f"{name} must have shape [B, {length}] or [{length}]")
        return mask.to(device=device, dtype=torch.bool)

    def forward(
        self,
        signature: torch.Tensor,
        probe_mask: Optional[torch.Tensor] = None,
        layer_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode one or more functional signatures."""

        squeeze_batch = signature.ndim == 3
        if squeeze_batch:
            signature = signature.unsqueeze(0)
        if signature.ndim != 4:
            raise ValueError("signature must have shape [L,N,d] or [B,L,N,d]")

        batch, layers, probes, width = signature.shape
        if width != self.input_dim:
            raise ValueError(
                f"signature width {width} does not match checkpoint input_dim {self.input_dim}"
            )
        if layers > self.max_layers:
            raise ValueError(f"signature has {layers} layers; max_layers={self.max_layers}")

        device = signature.device
        probe_mask_t = self._normalise_mask(probe_mask, batch, probes, device, "probe_mask")
        layer_mask_t = self._normalise_mask(layer_mask, batch, layers, device, "layer_mask")
        if not torch.all(probe_mask_t.any(dim=1)):
            raise ValueError("every signature must contain at least one valid probe")
        if not torch.all(layer_mask_t.any(dim=1)):
            raise ValueError("every signature must contain at least one valid layer")

        projected = self.input_proj(signature)
        layer_ids = torch.arange(layers, device=device)
        projected = projected + self.layer_embeddings(layer_ids)[None, :, None, :]

        # Each probe is a separate depth sequence: [B*N, L, hidden].
        depth_sequences = projected.permute(0, 2, 1, 3).reshape(
            batch * probes, layers, self.hidden_dim
        )
        depth_padding = (~layer_mask_t)[:, None, :].expand(batch, probes, layers)
        depth_padding = depth_padding.reshape(batch * probes, layers)
        encoded = self.depth_encoder(
            depth_sequences,
            src_key_padding_mask=depth_padding,
        )
        encoded = encoded.reshape(batch, probes, layers, self.hidden_dim)

        # Set pooling over probes. Invalid probes contribute exactly zero.
        probe_weights = probe_mask_t[:, :, None, None].to(encoded.dtype)
        depth_features = (encoded * probe_weights).sum(dim=1)
        depth_features = depth_features / probe_weights.sum(dim=1).clamp_min(1.0)

        # Aggregate depth after layer-aware contextualisation. The projection
        # head below is the paper's two-layer depth aggregation head.
        depth_weights = layer_mask_t.to(depth_features.dtype)
        depth_weights = depth_weights / depth_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = torch.sum(depth_features * depth_weights.unsqueeze(-1), dim=1)
        embedding = self.output_head(pooled)
        return embedding.squeeze(0) if squeeze_batch else embedding


class SymmetricInteractionHeads(nn.Module):
    """Predict signed retention and non-additivity from two task embeddings."""

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        feature_dim = embed_dim * 3

        def make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 1),
            )

        self.retention_head = make_head()
        self.interference_head = make_head()

    @staticmethod
    def symmetric_features(z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        if z_i.shape != z_j.shape:
            raise ValueError("z_i and z_j must have identical shapes")
        return torch.cat((z_i * z_j, torch.abs(z_i - z_j), z_i + z_j), dim=-1)

    def forward(
        self, z_i: torch.Tensor, z_j: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.symmetric_features(z_i, z_j)
        retention = torch.tanh(self.retention_head(features).squeeze(-1))
        nonadditivity = torch.sigmoid(self.interference_head(features).squeeze(-1))
        return retention, nonadditivity


class ComponentGate(nn.Module):
    """Learn component weights from local geometry and predicted interactions."""

    def __init__(
        self,
        embed_dim: int = 128,
        layer_embedding_dim: int = 256,
        max_layers: int = 128,
        hidden_dim: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Eq. 11 reuses the set encoder's learned depth embedding e_l.  The gate
        # deliberately does not create a second, disconnected embedding table.
        self.layer_embedding_dim = layer_embedding_dim
        self.max_layers = max_layers
        feature_dim = 1 + 3 + layer_embedding_dim + embed_dim + 2
        if hidden_dim > 0:
            self.network = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        else:
            # The paper's Eq. 11 is a learned logistic linear gate.
            self.network = nn.Linear(feature_dim, 1)

    @staticmethod
    def _column(value: torch.Tensor, name: str) -> torch.Tensor:
        if value.ndim == 1:
            value = value.unsqueeze(-1)
        if value.ndim != 2 or value.shape[-1] != 1:
            raise ValueError(f"{name} must have shape [C] or [C,1]")
        return value

    def forward(
        self,
        gamma: torch.Tensor,
        rho: torch.Tensor,
        task_embedding: torch.Tensor,
        mean_retention: torch.Tensor,
        mean_nonadditivity: torch.Tensor,
        layer_index: torch.Tensor,
        layer_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gamma = self._column(gamma, "gamma")
        mean_retention = self._column(mean_retention, "mean_retention")
        mean_nonadditivity = self._column(mean_nonadditivity, "mean_nonadditivity")
        components = gamma.shape[0]
        if rho.shape != (components, 3):
            raise ValueError("rho must have shape [C,3] for positive, negative, absolute collision")
        if task_embedding.ndim == 1:
            task_embedding = task_embedding.unsqueeze(0).expand(components, -1)
        if task_embedding.shape[0] != components:
            raise ValueError("task_embedding must have one row per component")
        if layer_index.ndim == 0:
            layer_index = layer_index.expand(components)
        if layer_index.shape != (components,):
            raise ValueError("layer_index must have shape [C]")
        if layer_embedding is None:
            raise ValueError("layer_embedding must come from the shared set-encoder table")
        elif layer_embedding.ndim == 1:
            layer_embedding = layer_embedding.unsqueeze(0).expand(components, -1)
        if layer_embedding.shape != (components, self.layer_embedding_dim):
            raise ValueError(
                f"layer_embedding must have shape [C,{self.layer_embedding_dim}]"
            )

        features = torch.cat(
            (
                gamma,
                rho,
                layer_embedding,
                task_embedding,
                mean_retention,
                mean_nonadditivity,
            ),
            dim=-1,
        )
        return torch.sigmoid(self.network(features).squeeze(-1))


class FARMergeModel(nn.Module):
    """End-to-end learned portion of FARMerge."""

    CHECKPOINT_VERSION = 1

    def __init__(self, config: FARMergeConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.encoder = FunctionalSetEncoder(
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            embed_dim=config.embed_dim,
            num_layers=config.transformer_layers,
            num_heads=config.num_heads,
            max_layers=config.max_layers,
            dropout=config.dropout,
        )
        self.interactions = SymmetricInteractionHeads(
            embed_dim=config.embed_dim,
            hidden_dim=config.interaction_hidden_dim,
            dropout=config.dropout,
        )
        self.gate = ComponentGate(
            embed_dim=config.embed_dim,
            layer_embedding_dim=config.hidden_dim,
            max_layers=config.max_layers,
            hidden_dim=config.gate_hidden_dim,
            dropout=config.dropout,
        )

    def encode(self, signatures: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        return self.encoder(signatures, **kwargs)

    def pairwise_matrices(
        self, embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return symmetric ``K x K`` retention and non-additivity matrices."""

        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape [K,d_z]")
        tasks = embeddings.shape[0]
        retention = embeddings.new_zeros((tasks, tasks))
        nonadditivity = embeddings.new_zeros((tasks, tasks))
        if tasks < 2:
            return retention, nonadditivity
        pairs = torch.triu_indices(tasks, tasks, offset=1, device=embeddings.device)
        pred_ret, pred_int = self.interactions(
            embeddings[pairs[0]], embeddings[pairs[1]]
        )
        retention[pairs[0], pairs[1]] = pred_ret
        retention[pairs[1], pairs[0]] = pred_ret
        nonadditivity[pairs[0], pairs[1]] = pred_int
        nonadditivity[pairs[1], pairs[0]] = pred_int
        return retention, nonadditivity

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "checkpoint_version": self.CHECKPOINT_VERSION,
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
        strict: bool = True,
    ) -> "FARMergeModel":
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:  # PyTorch versions before weights_only support.
            payload = torch.load(path, map_location=map_location)
        if payload.get("checkpoint_version") != cls.CHECKPOINT_VERSION:
            raise ValueError("unsupported FARMerge checkpoint version")
        model = cls(FARMergeConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=strict)
        return model
