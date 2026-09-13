"""Train FARMerge's interaction predictor and episodic component gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from farmerge.adapters import parse_torch_dtype
from farmerge.encoder import FARMergeConfig, FARMergeModel
from farmerge.training import (
    FARMergeMetaTrainer,
    GateEpisode,
    GateEpisodeBank,
    InteractionDataset,
    InteractionTrainingConfig,
    ModuleComponents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Meta-train a FARMerge checkpoint")
    parser.add_argument("--train_pairs", default=None, help="JSONL measured-pair manifest")
    parser.add_argument("--validation_pairs", default=None)
    parser.add_argument("--gate_episodes", default=None, help="Tensor-only .pt episode bundle")
    parser.add_argument("--gate_validation_episodes", default=None)
    parser.add_argument("--base_model", default=None, help="Required with --gate_episodes")
    parser.add_argument("--output_checkpoint", required=True)
    parser.add_argument("--history_file", default=None)
    parser.add_argument("--resume_checkpoint", default=None)
    parser.add_argument("--input_dim", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--transformer_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--max_layers", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lambda_interference", type=float, default=0.5)
    parser.add_argument("--gate_epochs", type=int, default=20)
    parser.add_argument("--lambda_sparse", type=float, default=1e-4)
    parser.add_argument("--target_rank", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def safe_torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_signature(path: str | Path) -> torch.Tensor:
    payload = safe_torch_load(path)
    if isinstance(payload, Mapping):
        payload = payload.get("signature", payload.get("tensor"))
    if not isinstance(payload, torch.Tensor):
        raise ValueError(f"signature file does not contain a tensor: {path}")
    if payload.ndim != 3:
        raise ValueError(f"signature must have shape [L,N,d]: {path}")
    return payload.float()


def load_interaction_dataset(manifest_path: str | Path) -> InteractionDataset:
    manifest_path = Path(manifest_path)
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"empty interaction manifest: {manifest_path}")

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else manifest_path.parent / path

    return InteractionDataset(
        signature_i=[load_signature(resolve(record["signature_i"])) for record in records],
        signature_j=[load_signature(resolve(record["signature_j"])) for record in records],
        retention=[float(record["retention_target"]) for record in records],
        nonadditivity=[float(record["nonadditivity_target"]) for record in records],
    )


def load_gate_episodes(path: str | Path) -> Sequence[GateEpisode]:
    payload = safe_torch_load(path)
    if isinstance(payload, Mapping) and int(payload.get("format_version", 1)) == 2:
        component_bank = payload.get("component_bank")
        records = payload.get("episodes")
        if not isinstance(component_bank, Mapping) or not isinstance(records, list):
            raise ValueError("invalid de-duplicated gate episode bundle")
        return GateEpisodeBank(
            signatures=component_bank["signatures"],
            modules=component_bank["modules"],
            episode_records=records,
        )
    records = payload.get("episodes") if isinstance(payload, Mapping) else payload
    if not isinstance(records, list) or not records:
        raise ValueError("gate episode bundle must contain a non-empty 'episodes' list")
    episodes = []
    for record in records:
        modules = {
            name: ModuleComponents(
                left=value["left"],
                right=value["right"],
                gate_indices=value["gate_indices"],
            )
            for name, value in record["modules"].items()
        }
        episode = GateEpisode(
            signatures=record["signatures"],
            gamma=record["gamma"],
            rho=record["rho"],
            adapter_index=record["adapter_index"],
            layer_index=record["layer_index"],
            modules=modules,
            validation_batches=record["validation_batches"],
            retention_targets=record.get("retention_targets"),
            nonadditivity_targets=record.get("nonadditivity_targets"),
            pair_mask=record.get("pair_mask"),
        )
        episode.validate()
        episodes.append(episode)
    return episodes


def load_base_model(args: argparse.Namespace) -> torch.nn.Module:
    if not args.base_model:
        raise ValueError("--base_model is required with --gate_episodes")
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("transformers is required for gate meta-training") from exc
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.revision,
        torch_dtype=parse_torch_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
    )
    model.config.use_cache = False
    return model


def main() -> None:
    args = parse_args()
    if not args.train_pairs and not args.gate_episodes:
        raise ValueError("provide --train_pairs and/or --gate_episodes")
    if args.resume_checkpoint:
        model = FARMergeModel.load_checkpoint(args.resume_checkpoint, map_location=args.device)
    else:
        if args.input_dim is None:
            raise ValueError("--input_dim is required for a new checkpoint")
        model = FARMergeModel(
            FARMergeConfig(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                embed_dim=args.embed_dim,
                transformer_layers=args.transformer_layers,
                num_heads=args.num_heads,
                max_layers=args.max_layers,
                dropout=args.dropout,
            )
        )
    trainer = FARMergeMetaTrainer(model, device=args.device)
    history: dict[str, object] = {}

    if args.train_pairs:
        train_dataset = load_interaction_dataset(args.train_pairs)
        validation_dataset = (
            load_interaction_dataset(args.validation_pairs) if args.validation_pairs else None
        )
        history["interaction_training"] = trainer.fit_interactions(
            train_dataset,
            validation_dataset,
            InteractionTrainingConfig(
                learning_rate=args.learning_rate,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lambda_interference=args.lambda_interference,
            ),
        )

    if args.gate_episodes:
        base_model = load_base_model(args)
        history["gate_training"] = trainer.fit_gate(
            base_model,
            load_gate_episodes(args.gate_episodes),
            validation_episodes=(
                load_gate_episodes(args.gate_validation_episodes)
                if args.gate_validation_episodes
                else None
            ),
            epochs=args.gate_epochs,
            learning_rate=args.learning_rate,
            target_rank=args.target_rank,
            lambda_sparse=args.lambda_sparse,
        )

    model.save_checkpoint(args.output_checkpoint)
    history_path = Path(args.history_file or f"{args.output_checkpoint}.history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Checkpoint: {args.output_checkpoint}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
