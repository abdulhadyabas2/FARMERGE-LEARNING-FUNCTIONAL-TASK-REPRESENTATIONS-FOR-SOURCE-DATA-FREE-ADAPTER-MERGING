"""Create tensor-only development episodes for FARMerge gate meta-training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from farmerge import FunctionalProber, match_base_weight_name
from farmerge.adapters import (
    get_lora_factors,
    infer_layer_index,
    iter_lora_layers,
    load_model_and_adapters,
    parse_torch_dtype,
)
from farmerge.merging import compact_svd_from_lora, functional_contribution_ratio
from train_farmerge import load_signature
from train_lora_adapters import CausalLMCollator, StandardizedTaskDataset


def jsonl_records(path: Path) -> list[Mapping[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"empty JSONL file: {path}")
    return records


def canonical_pair(task_i: str, task_j: str) -> Tuple[str, str]:
    first, second = sorted((task_i, task_j))
    return first, second


def load_pair_targets(
    path: Optional[str],
) -> Dict[Tuple[str, str], Tuple[float, float]]:
    if path is None:
        return {}
    targets = {}
    for record in jsonl_records(Path(path)):
        pair = canonical_pair(str(record["task_i"]), str(record["task_j"]))
        targets[pair] = (
            float(record["retention_target"]),
            float(record["nonadditivity_target"]),
        )
    return targets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build FARMerge gate episodes")
    parser.add_argument("--base_model", required=True)
    parser.add_argument(
        "--adapter_bank",
        required=True,
        help="JSONL rows: task, adapter_path, validation_path, optional signature_path",
    )
    parser.add_argument("--interaction_pairs", default=None)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--min_tasks", type=int, default=2)
    parser.add_argument("--max_tasks", type=int, default=12)
    parser.add_argument("--validation_examples_per_task", type=int, default=8)
    parser.add_argument("--probe_path", default=None)
    parser.add_argument("--num_probes", type=int, default=64)
    parser.add_argument("--probe_batch_size", type=int, default=16)
    parser.add_argument("--probe_max_length", type=int, default=128)
    parser.add_argument("--activation_samples", type=int, default=256)
    parser.add_argument("--max_validation_length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--compute_device", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bank_path = Path(args.adapter_bank)
    records = [dict(record) for record in jsonl_records(bank_path)]
    tasks = [str(record.get("task", "")).strip() for record in records]
    if any(not task for task in tasks) or len(set(tasks)) != len(tasks):
        raise ValueError("adapter-bank task names must be non-empty and unique")
    if len(tasks) < args.min_tasks:
        raise ValueError("adapter bank is smaller than --min_tasks")
    if not 2 <= args.min_tasks <= args.max_tasks:
        raise ValueError("require 2 <= min_tasks <= max_tasks")
    if args.episodes <= 0 or args.validation_examples_per_task <= 0:
        raise ValueError("episodes and validation_examples_per_task must be positive")

    def resolve(value: object) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else bank_path.parent / path

    for record in records:
        if "adapter_path" not in record or "validation_path" not in record:
            raise ValueError("each adapter-bank row needs adapter_path and validation_path")
    adapter_paths = [str(resolve(record["adapter_path"]).resolve()) for record in records]
    adapter_names = [f"episode_{index:03d}" for index in range(len(records))]
    device_map = None if str(args.device_map).lower() == "none" else args.device_map
    compute_device = args.compute_device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, adapter_names = load_model_and_adapters(
        args.base_model,
        adapter_paths,
        adapter_names=adapter_names,
        device_map=device_map,
        torch_dtype=parse_torch_dtype(args.dtype),
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    prober = FunctionalProber(args.probe_path, validate_balance=args.num_probes == 64)
    signatures: Dict[str, torch.Tensor] = {}
    for record, adapter_name in zip(records, adapter_names):
        if "signature_path" in record:
            signatures[adapter_name] = load_signature(resolve(record["signature_path"]))
        else:
            print(f"Extracting signature for {record['task']}", flush=True)
            signatures[adapter_name] = prober.extract_peft_signature(
                model,
                tokenizer,
                adapter_name,
                num_probes=args.num_probes,
                max_length=args.probe_max_length,
                batch_size=args.probe_batch_size,
                output_device="cpu",
            )

    print("Sampling base module inputs once for all episodes", flush=True)
    activation_bank = prober.extract_module_input_activations(
        model,
        tokenizer,
        num_probes=args.num_probes,
        max_length=args.probe_max_length,
        batch_size=args.probe_batch_size,
        samples_per_module=args.activation_samples,
        seed=args.seed,
        disable_adapters=True,
    )
    datasets = [
        StandardizedTaskDataset(
            resolve(record["validation_path"]), tokenizer, args.max_validation_length
        )
        for record in records
    ]
    collator = CausalLMCollator(tokenizer.pad_token_id)
    pair_targets = load_pair_targets(args.interaction_pairs)

    # Convert wrapped PEFT base-layer parameter names back to the names exposed
    # by a clean AutoModelForCausalLM loaded in train_farmerge.py.
    base_parameter_names = {
        name.replace(".base_layer.weight", ".weight")
        for name, _ in model.get_base_model().named_parameters()
        if ".lora_" not in name
    }
    print("Canonicalizing the adapter bank once", flush=True)
    component_modules: Dict[str, Mapping[str, Any]] = {}
    for module_name, module in iter_lora_layers(model):
        if module_name not in activation_bank:
            raise KeyError(f"missing base activations for {module_name}")
        parameter_name = match_base_weight_name(module_name, sorted(base_parameter_names))
        if parameter_name in component_modules:
            raise KeyError(f"multiple PEFT modules map to {parameter_name}")
        activations = activation_bank[module_name].to(compute_device, dtype=torch.float32)
        left_bank, right_bank, gamma_bank = [], [], []
        for adapter_name in adapter_names:
            b_factor, a_factor, scaling = get_lora_factors(module, adapter_name)
            decomposition = compact_svd_from_lora(
                b_factor.to(compute_device),
                a_factor.to(compute_device),
                scaling,
            )
            left_bank.append(
                (decomposition.u * decomposition.s.unsqueeze(0)).T.detach().cpu()
            )
            right_bank.append(decomposition.v.T.detach().cpu())
            gamma_bank.append(
                functional_contribution_ratio(decomposition, activations).detach().cpu()
            )
        component_modules[parameter_name] = {
            "left": left_bank,
            "right": right_bank,
            "gamma": gamma_bank,
            "layer_index": infer_layer_index(module_name),
        }

    rng = random.Random(args.seed)
    episode_records = []
    upper_tasks = min(args.max_tasks, len(tasks))
    for episode_index in range(args.episodes):
        task_count = rng.randint(args.min_tasks, upper_tasks)
        selected_indices = sorted(rng.sample(range(len(tasks)), task_count))
        selected_tasks = [tasks[index] for index in selected_indices]
        validation_batches = []
        for index in selected_indices:
            dataset = datasets[index]
            sample_count = min(args.validation_examples_per_task, len(dataset))
            chosen = rng.sample(range(len(dataset)), sample_count)
            validation_batches.append(collator([dataset[position] for position in chosen]))

        retention_targets = torch.zeros(task_count, task_count)
        nonadditivity_targets = torch.zeros(task_count, task_count)
        pair_mask = torch.zeros(task_count, task_count, dtype=torch.bool)
        for i in range(task_count):
            for j in range(i + 1, task_count):
                pair = canonical_pair(selected_tasks[i], selected_tasks[j])
                if pair not in pair_targets:
                    continue
                retention, nonadditivity = pair_targets[pair]
                retention_targets[i, j] = retention_targets[j, i] = retention
                nonadditivity_targets[i, j] = nonadditivity_targets[j, i] = nonadditivity
                pair_mask[i, j] = pair_mask[j, i] = True

        has_pair_targets = bool(pair_mask.any().item())
        episode_records.append(
            {
                "task_indices": selected_indices,
                "validation_batches": validation_batches,
                "retention_targets": retention_targets if has_pair_targets else None,
                "nonadditivity_targets": (
                    nonadditivity_targets if has_pair_targets else None
                ),
                "pair_mask": pair_mask if has_pair_targets else None,
            }
        )
        print(
            f"Built episode {episode_index + 1}/{args.episodes} with K={task_count}",
            flush=True,
        )

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 2,
            "base_model": args.base_model,
            "revision": args.revision,
            "task_names": tasks,
            "component_bank": {
                "signatures": torch.stack([signatures[name] for name in adapter_names]),
                "modules": component_modules,
            },
            "episodes": episode_records,
        },
        output_path,
    )
    print(f"Gate episode bundle: {output_path}")


if __name__ == "__main__":
    main()
