"""PEFT adapter loading, validation, factor extraction, and serialization."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    path: str


def adapter_name_from_path(path: str, index: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(path).name).strip("_.-")
    return f"adapter_{index:02d}_{stem or 'unnamed'}"


def parse_torch_dtype(value: str) -> torch.dtype:
    choices = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    try:
        return choices[value.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {value}") from exc


def load_model_and_adapters(
    base_model_name_or_path: str,
    adapter_paths: Sequence[str],
    adapter_names: Optional[Sequence[str]] = None,
    device_map: Optional[str] = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    revision: Optional[str] = None,
    trust_remote_code: bool = False,
) -> Tuple[torch.nn.Module, object, Sequence[str]]:
    """Load one base model and all source LoRAs into a single PEFT model."""

    if len(adapter_paths) < 2:
        raise ValueError("FARMerge requires at least two source adapters")
    if adapter_names is None:
        names = [adapter_name_from_path(path, index) for index, path in enumerate(adapter_paths)]
    else:
        names = list(adapter_names)
        if len(names) != len(adapter_paths):
            raise ValueError("adapter_names and adapter_paths must have equal lengths")
    if len(set(names)) != len(names):
        raise ValueError("adapter names must be unique")

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers and peft are required for adapter merging") from exc

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name_or_path,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        revision=revision,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    model = PeftModel.from_pretrained(
        base_model,
        adapter_paths[0],
        adapter_name=names[0],
        is_trainable=False,
    )
    for name, path in zip(names[1:], adapter_paths[1:]):
        model.load_adapter(path, adapter_name=name, is_trainable=False)
    validate_adapter_bank(model, names)
    declared_base = str(
        getattr(model.peft_config[names[0]], "base_model_name_or_path", "") or ""
    ).rstrip("/\\")
    requested_base = str(base_model_name_or_path).rstrip("/\\")
    if declared_base and declared_base != requested_base:
        declared_path, requested_path = Path(declared_base), Path(requested_base)
        same_local_path = (
            declared_path.exists()
            and requested_path.exists()
            and declared_path.resolve() == requested_path.resolve()
        )
        if not same_local_path:
            raise ValueError(
                "adapter bank declares base model "
                f"{declared_base!r}, but --base_model is {requested_base!r}"
            )
    return model, tokenizer, names


def _normalise_target_modules(value: object) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(sorted(str(item) for item in value))


def validate_adapter_bank(model: torch.nn.Module, adapter_names: Sequence[str]) -> None:
    """Reject mixed or unsupported adapter banks before any expensive probing."""

    configs = getattr(model, "peft_config", {})
    missing = [name for name in adapter_names if name not in configs]
    if missing:
        raise KeyError(f"adapters are not loaded: {missing}")
    reference = configs[adapter_names[0]]
    fields = ("peft_type", "task_type", "r", "lora_alpha", "base_model_name_or_path")
    for name in adapter_names:
        config = configs[name]
        for field in fields:
            if getattr(config, field, None) != getattr(reference, field, None):
                raise ValueError(f"adapter {name} differs in {field}")
        if _normalise_target_modules(getattr(config, "target_modules", None)) != _normalise_target_modules(
            getattr(reference, "target_modules", None)
        ):
            raise ValueError(f"adapter {name} targets a different module set")
        if bool(getattr(config, "use_dora", False)):
            raise ValueError("DoRA adapters are not supported by the paper's LoRA formulation")
        if bool(getattr(config, "use_rslora", False)):
            raise ValueError("rank-stabilized LoRA must be converted to standard LoRA before FARMerge")
        if str(getattr(config, "bias", "none")).lower() != "none":
            raise ValueError("LoRA bias updates are outside the paper method; use bias='none'")
        if getattr(config, "modules_to_save", None):
            raise ValueError("modules_to_save cannot be represented by FARMerge's LoRA synthesis")
        if getattr(config, "target_parameters", None):
            raise ValueError("target_parameters adapters are not supported; use linear target_modules")
        if getattr(config, "rank_pattern", None) or getattr(config, "alpha_pattern", None):
            raise ValueError("per-module rank/alpha patterns violate the standardized adapter bank")


def iter_lora_layers(model: torch.nn.Module) -> Iterator[Tuple[str, torch.nn.Module]]:
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            yield name, module


def get_lora_factors(
    module: torch.nn.Module,
    adapter_name: str,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Return ``B``, ``A``, and PEFT scaling for a standard linear LoRA."""

    if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
        raise KeyError(f"adapter {adapter_name} is absent from a target module")
    lora_a = module.lora_A[adapter_name]
    lora_b = module.lora_B[adapter_name]
    if not hasattr(lora_a, "weight") or not hasattr(lora_b, "weight"):
        raise TypeError("only linear LoRA A/B modules are supported")
    scaling_obj = getattr(module, "scaling", {})
    scaling = float(scaling_obj[adapter_name]) if isinstance(scaling_obj, Mapping) else float(scaling_obj)
    return lora_b.weight, lora_a.weight, scaling


_LAYER_PATTERNS = (
    re.compile(r"(?:^|\.)(?:layers|blocks|block|h)\.(\d+)(?:\.|$)"),
    re.compile(r"(?:^|\.)layer\.(\d+)(?:\.|$)"),
)


def infer_layer_index(module_name: str) -> int:
    for pattern in _LAYER_PATTERNS:
        match = pattern.search(module_name)
        if match:
            return int(match.group(1))
    raise ValueError(
        f"cannot infer transformer depth from module name {module_name!r}; "
        "supply a model-specific module mapping"
    )


def install_merged_adapter(
    model: torch.nn.Module,
    source_adapter: str,
    merged_factors: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    target_rank: int,
    merged_name: str = "farmerge",
) -> None:
    """Add a rank-matched PEFT adapter and copy merged ``(B,A)`` factors into it."""

    if merged_name in getattr(model, "peft_config", {}):
        raise ValueError(f"adapter name already exists: {merged_name}")
    config = copy.deepcopy(model.peft_config[source_adapter])
    config.r = target_rank
    config.lora_alpha = target_rank  # Runtime scaling is exactly one.
    config.rank_pattern = {}
    config.alpha_pattern = {}
    config.inference_mode = True
    if hasattr(config, "use_rslora"):
        config.use_rslora = False
    if hasattr(config, "use_dora"):
        config.use_dora = False
    model.add_adapter(merged_name, config)

    modules = dict(iter_lora_layers(model))
    missing = sorted(set(merged_factors) - set(modules))
    if missing:
        raise KeyError(f"merged factors reference unknown modules: {missing[:3]}")
    expected = {name for name, module in modules.items() if merged_name in module.lora_A}
    omitted = sorted(expected - set(merged_factors))
    if omitted:
        raise KeyError(f"no merged factors were produced for modules: {omitted[:3]}")

    with torch.no_grad():
        for name, (b_star, a_star) in merged_factors.items():
            module = modules[name]
            target_a = module.lora_A[merged_name].weight
            target_b = module.lora_B[merged_name].weight
            if target_a.shape != a_star.shape or target_b.shape != b_star.shape:
                raise ValueError(
                    f"factor shape mismatch for {name}: expected B{tuple(target_b.shape)} "
                    f"A{tuple(target_a.shape)}, got B{tuple(b_star.shape)} A{tuple(a_star.shape)}"
                )
            target_a.copy_(a_star.to(device=target_a.device, dtype=target_a.dtype))
            target_b.copy_(b_star.to(device=target_b.device, dtype=target_b.dtype))
            if isinstance(getattr(module, "scaling", None), Mapping):
                module.scaling[merged_name] = 1.0
    model.set_adapter(merged_name)


def save_selected_adapter(
    model: torch.nn.Module,
    output_dir: str | Path,
    adapter_name: str = "farmerge",
    safe_serialization: bool = True,
) -> Path:
    """Save only the merged adapter and return its actual PEFT directory."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        output_dir,
        selected_adapters=[adapter_name],
        safe_serialization=safe_serialization,
    )
    nested = output_dir / adapter_name
    return nested if nested.exists() else output_dir
