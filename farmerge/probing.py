"""Functional activation probing for FARMerge.

The default probe file is the balanced 64-item dictionary used by the paper.
No synthetic probes are created when the file is missing.
"""

from __future__ import annotations

import hashlib
import json
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import torch


@dataclass(frozen=True)
class Probe:
    probe_id: str
    category: str
    prompt: str


class _ActivationReservoir:
    """Deterministic per-module reservoir sampler stored on CPU."""

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity <= 0:
            raise ValueError("activation reservoir capacity must be positive")
        self.capacity = capacity
        self.seen = 0
        self.rows: List[torch.Tensor] = []
        self.rng = random.Random(seed)

    def add(self, values: torch.Tensor) -> None:
        values = values.detach().to(device="cpu", dtype=torch.float32)
        for row in values:
            self.seen += 1
            if len(self.rows) < self.capacity:
                self.rows.append(row.clone())
                continue
            position = self.rng.randrange(self.seen)
            if position < self.capacity:
                self.rows[position] = row.clone()

    def tensor(self) -> torch.Tensor:
        if not self.rows:
            raise RuntimeError("no activations were captured for a target module")
        return torch.stack(self.rows, dim=0)


class FunctionalProber:
    """Extract token-averaged residual hidden states and module inputs."""

    EXPECTED_BALANCED_COUNTS = {
        "general_instruction": 16,
        "factual_context": 16,
        "math_algorithmic": 16,
        "code_logic": 16,
    }

    def __init__(
        self,
        probe_path: Optional[str | Path] = None,
        validate_balance: bool = True,
    ) -> None:
        if probe_path is None:
            probe_path = (
                Path(__file__).resolve().parent.parent
                / "data"
                / "probes"
                / "probe_dictionary_64.json"
            )
        self.probe_path = Path(probe_path)
        self.probes = self._load_probes(self.probe_path)
        if validate_balance:
            self._validate_balanced_dictionary()

    @staticmethod
    def _load_probes(path: Path) -> List[Probe]:
        if not path.exists():
            raise FileNotFoundError(f"probe dictionary not found: {path}")
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload["probes"] if isinstance(payload, dict) and "probes" in payload else payload
        if not isinstance(records, list) or not records:
            raise ValueError("probe dictionary must contain a non-empty JSON list")
        probes: List[Probe] = []
        for index, record in enumerate(records):
            prompt = str(record.get("prompt", "")).strip()
            category = str(record.get("category", "")).strip()
            if not prompt or not category:
                raise ValueError(f"probe {index} is missing prompt or category")
            probe_id = str(record.get("probe_id", record.get("id", f"probe_{index:04d}")))
            probes.append(Probe(probe_id=probe_id, category=category, prompt=prompt))
        return probes

    def _validate_balanced_dictionary(self) -> None:
        counts: Dict[str, int] = {}
        for probe in self.probes:
            counts[probe.category] = counts.get(probe.category, 0) + 1
        missing = {
            category: expected
            for category, expected in self.EXPECTED_BALANCED_COUNTS.items()
            if counts.get(category, 0) < expected
        }
        unexpected = sorted(set(counts) - set(self.EXPECTED_BALANCED_COUNTS))
        if missing or unexpected:
            raise ValueError(
                "the paper checkpoint expects all four probe categories with at least "
                "16 prompts each and no unknown categories; "
                f"observed category counts: {counts}"
            )

    def get_probes(self, limit: Optional[int] = None) -> List[Probe]:
        """Return a deterministic category-balanced prefix.

        Probe files may group records by category (the legacy 512-item file
        does).  Slicing such a file would silently select only general
        instructions.  We instead interleave categories in the locked order,
        preserving the original order within each category.  When ``limit`` is
        not divisible by four, the first categories receive one extra item.
        """

        if limit is None:
            limit = len(self.probes)
        if limit <= 0:
            raise ValueError("at least one probe is required")
        if limit > len(self.probes):
            raise ValueError(
                f"requested {limit} probes, but the dictionary contains {len(self.probes)}"
            )

        categories = tuple(self.EXPECTED_BALANCED_COUNTS)
        grouped = {
            category: [probe for probe in self.probes if probe.category == category]
            for category in categories
        }
        if any(not grouped[category] for category in categories):
            # Official TaDA pair probes may be a single domain-specific or
            # general category.  Their ordering is part of that baseline's
            # input contract; balancing applies only to FARMerge dictionaries
            # containing all four locked categories.
            return list(self.probes[:limit])

        selected: List[Probe] = []
        cursors = {category: 0 for category in categories}
        while len(selected) < limit:
            progressed = False
            for category in categories:
                cursor = cursors[category]
                if cursor < len(grouped[category]):
                    selected.append(grouped[category][cursor])
                    cursors[category] += 1
                    progressed = True
                    if len(selected) == limit:
                        break
            if not progressed:
                break
        if len(selected) != limit:
            raise ValueError(
                f"could select only {len(selected)} category-balanced probes out of {limit} requested"
            )
        return selected

    def get_probe_prompts(self, limit: Optional[int] = None) -> List[str]:
        return [probe.prompt for probe in self.get_probes(limit=limit)]

    @staticmethod
    def _model_device(model: torch.nn.Module) -> torch.device:
        try:
            return next(model.parameters()).device
        except StopIteration as exc:
            raise ValueError("model has no parameters") from exc

    @staticmethod
    def _prepare_tokenizer(tokenizer: object) -> None:
        if getattr(tokenizer, "pad_token_id", None) is None:
            eos_token = getattr(tokenizer, "eos_token", None)
            if eos_token is None:
                raise ValueError("tokenizer must define pad_token or eos_token")
            tokenizer.pad_token = eos_token

    @staticmethod
    def _pooled_hidden_states(output: object, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = getattr(output, "hidden_states", None)
        if hidden_states is None or len(hidden_states) < 2:
            raise RuntimeError("model output did not include transformer hidden states")
        mask = attention_mask.unsqueeze(-1)
        denominator = mask.sum(dim=1).clamp_min(1)
        pooled = [
            (state * mask).sum(dim=1) / denominator
            for state in hidden_states[1:]
        ]
        return torch.stack(pooled, dim=0)  # [L,B,d]

    def _extract_signature_batches(
        self,
        tokenizer: object,
        base_forward: Callable[[Mapping[str, torch.Tensor]], object],
        adapted_forward: Callable[[Mapping[str, torch.Tensor]], object],
        device: torch.device,
        num_probes: int,
        max_length: int,
        batch_size: int,
        output_device: str | torch.device,
    ) -> torch.Tensor:
        prompts = self.get_probe_prompts(limit=num_probes)
        layer_batches: List[torch.Tensor] = []
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            encoded = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                base_output = base_forward(encoded)
                adapted_output = adapted_forward(encoded)
            base_states = self._pooled_hidden_states(base_output, encoded["attention_mask"])
            adapted_states = self._pooled_hidden_states(adapted_output, encoded["attention_mask"])
            if base_states.shape != adapted_states.shape:
                raise ValueError("base and adapted hidden-state shapes differ")
            layer_batches.append((adapted_states - base_states).to(output_device, dtype=torch.float32))
        return torch.cat(layer_batches, dim=1)  # [L,N,d]

    def extract_residual_signature(
        self,
        base_model: torch.nn.Module,
        adapter_model: torch.nn.Module,
        tokenizer: object,
        num_probes: int = 64,
        max_length: int = 128,
        batch_size: int = 16,
        output_device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Extract ``h(base+adapter)-h(base)`` using separate model objects."""

        self._prepare_tokenizer(tokenizer)
        device = self._model_device(adapter_model)
        base_training, adapted_training = base_model.training, adapter_model.training
        base_model.eval()
        adapter_model.eval()

        def base_forward(inputs: Mapping[str, torch.Tensor]) -> object:
            return base_model(**inputs, output_hidden_states=True, use_cache=False)

        def adapted_forward(inputs: Mapping[str, torch.Tensor]) -> object:
            return adapter_model(**inputs, output_hidden_states=True, use_cache=False)

        try:
            return self._extract_signature_batches(
                tokenizer,
                base_forward,
                adapted_forward,
                device,
                num_probes,
                max_length,
                batch_size,
                output_device,
            )
        finally:
            base_model.train(base_training)
            adapter_model.train(adapted_training)

    def extract_peft_signature(
        self,
        peft_model: torch.nn.Module,
        tokenizer: object,
        adapter_name: str,
        num_probes: int = 64,
        max_length: int = 128,
        batch_size: int = 16,
        output_device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Extract a signature from one multi-adapter ``PeftModel``."""

        if not hasattr(peft_model, "set_adapter") or not hasattr(peft_model, "disable_adapter"):
            raise TypeError("extract_peft_signature requires a PEFT model")
        if adapter_name not in getattr(peft_model, "peft_config", {}):
            raise KeyError(f"adapter is not loaded: {adapter_name}")
        self._prepare_tokenizer(tokenizer)
        device = self._model_device(peft_model)
        was_training = peft_model.training
        peft_model.eval()

        def base_forward(inputs: Mapping[str, torch.Tensor]) -> object:
            with peft_model.disable_adapter():
                return peft_model(**inputs, output_hidden_states=True, use_cache=False)

        def adapted_forward(inputs: Mapping[str, torch.Tensor]) -> object:
            peft_model.set_adapter(adapter_name)
            return peft_model(**inputs, output_hidden_states=True, use_cache=False)

        try:
            return self._extract_signature_batches(
                tokenizer,
                base_forward,
                adapted_forward,
                device,
                num_probes,
                max_length,
                batch_size,
                output_device,
            )
        finally:
            peft_model.train(was_training)

    def extract_pair_merged_signature(
        self,
        peft_model: torch.nn.Module,
        tokenizer: object,
        adapter_i: str,
        adapter_j: str,
        temporary_name: str = "__farmerge_pair__",
        num_probes: int = 64,
        max_length: int = 128,
        batch_size: int = 16,
        output_device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Measure the true residual of ``0.5*Delta_i + 0.5*Delta_j``.

        PEFT's concatenation combination represents the weighted sum exactly
        (at temporary rank ``r_i+r_j``), avoiding the cross terms introduced by
        naively averaging A and B factors separately.
        """

        required = ("add_weighted_adapter", "delete_adapter")
        if any(not hasattr(peft_model, name) for name in required):
            raise TypeError("the installed PEFT version lacks weighted-adapter support")
        if temporary_name in getattr(peft_model, "peft_config", {}):
            raise ValueError(f"temporary adapter already exists: {temporary_name}")
        peft_model.add_weighted_adapter(
            adapters=[adapter_i, adapter_j],
            weights=[0.5, 0.5],
            adapter_name=temporary_name,
            combination_type="cat",
        )
        try:
            return self.extract_peft_signature(
                peft_model,
                tokenizer,
                temporary_name,
                num_probes=num_probes,
                max_length=max_length,
                batch_size=batch_size,
                output_device=output_device,
            )
        finally:
            peft_model.delete_adapter(temporary_name)

    @staticmethod
    def _stable_seed(name: str, seed: int) -> int:
        digest = hashlib.sha256(name.encode("utf-8")).digest()
        return seed ^ int.from_bytes(digest[:8], "little")

    def extract_module_input_activations(
        self,
        model: torch.nn.Module,
        tokenizer: object,
        target_module_names: Optional[Sequence[str]] = None,
        target_module_suffixes: Optional[Sequence[str]] = None,
        num_probes: int = 64,
        max_length: int = 128,
        batch_size: int = 16,
        samples_per_module: int = 256,
        seed: int = 42,
        disable_adapters: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Capture a bounded sample of base-model inputs for Eq. 11.

        Reservoir sampling keeps memory bounded while retaining token-level
        activations. Module names match ``model.named_modules()`` and are used by
        the PEFT merge engine without fuzzy remapping.
        """

        self._prepare_tokenizer(tokenizer)
        exact = set(target_module_names or [])
        suffixes = tuple(target_module_suffixes or ())
        selected: Dict[str, torch.nn.Module] = {}
        for name, module in model.named_modules():
            is_lora_layer = hasattr(module, "lora_A") and hasattr(module, "lora_B")
            if exact and name in exact:
                selected[name] = module
            elif suffixes and name.endswith(suffixes):
                selected[name] = module
            elif not exact and not suffixes and is_lora_layer:
                selected[name] = module
        if not selected:
            raise ValueError("no target modules matched for activation extraction")

        reservoirs = {
            name: _ActivationReservoir(samples_per_module, self._stable_seed(name, seed))
            for name in selected
        }
        current_mask: Dict[str, Optional[torch.Tensor]] = {"value": None}

        def make_hook(name: str) -> Callable[..., None]:
            def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                values = inputs[0]
                if values.ndim == 2:
                    rows = values
                elif values.ndim >= 3:
                    rows = values.reshape(-1, values.shape[-1])
                    mask = current_mask["value"]
                    if mask is not None and mask.numel() == values.shape[0] * values.shape[1]:
                        rows = rows[mask.reshape(-1).bool()]
                else:
                    return
                reservoirs[name].add(rows)

            return hook

        handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in selected.items()]
        prompts = self.get_probe_prompts(limit=num_probes)
        device = self._model_device(model)
        was_training = model.training
        model.eval()
        context_factory = model.disable_adapter if disable_adapters and hasattr(model, "disable_adapter") else nullcontext
        try:
            with context_factory(), torch.inference_mode():
                for start in range(0, len(prompts), batch_size):
                    encoded = tokenizer(
                        prompts[start : start + batch_size],
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    encoded = {key: value.to(device) for key, value in encoded.items()}
                    current_mask["value"] = encoded.get("attention_mask")
                    model(**encoded, use_cache=False)
        finally:
            current_mask["value"] = None
            for handle in handles:
                handle.remove()
            model.train(was_training)
        return {name: reservoir.tensor() for name, reservoir in reservoirs.items()}
