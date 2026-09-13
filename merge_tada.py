"""Run official pairwise TaDA or the explicitly labelled K-way extension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from farmerge.adapters import (
    install_merged_adapter,
    load_model_and_adapters,
    parse_torch_dtype,
    save_selected_adapter,
)
from farmerge.probing import FunctionalProber
from farmerge.tada import TADAConfig, TADAKWaySynthesizer, TADAPairSynthesizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("pair", "kway"), required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapters", nargs="+", required=True)
    parser.add_argument("--adapter_names", nargs="+", default=None)
    parser.add_argument("--output_dir", default="./merged_tada")
    parser.add_argument("--merged_name", default="tada")
    parser.add_argument("--target_rank", type=int, default=16)
    parser.add_argument("--probe_path", default=None, help="Balanced generic probes for kway")
    parser.add_argument("--domain_probe_path", default=None, help="Domain probes for pair TaDA")
    parser.add_argument("--general_probe_path", default=None, help="General probes for pair TaDA")
    parser.add_argument("--num_probes", type=int, default=32)
    parser.add_argument("--probe_batch_size", type=int, default=16)
    parser.add_argument("--probe_max_length", type=int, default=128)
    parser.add_argument("--activation_samples", type=int, default=256)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--overlap_threshold", type=float, default=0.10)
    parser.add_argument("--overlap_mix", type=float, default=0.50)
    parser.add_argument("--utility_threshold", type=float, default=0.15)
    parser.add_argument("--utility_temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--compute_device", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--unsafe_serialization", action="store_true")
    return parser.parse_args()


def activation_bank(
    prober: FunctionalProber,
    model: torch.nn.Module,
    tokenizer: object,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    return prober.extract_module_input_activations(
        model,
        tokenizer,
        num_probes=args.num_probes,
        max_length=args.probe_max_length,
        batch_size=args.probe_batch_size,
        samples_per_module=args.activation_samples,
        seed=args.seed,
        disable_adapters=True,
    )


def main() -> None:
    args = parse_args()
    if args.variant == "pair" and len(args.adapters) != 2:
        raise ValueError("official TaDA requires exactly two adapters: task first, domain second")
    if args.variant == "pair" and (not args.domain_probe_path or not args.general_probe_path):
        raise ValueError("pair TaDA requires --domain_probe_path and --general_probe_path")
    compute_device = args.compute_device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_map = None if str(args.device_map).lower() == "none" else args.device_map
    model, tokenizer, adapter_names = load_model_and_adapters(
        args.base_model,
        args.adapters,
        adapter_names=args.adapter_names,
        device_map=device_map,
        torch_dtype=parse_torch_dtype(args.dtype),
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    config = TADAConfig(
        target_rank=args.target_rank,
        beta=args.beta,
        overlap_threshold=args.overlap_threshold,
        overlap_mix=args.overlap_mix,
        utility_threshold=args.utility_threshold,
        utility_temperature=args.utility_temperature,
    )
    if args.variant == "pair":
        domain_bank = activation_bank(
            FunctionalProber(args.domain_probe_path, validate_balance=False),
            model,
            tokenizer,
            args,
        )
        general_bank = activation_bank(
            FunctionalProber(args.general_probe_path, validate_balance=False),
            model,
            tokenizer,
            args,
        )
        result = TADAPairSynthesizer(config, compute_device).merge(
            model,
            adapter_names[0],
            adapter_names[1],
            domain_bank,
            general_bank,
        )
    else:
        prober = FunctionalProber(args.probe_path, validate_balance=args.num_probes == 64)
        result = TADAKWaySynthesizer(config, compute_device).merge(
            model,
            adapter_names,
            activation_bank(prober, model, tokenizer, args),
        )
    install_merged_adapter(
        model,
        source_adapter=adapter_names[0],
        merged_factors=result.factors,
        target_rank=args.target_rank,
        merged_name=args.merged_name,
    )
    adapter_dir = save_selected_adapter(
        model,
        args.output_dir,
        adapter_name=args.merged_name,
        safe_serialization=not args.unsafe_serialization,
    )
    report = result.json_summary()
    report["base_model"] = args.base_model
    report["output_adapter"] = str(adapter_dir.resolve())
    report_path = Path(args.output_dir) / "tada_audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Merged adapter: {adapter_dir}")
    print(f"Audit report: {report_path}")


if __name__ == "__main__":
    main()
