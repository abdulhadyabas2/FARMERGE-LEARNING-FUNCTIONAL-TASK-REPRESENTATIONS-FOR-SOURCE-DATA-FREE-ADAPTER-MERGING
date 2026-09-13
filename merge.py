"""Command-line merge-time inference for the FARMerge paper method."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from farmerge import FARMergeModel, FARMergeSynthesizer, FunctionalProber
from farmerge.adapters import (
    install_merged_adapter,
    load_model_and_adapters,
    parse_torch_dtype,
    save_selected_adapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a compatible LoRA bank using a trained FARMerge checkpoint"
    )
    parser.add_argument("--base_model", required=True, help="Exact base checkpoint for all adapters")
    parser.add_argument("--adapters", nargs="+", required=True, help="Source PEFT adapter paths")
    parser.add_argument("--adapter_names", nargs="+", default=None)
    parser.add_argument("--farmerge_checkpoint", required=True, help="Meta-trained FARMerge .pt file")
    parser.add_argument("--output_dir", default="./merged_farmerge")
    parser.add_argument("--merged_name", default="farmerge")
    parser.add_argument("--target_rank", type=int, default=16)
    parser.add_argument(
        "--probe_path",
        default=None,
        help="Balanced probe_dictionary_64.json; repository default is used when omitted",
    )
    parser.add_argument("--num_probes", type=int, default=64)
    parser.add_argument("--probe_batch_size", type=int, default=16)
    parser.add_argument("--probe_max_length", type=int, default=128)
    parser.add_argument("--activation_samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto", help="Transformers device_map or 'none'")
    parser.add_argument(
        "--compute_device",
        default=None,
        help="Device for the learned encoder and compact SVD; defaults to CUDA when available",
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--unsafe_serialization", action="store_true")
    return parser.parse_args()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    compute_device = args.compute_device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_map = None if str(args.device_map).lower() == "none" else args.device_map
    model, tokenizer, adapter_names = load_model_and_adapters(
        base_model_name_or_path=args.base_model,
        adapter_paths=args.adapters,
        adapter_names=args.adapter_names,
        device_map=device_map,
        torch_dtype=parse_torch_dtype(args.dtype),
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    learned_model = FARMergeModel.load_checkpoint(
        args.farmerge_checkpoint,
        map_location=compute_device,
    ).to(compute_device)
    learned_model.eval()
    prober = FunctionalProber(args.probe_path, validate_balance=args.num_probes == 64)

    signatures = {}
    for adapter_name in adapter_names:
        print(f"Extracting functional signature: {adapter_name}", flush=True)
        signatures[adapter_name] = prober.extract_peft_signature(
            model,
            tokenizer,
            adapter_name,
            num_probes=args.num_probes,
            max_length=args.probe_max_length,
            batch_size=args.probe_batch_size,
            output_device="cpu",
        )
    first_signature = signatures[adapter_names[0]]
    if first_signature.shape[-1] != learned_model.config.input_dim:
        raise ValueError(
            f"checkpoint expects hidden width {learned_model.config.input_dim}, "
            f"but the base model produced {first_signature.shape[-1]}"
        )

    print("Sampling base-model module inputs for component utility", flush=True)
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
    synthesizer = FARMergeSynthesizer(
        target_rank=args.target_rank,
        compute_device=compute_device,
    )
    print("Predicting interactions and synthesizing fixed-rank factors", flush=True)
    result = synthesizer.merge(
        peft_model=model,
        adapter_names=adapter_names,
        signatures=signatures,
        activation_bank=activation_bank,
        learned_model=learned_model,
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

    output_dir = Path(args.output_dir)
    report = result.json_summary()
    report.update(
        {
            "base_model": args.base_model,
            "base_revision": args.revision,
            "source_adapter_paths": list(args.adapters),
            "farmerge_checkpoint": str(Path(args.farmerge_checkpoint).resolve()),
            "farmerge_checkpoint_sha256": file_sha256(args.farmerge_checkpoint),
            "probe_dictionary": str(prober.probe_path.resolve()),
            "probe_dictionary_sha256": file_sha256(prober.probe_path),
            "num_probes": args.num_probes,
            "target_rank": args.target_rank,
            "output_adapter": str(adapter_dir.resolve()),
        }
    )
    (output_dir / "farmerge_audit.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(f"Merged adapter: {adapter_dir}")
    print(f"Audit report: {output_dir / 'farmerge_audit.json'}")


if __name__ == "__main__":
    main()
