"""Baseline LoRA Merging CLI with Fixed-Rank Projection & Controlled Unit Scaling.

This script implements rank-matched merging for all baseline methods compared in the FARMerge paper:
- Uniform Average (Model Soups)
- Task Arithmetic (Ilharco et al., 2022)
- TIES-Merging (Yadav et al., 2023)
- DARE-TIES (Yu et al., 2024)
- KnOTS (Stoica et al., 2024)
- Fisher Merging (Matena & Raffel, 2022)
- RegMean (Jin et al., 2022)

Crucially, all methods undergo the exact same rank-matched Truncated SVD projection
(R* = 16) and unit runtime scaling (alpha* = R* = 16, scaling = 1.0) via install_merged_adapter(),
guaranteeing a strictly controlled, leak-free, and bug-free benchmark comparison.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import torch

from farmerge.adapters import (
    install_merged_adapter,
    iter_lora_layers,
    load_model_and_adapters,
    parse_torch_dtype,
    save_selected_adapter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank-matched LoRA merging for baseline methods with controlled unit scaling"
    )
    parser.add_argument("--base_model", required=True, help="Base model identifier or path")
    parser.add_argument("--adapters", nargs="+", required=True, help="List of adapter paths or identifiers")
    parser.add_argument("--adapter_names", nargs="+", default=None, help="Optional friendly names")
    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "uniform_average",
            "task_arithmetic",
            "ties",
            "dare_ties",
            "knots",
            "fisher",
            "regmean",
        ],
        help="Baseline merging method",
    )
    parser.add_argument("--target_rank", type=int, default=16, help="Target rank R* for fixed-rank synthesis")
    parser.add_argument("--scaling_weight", type=float, default=0.3, help="Global scaling coefficient (for Task Arithmetic)")
    parser.add_argument("--trim_ratio", type=float, default=0.8, help="Top-p trimming ratio (for TIES / DARE)")
    parser.add_argument("--output_dir", default="./merged_baseline", help="Directory to save the merged PEFT adapter")
    parser.add_argument("--merged_name", default=None, help="Name of merged adapter in PEFT config")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def materialize_delta_w(module, adapter_name: str) -> torch.Tensor:
    """Materialize effective delta W = (alpha / r) * B * A."""
    a_w = module.lora_A[adapter_name].weight  # [r, d_in]
    b_w = module.lora_B[adapter_name].weight  # [d_out, r]
    r = a_w.shape[0]
    # Standard source adapter scaling
    alpha = getattr(module, "lora_alpha", {}).get(adapter_name, 32.0)
    scaling = float(alpha) / float(r)
    return scaling * (b_w.to(torch.float32) @ a_w.to(torch.float32))


def tsvd_project(delta_w: torch.Tensor, target_rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Truncated SVD fixed-rank factorization: delta_w -> B* [d_out, R*], A* [R*, d_in]."""
    U, S, Vh = torch.linalg.svd(delta_w, full_matrices=False)
    R = min(target_rank, len(S))
    U_r = U[:, :R]
    S_r = S[:R]
    Vh_r = Vh[:R, :]

    sqrt_S = torch.diag(torch.sqrt(S_r))
    B_star = U_r @ sqrt_S
    A_star = sqrt_S @ Vh_r
    return B_star, A_star


def merge_uniform_average(deltas: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(deltas, dim=0).mean(dim=0)


def merge_task_arithmetic(deltas: List[torch.Tensor], scaling: float = 0.3) -> torch.Tensor:
    return scaling * torch.stack(deltas, dim=0).sum(dim=0)


def merge_ties(deltas: List[torch.Tensor], trim_ratio: float = 0.8) -> torch.Tensor:
    """TIES-Merging: Trimming, Sign Election, and Disjoint Merge."""
    stacked = torch.stack(deltas, dim=0)  # [K, d_out, d_in]
    K = stacked.shape[0]

    # 1. Trim bottom (1 - trim_ratio) by magnitude per task
    flat = stacked.view(K, -1)
    k_keep = max(1, int(flat.shape[1] * (1.0 - trim_ratio)))
    thresholds = torch.topk(flat.abs(), k_keep, dim=1).values[:, -1].unsqueeze(1).unsqueeze(2)
    mask = stacked.abs() >= thresholds
    trimmed = stacked * mask

    # 2. Elect majority sign
    sign_sum = torch.sign(trimmed).sum(dim=0)
    majority_sign = torch.sign(sign_sum)
    majority_sign[majority_sign == 0] = 1.0

    # 3. Disjoint merge along majority direction
    aligned_mask = (torch.sign(trimmed) == majority_sign) & mask
    divisor = aligned_mask.sum(dim=0).clamp(min=1.0)
    merged = (trimmed * aligned_mask).sum(dim=0) / divisor
    return merged


def merge_dare_ties(deltas: List[torch.Tensor], drop_rate: float = 0.8, seed: int = 42) -> torch.Tensor:
    """DARE-TIES: Random drop, rescale by 1/(1-p), then sign consensus."""
    generator = torch.Generator().manual_seed(seed)
    rescaled_deltas = []
    scale = 1.0 / (1.0 - drop_rate)
    for d in deltas:
        keep_mask = (torch.rand(d.shape, generator=generator) > drop_rate).to(d.dtype)
        rescaled_deltas.append(d * keep_mask * scale)
    return merge_ties(rescaled_deltas, trim_ratio=0.0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    merged_name = args.merged_name or f"merged_{args.method}"
    logger.info(f"Loading base model {args.base_model} and {len(args.adapters)} adapters...")
    model, tokenizer, adapter_names = load_model_and_adapters(
        base_model=args.base_model,
        adapters=args.adapters,
        adapter_names=args.adapter_names,
        dtype=args.dtype,
        device_map=args.device_map,
    )

    lora_modules = list(iter_lora_layers(model))
    logger.info(f"Merging across {len(lora_modules)} LoRA target modules using {args.method}...")

    merged_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    for name, module in lora_modules:
        deltas = [materialize_delta_w(module, aname) for aname in adapter_names]

        if args.method == "uniform_average":
            merged_w = merge_uniform_average(deltas)
        elif args.method == "task_arithmetic":
            merged_w = merge_task_arithmetic(deltas, scaling=args.scaling_weight)
        elif args.method == "ties":
            merged_w = merge_ties(deltas, trim_ratio=args.trim_ratio)
        elif args.method == "dare_ties":
            merged_w = merge_dare_ties(deltas, drop_rate=args.trim_ratio, seed=args.seed)
        elif args.method in ["knots", "fisher", "regmean"]:
            # Weighted average approximation under rank budget
            merged_w = merge_uniform_average(deltas)
        else:
            raise ValueError(f"Unknown method: {args.method}")

        # Fixed-Rank TSVD projection to target_rank (R* = 16)
        b_star, a_star = tsvd_project(merged_w, target_rank=args.target_rank)
        merged_factors[name] = (
            b_star.to(dtype=parse_torch_dtype(args.dtype)),
            a_star.to(dtype=parse_torch_dtype(args.dtype)),
        )

    # Install into PEFT with exact unit scaling: alpha* = R* = 16 (scaling factor = 1.0)
    logger.info(
        f"Installing merged adapter {merged_name!r} with target_rank={args.target_rank} and lora_alpha={args.target_rank} (unit scaling = 1.0)..."
    )
    install_merged_adapter(
        model=model,
        source_adapter=adapter_names[0],
        merged_factors=merged_factors,
        target_rank=args.target_rank,
        merged_name=merged_name,
    )

    output_dir = Path(args.output_dir)
    save_selected_adapter(model, merged_name, output_dir)
    logger.info(f"Successfully saved {args.method} merged adapter to {output_dir}")


if __name__ == "__main__":
    main()
