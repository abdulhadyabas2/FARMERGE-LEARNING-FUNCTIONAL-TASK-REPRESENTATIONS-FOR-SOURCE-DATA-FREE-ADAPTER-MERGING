"""Build measured pairwise supervision for FARMerge meta-training.

For each development-task pair this entry point evaluates and probes the true
temporary update ``0.5 * Delta_i + 0.5 * Delta_j``. It never fabricates a pair
signature from the two individual signatures.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

from farmerge.adapters import load_model_and_adapters, parse_torch_dtype
from farmerge.interference import normalized_nonadditivity, signed_relative_retention
from farmerge.probing import FunctionalProber


ScoreFunction = Callable[..., float]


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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_pair(task_i: str, task_j: str) -> Tuple[str, str]:
    if task_i == task_j:
        raise ValueError("a pair must contain two different tasks")
    first, second = sorted((task_i, task_j))
    return first, second


def safe_stem(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return result or "task"


def normalise_text(value: object) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).lower()).split())


def load_score_function(spec: Optional[str]) -> Optional[ScoreFunction]:
    if spec is None:
        return None
    if ":" not in spec:
        raise ValueError("--score_function must use module:function syntax")
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError("score function is not callable")
    return function


def exact_match_score(prediction: str, sample: Mapping[str, Any]) -> float:
    target = sample.get("target", "")
    accepted = target if isinstance(target, list) else [target]
    prediction_norm = normalise_text(prediction)
    return float(any(prediction_norm == normalise_text(value) for value in accepted))


def evaluate_active_adapter(
    model: torch.nn.Module,
    tokenizer: object,
    adapter_name: str,
    task: str,
    validation_path: Path,
    batch_size: int,
    max_samples: Optional[int],
    max_input_length: int,
    max_new_tokens: int,
    score_function: Optional[ScoreFunction],
) -> float:
    samples = jsonl_records(validation_path)
    if max_samples is not None:
        samples = samples[:max_samples]
    model.set_adapter(adapter_name)
    model.eval()
    input_embeddings = model.get_input_embeddings()
    device = input_embeddings.weight.device
    total = 0.0
    count = 0
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        encoded = tokenizer(
            [str(sample["input"]) for sample in batch],
            padding=True,
            truncation=True,
            max_length=max_input_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prefix = encoded["input_ids"].shape[1]
        predictions = tokenizer.batch_decode(generated[:, prefix:], skip_special_tokens=True)
        for sample, prediction in zip(batch, predictions):
            score = (
                float(score_function(task=task, prediction=prediction, sample=sample))
                if score_function is not None
                else exact_match_score(prediction, sample)
            )
            total += score
            count += 1
    if count == 0:
        raise ValueError(f"no validation examples found for {task}")
    return total / count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure FARMerge pair supervision")
    parser.add_argument("--base_model", required=True)
    parser.add_argument(
        "--adapter_bank",
        required=True,
        help="JSONL rows: task, adapter_path, and oracle_score or validation_path",
    )
    parser.add_argument(
        "--pair_scores",
        default=None,
        help="Optional pre-measured JSONL: task_i, task_j, merged_score_i, merged_score_j",
    )
    parser.add_argument("--score_function", default=None, help="Optional module:function scorer")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--probe_path", default=None)
    parser.add_argument("--num_probes", type=int, default=64)
    parser.add_argument("--probe_batch_size", type=int, default=16)
    parser.add_argument("--probe_max_length", type=int, default=128)
    parser.add_argument("--evaluation_batch_size", type=int, default=4)
    parser.add_argument("--max_validation_samples", type=int, default=None)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bank_path = Path(args.adapter_bank)
    score_path = Path(args.pair_scores) if args.pair_scores else None
    output_dir = Path(args.output_dir)
    signature_dir = output_dir / "signatures"
    signature_dir.mkdir(parents=True, exist_ok=True)
    score_function = load_score_function(args.score_function)

    bank: Dict[str, Dict[str, Any]] = {}
    for source in jsonl_records(bank_path):
        record = dict(source)
        task = str(record.get("task", "")).strip()
        if not task or "adapter_path" not in record:
            raise ValueError("each adapter-bank row needs task and adapter_path")
        if "oracle_score" not in record and "validation_path" not in record:
            raise ValueError(
                "each adapter-bank row needs oracle_score or a validation_path to measure it"
            )
        if task in bank:
            raise ValueError(f"duplicate task in adapter bank: {task}")
        bank[task] = record

    tasks = list(bank)
    if len(tasks) < 2:
        raise ValueError("adapter bank must contain at least two tasks")
    if score_path is None:
        missing_validation = [task for task in tasks if "validation_path" not in bank[task]]
        if missing_validation:
            raise ValueError(
                "validation_path is required when pair scores are measured in this run; "
                f"missing for: {missing_validation}"
            )
    if score_path is not None:
        pair_records = [dict(record) for record in jsonl_records(score_path)]
    else:
        pair_records = [
            {"task_i": task_i, "task_j": task_j}
            for task_i, task_j in itertools.combinations(tasks, 2)
        ]
    if args.max_pairs is not None:
        pair_records = pair_records[: args.max_pairs]
    if not pair_records:
        raise ValueError("no task pairs were selected")

    seen_pairs: set[Tuple[str, str]] = set()
    for record in pair_records:
        if "task_i" not in record or "task_j" not in record:
            raise ValueError("each pair row needs task_i and task_j")
        task_i, task_j = str(record["task_i"]), str(record["task_j"])
        pair = canonical_pair(task_i, task_j)
        if pair in seen_pairs:
            raise ValueError(f"duplicate pair score: {pair}")
        seen_pairs.add(pair)
        if task_i not in bank or task_j not in bank:
            raise KeyError(f"pair references a task absent from adapter bank: {(task_i, task_j)}")
        supplied_scores = {"merged_score_i", "merged_score_j"}.issubset(record)
        if score_path is not None and not supplied_scores:
            raise ValueError("pre-measured pair rows need merged_score_i and merged_score_j")

    def resolve_from_manifest(value: object) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else bank_path.parent / path

    adapter_paths = [str(resolve_from_manifest(bank[task]["adapter_path"]).resolve()) for task in tasks]
    adapter_names = [f"meta_{index:03d}" for index in range(len(tasks))]
    device_map = None if str(args.device_map).lower() == "none" else args.device_map
    model, tokenizer, loaded_names = load_model_and_adapters(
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
    tokenizer.padding_side = "left"
    task_to_adapter = dict(zip(tasks, loaded_names))
    prober = FunctionalProber(args.probe_path, validate_balance=args.num_probes == 64)

    signatures: Dict[str, torch.Tensor] = {}
    signature_paths: Dict[str, Path] = {}
    for task in tasks:
        print(f"Extracting single-adapter signature: {task}", flush=True)
        signature = prober.extract_peft_signature(
            model,
            tokenizer,
            task_to_adapter[task],
            num_probes=args.num_probes,
            max_length=args.probe_max_length,
            batch_size=args.probe_batch_size,
            output_device="cpu",
        )
        path = signature_dir / f"single_{safe_stem(task)}.pt"
        torch.save({"signature": signature}, path)
        signatures[task] = signature
        signature_paths[task] = path

        if "oracle_score" not in bank[task]:
            validation_path = resolve_from_manifest(bank[task]["validation_path"])
            print(f"Measuring single-task validation score: {task}", flush=True)
            bank[task]["oracle_score"] = evaluate_active_adapter(
                model,
                tokenizer,
                task_to_adapter[task],
                task,
                validation_path,
                args.evaluation_batch_size,
                args.max_validation_samples,
                args.max_input_length,
                args.max_new_tokens,
                score_function,
            )

    output_rows = []
    for index, record in enumerate(pair_records):
        task_i, task_j = str(record["task_i"]), str(record["task_j"])
        temporary_name = f"__farmerge_pair_{index:05d}"
        print(f"Measuring true 50/50 pair: {task_i} + {task_j}", flush=True)
        model.add_weighted_adapter(
            adapters=[task_to_adapter[task_i], task_to_adapter[task_j]],
            weights=[0.5, 0.5],
            adapter_name=temporary_name,
            combination_type="cat",
        )
        try:
            if "merged_score_i" not in record:
                record["merged_score_i"] = evaluate_active_adapter(
                    model,
                    tokenizer,
                    temporary_name,
                    task_i,
                    resolve_from_manifest(bank[task_i]["validation_path"]),
                    args.evaluation_batch_size,
                    args.max_validation_samples,
                    args.max_input_length,
                    args.max_new_tokens,
                    score_function,
                )
                record["merged_score_j"] = evaluate_active_adapter(
                    model,
                    tokenizer,
                    temporary_name,
                    task_j,
                    resolve_from_manifest(bank[task_j]["validation_path"]),
                    args.evaluation_batch_size,
                    args.max_validation_samples,
                    args.max_input_length,
                    args.max_new_tokens,
                    score_function,
                )
            pair_signature = prober.extract_peft_signature(
                model,
                tokenizer,
                temporary_name,
                num_probes=args.num_probes,
                max_length=args.probe_max_length,
                batch_size=args.probe_batch_size,
                output_device="cpu",
            )
        finally:
            model.delete_adapter(temporary_name)

        pair_path = signature_dir / (
            f"pair_{index:05d}_{safe_stem(task_i)}__{safe_stem(task_j)}.pt"
        )
        torch.save({"signature": pair_signature}, pair_path)
        retention = signed_relative_retention(
            torch.tensor(float(record["merged_score_i"])),
            torch.tensor(float(bank[task_i]["oracle_score"])),
            torch.tensor(float(record["merged_score_j"])),
            torch.tensor(float(bank[task_j]["oracle_score"])),
        )
        nonadditivity = normalized_nonadditivity(
            signatures[task_i], signatures[task_j], pair_signature
        )
        output_rows.append(
            {
                "task_i": task_i,
                "task_j": task_j,
                "signature_i": str(signature_paths[task_i].relative_to(output_dir)),
                "signature_j": str(signature_paths[task_j].relative_to(output_dir)),
                "pair_signature": str(pair_path.relative_to(output_dir)),
                "oracle_score_i": float(bank[task_i]["oracle_score"]),
                "oracle_score_j": float(bank[task_j]["oracle_score"]),
                "merged_score_i": float(record["merged_score_i"]),
                "merged_score_j": float(record["merged_score_j"]),
                "retention_target": float(retention.item()),
                "nonadditivity_target": float(nonadditivity.item()),
            }
        )

    manifest_path = output_dir / "interaction_pairs.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in output_rows) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "base_model": args.base_model,
        "revision": args.revision,
        "adapter_bank": str(bank_path.resolve()),
        "pair_scores": str(score_path.resolve()) if score_path is not None else None,
        "score_function": args.score_function or "normalized_exact_match",
        "probe_dictionary": str(prober.probe_path.resolve()),
        "probe_dictionary_sha256": file_sha256(prober.probe_path),
        "num_probes": args.num_probes,
        "task_count": len(tasks),
        "pair_count": len(output_rows),
    }
    (output_dir / "measurement_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Measured interaction manifest: {manifest_path}")


if __name__ == "__main__":
    main()
