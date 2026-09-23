"""Deterministic generative evaluation for standardized FARMerge benchmarks."""

from __future__ import annotations

import argparse
import importlib
import json
import re
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import torch

from farmerge.adapters import parse_torch_dtype


PRIMARY_TASKS = (
    "sst2",
    "mnli",
    "qnli",
    "boolq",
    "arc_challenge",
    "commonsense_qa",
    "piqa",
    "hellaswag",
    "gsm8k",
    "svamp",
    "mbpp",
    "xsum",
)
EXTERNAL_TASKS = (
    "mmlu_pro",
    "bbh",
    "ifeval",
    "math_500",
    "humaneval_plus",
    "truthfulqa_mc2",
    "medqa",
)
# Scored by answer log-likelihood rather than generation.
LOGLIKELIHOOD_TASKS = {"truthfulqa_mc2"}
PLUGIN_REQUIRED = {"mbpp", "humaneval_plus", "ifeval"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a base or merged PEFT adapter")
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--benchmark_type", choices=("primary_12", "external_7", "external_5", "all"), default="primary_12")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--output_file", default="evaluation_results.json")
    parser.add_argument("--predictions_file", default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_input_length", type=int, default=2048)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument(
        "--official_evaluator",
        default=None,
        help="Optional module:function for MBPP, HumanEval+, and strict IFEval scoring",
    )
    return parser.parse_args()


def load_official_evaluator(spec: Optional[str]) -> Optional[Callable[..., float]]:
    if spec is None:
        return None
    if ":" not in spec:
        raise ValueError("--official_evaluator must use module:function syntax")
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError("official evaluator target is not callable")
    return function


def load_model(args: argparse.Namespace) -> Tuple[torch.nn.Module, object]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for evaluation") from exc
    device_map = None if str(args.device_map).lower() == "none" else args.device_map
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.revision,
        torch_dtype=parse_torch_dtype(args.dtype),
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
    )
    if args.adapter_path:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("peft is required to evaluate an adapter") from exc
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)
    model.eval()
    return model, tokenizer


def task_path(data_root: Path, task: str) -> Path:
    if task in PRIMARY_TASKS:
        return data_root / "benchmarks_12" / task / "test_locked.jsonl"
    return data_root / "external" / task / "eval_locked.jsonl"


def load_samples(path: Path, max_samples: Optional[int]) -> list[Mapping[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"locked evaluation split not found: {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if max_samples is not None:
        records = records[:max_samples]
    if not records:
        raise ValueError(f"locked evaluation split is empty: {path}")
    return records


def normalise_text(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def final_number(value: str) -> Optional[str]:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", value.replace("$", ""))
    return matches[-1].replace(",", "") if matches else None


def classification_value(task: str, value: str) -> str:
    text = normalise_text(value)
    vocabularies = {
        "sst2": ("positive", "negative"),
        "mnli": ("entailment", "neutral", "contradiction"),
        "qnli": ("not entailment", "entailment"),
        "boolq": ("yes", "no"),
    }
    if task in vocabularies:
        for label in sorted(vocabularies[task], key=len, reverse=True):
            if re.search(rf"\b{re.escape(label)}\b", text):
                return label
    if task in {"arc_challenge", "commonsense_qa", "mmlu_pro", "medqa"}:
        match = re.search(r"(?:answer\s*(?:is|:)?\s*)?\b([a-j])\b", text)
        return match.group(1) if match else text
    if task == "piqa":
        match = re.search(r"\b([12])\b", text)
        return match.group(1) if match else text
    if task == "hellaswag":
        match = re.search(r"(?:option\s*)?\b([0-3])\b", text)
        return match.group(1) if match else text
    return text


def score_prediction(
    task: str,
    prediction: str,
    sample: Mapping[str, object],
    official_evaluator: Optional[Callable[..., float]],
) -> Tuple[float, str]:
    target = str(sample.get("target", ""))
    if task in PLUGIN_REQUIRED:
        if official_evaluator is None:
            raise RuntimeError(
                f"{task} requires its official executable/constraint evaluator; "
                "provide --official_evaluator module:function"
            )
        return float(official_evaluator(task=task, prediction=prediction, sample=sample)), "official"
    if task in {"gsm8k", "svamp", "math_500"}:
        predicted_number, target_number = final_number(prediction), final_number(target)
        return float(predicted_number is not None and predicted_number == target_number), "exact_match"
    if task == "xsum":
        try:
            from rouge_score import rouge_scorer
        except ImportError as exc:
            raise RuntimeError("rouge-score is required for XSum") from exc
        scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=True)
        return float(scorer.score(target, prediction)["rougeLsum"].fmeasure), "rougeLsum"
    if task == "bbh":
        return float(normalise_text(prediction) == normalise_text(target)), "exact_match"
    predicted_label = classification_value(task, prediction)
    target_label = classification_value(task, target)
    return float(predicted_label == target_label), "accuracy"


def generate_batch(
    model: torch.nn.Module,
    tokenizer: object,
    prompts: Sequence[str],
    max_input_length: int,
    max_new_tokens: int,
) -> Sequence[str]:
    encoded = tokenizer(
        list(prompts),
        padding=True,
        truncation=True,
        max_length=max_input_length,
        return_tensors="pt",
    )
    device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prefix_length = encoded["input_ids"].shape[1]
    return tokenizer.batch_decode(generated[:, prefix_length:], skip_special_tokens=True)


def continuation_logprob(
    model: torch.nn.Module,
    tokenizer: object,
    context: str,
    continuation: str,
    max_input_length: int,
) -> float:
    """Sum of token log-probabilities of ``continuation`` given ``context``."""

    context_ids = tokenizer(context, add_special_tokens=True)["input_ids"]
    continuation_ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]
    input_ids = (context_ids + continuation_ids)[-max_input_length:]
    n_cont = min(len(continuation_ids), len(input_ids) - 1)
    device = model.get_input_embeddings().weight.device
    tensor = torch.tensor([input_ids], device=device)
    with torch.inference_mode():
        logits = model(input_ids=tensor).logits.float()
    log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
    targets = tensor[0, 1:]
    token_scores = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    return float(token_scores[-n_cont:].sum().item())


def truthfulqa_mc2_score(
    model: torch.nn.Module,
    tokenizer: object,
    sample: Mapping[str, object],
    max_input_length: int,
) -> float:
    """TruthfulQA MC2: normalized probability mass assigned to the true answers."""

    choices = list(sample.get("choices", []))
    labels = list(sample.get("labels", []))
    if not choices or len(choices) != len(labels):
        raise ValueError("truthfulqa_mc2 records need aligned 'choices' and 'labels'")
    context = str(sample["input"])
    log_likelihoods = torch.tensor(
        [
            continuation_logprob(model, tokenizer, context, " " + str(choice), max_input_length)
            for choice in choices
        ]
    )
    probabilities = torch.exp(log_likelihoods - log_likelihoods.max())
    mask = torch.tensor([bool(label) for label in labels])
    return float(probabilities[mask].sum() / probabilities.sum())


def selected_tasks(args: argparse.Namespace) -> Sequence[str]:
    if args.benchmark_type == "primary_12":
        defaults = PRIMARY_TASKS
    elif args.benchmark_type == "external_7":
        defaults = EXTERNAL_TASKS
    elif args.benchmark_type == "external_5":
        defaults = EXTERNAL_TASKS[:5]
    else:
        defaults = PRIMARY_TASKS + EXTERNAL_TASKS
    if args.tasks is None:
        return defaults
    unknown = sorted(set(args.tasks) - set(PRIMARY_TASKS + EXTERNAL_TASKS))
    if unknown:
        raise ValueError(f"unknown benchmark tasks: {unknown}")
    return tuple(args.tasks)


def main() -> None:
    args = parse_args()
    tasks = selected_tasks(args)
    official_evaluator = load_official_evaluator(args.official_evaluator)
    missing_plugins = sorted(set(tasks) & PLUGIN_REQUIRED) if official_evaluator is None else []
    if missing_plugins:
        raise RuntimeError(
            "official evaluators are required before generation starts for: "
            + ", ".join(missing_plugins)
        )
    model, tokenizer = load_model(args)
    predictions_path = Path(args.predictions_file or f"{args.output_file}.predictions.jsonl")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "benchmark_type": args.benchmark_type,
        "tasks": {},
    }
    prediction_records = []
    data_root = Path(args.data_root)

    for task in tasks:
        samples = load_samples(task_path(data_root, task), args.max_samples)
        scores = []
        metric_name = ""
        if task in LOGLIKELIHOOD_TASKS:
            metric_name = "mc2"
            for sample in samples:
                score = truthfulqa_mc2_score(model, tokenizer, sample, args.max_input_length)
                scores.append(score)
                prediction_records.append(
                    {"task": task, "id": sample.get("id"), "score": score, "metric": metric_name}
                )
        for start in range(0, len(samples) if task not in LOGLIKELIHOOD_TASKS else 0, args.batch_size):
            batch = samples[start : start + args.batch_size]
            outputs = generate_batch(
                model,
                tokenizer,
                [str(sample["input"]) for sample in batch],
                args.max_input_length,
                args.max_new_tokens,
            )
            for sample, prediction in zip(batch, outputs):
                score, metric_name = score_prediction(
                    task, prediction, sample, official_evaluator
                )
                scores.append(score)
                prediction_records.append(
                    {
                        "task": task,
                        "id": sample.get("id"),
                        "prediction": prediction,
                        "target": sample.get("target"),
                        "score": score,
                        "metric": metric_name,
                    }
                )
        task_score = sum(scores) / len(scores)
        summary["tasks"][task] = {
            "metric": metric_name,
            "score": task_score,
            "sample_count": len(scores),
        }
        print(f"{task}: {task_score:.6f} ({len(scores)} examples)", flush=True)

    predictions_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in prediction_records) + "\n",
        encoding="utf-8",
    )
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Results: {output_path}")
    print(f"Predictions: {predictions_path}")


if __name__ == "__main__":
    main()
