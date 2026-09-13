"""Train rank-matched LoRA adapters for the FARMerge task bank.

Unlike the previous metadata-only scaffold, this entry point performs real
causal-language-model fine-tuning and saves a standard PEFT adapter that can be
loaded directly by ``merge.py``.
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import torch
from torch.utils.data import Dataset

from farmerge.adapters import parse_torch_dtype


DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class StandardizedTaskDataset(Dataset):
    """Tokenized JSONL examples with loss restricted to target tokens."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: Any,
        max_length: int = 2048,
    ) -> None:
        self.path = Path(jsonl_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"standardized dataset not found: {self.path}")
        if max_length < 2:
            raise ValueError("max_length must be at least 2")

        self.examples: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if "input" not in record or "target" not in record:
                    raise ValueError(
                        f"{self.path}:{line_number} must contain input and target"
                    )
                self.examples.append(
                    self._tokenize(record, tokenizer=tokenizer, max_length=max_length)
                )
        if not self.examples:
            raise ValueError(f"dataset is empty: {self.path}")

    @staticmethod
    def _tokenize(record: Mapping[str, Any], tokenizer: Any, max_length: int) -> Dict[str, Any]:
        prompt = str(record["input"]).rstrip() + "\n"
        target = str(record["target"]).strip()
        prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False, truncation=False)["input_ids"]

        eos_id = tokenizer.eos_token_id
        if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
            target_ids.append(eos_id)

        # Preserve at least one prompt token and prioritize supervised target
        # tokens when an example exceeds the context window.
        target_ids = target_ids[: max_length - 1]
        prompt_budget = max_length - len(target_ids)
        prompt_ids = prompt_ids[:prompt_budget]
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + list(target_ids)
        if not target_ids:
            raise ValueError(f"example {record.get('id', '<unknown>')} has an empty target")

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.examples[index]


@dataclass
class CausalLMCollator:
    pad_token_id: int

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> Dict[str, torch.Tensor]:
        width = max(len(feature["input_ids"]) for feature in features)

        def pad(values: Sequence[int], fill: int) -> List[int]:
            return list(values) + [fill] * (width - len(values))

        return {
            "input_ids": torch.tensor(
                [pad(feature["input_ids"], self.pad_token_id) for feature in features],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [pad(feature["attention_mask"], 0) for feature in features],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [pad(feature["labels"], -100) for feature in features],
                dtype=torch.long,
            ),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune one standard LoRA task adapter")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--train_path", default=None)
    parser.add_argument("--validation_path", default=None)
    parser.add_argument("--output_dir", default="checkpoints")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default=",".join(DEFAULT_TARGET_MODULES))
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError("transformers and peft are required; install requirements.txt") from exc

    repository = Path(__file__).resolve().parent
    train_path = Path(args.train_path) if args.train_path else (
        repository / "data" / "benchmarks_12" / args.task_name / "train.jsonl"
    )
    validation_path = Path(args.validation_path) if args.validation_path else (
        repository / "data" / "benchmarks_12" / args.task_name / "validation.jsonl"
    )
    output_dir = (
        Path(args.output_dir)
        / args.model_name_or_path.replace("/", "_")
        / args.task_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define either pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = StandardizedTaskDataset(train_path, tokenizer, args.max_length)
    validation_dataset = (
        StandardizedTaskDataset(validation_path, tokenizer, args.max_length)
        if validation_path.is_file()
        else None
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=parse_torch_dtype(args.dtype),
    )
    model.config.use_cache = False
    target_modules = [part.strip() for part in args.target_modules.split(",") if part.strip()]
    if not target_modules:
        raise ValueError("target_modules cannot be empty")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    has_validation = validation_dataset is not None
    training_kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": has_validation,
        "metric_for_best_model": "eval_loss" if has_validation else None,
        "greater_is_better": False if has_validation else None,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": args.seed,
        "data_seed": args.seed,
        "optim": "adamw_torch",
        "gradient_checkpointing": args.gradient_checkpointing,
        "fp16": args.dtype == "float16",
        "bf16": args.dtype == "bfloat16",
    }
    parameter_names = inspect.signature(TrainingArguments.__init__).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in parameter_names else "evaluation_strategy"
    training_kwargs[strategy_key] = "epoch" if has_validation else "no"
    training_kwargs = {key: value for key, value in training_kwargs.items() if value is not None}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    trainer.save_state()

    manifest = {
        "base_model": args.model_name_or_path,
        "revision": args.revision,
        "task": args.task_name,
        "train_path": str(train_path.resolve()),
        "validation_path": str(validation_path.resolve()) if has_validation else None,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset) if validation_dataset else 0,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "max_length": args.max_length,
        "effective_batch_size_per_process": args.batch_size * args.gradient_accumulation_steps,
        "train_metrics": train_result.metrics,
    }
    (output_dir / "farmerge_training_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved trained PEFT adapter to {output_dir}")


if __name__ == "__main__":
    main()
