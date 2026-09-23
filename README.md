# FARMerge: Learning Functional Task Representations for Source-Data-Free Adapter Merging

[![Paper](https://img.shields.io/badge/ICLR%202027-Under%20Review-blue)](./output/pdf/FARMerge_ICLR2027.pdf)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

PyTorch/PEFT implementation of FARMerge (*Functional Adapter Representation Merge*).

<p align="center">
  <img src="figures/farmerge_overview.png" alt="FARMerge Architecture and Pipeline Overview" width="100%">
</p>

## What is implemented

The code follows the method in the paper:

- residual signatures `S_i in R^(L x 64 x d)` from adapted-minus-base hidden states;
- a layer-aware four-layer Transformer encoder with learned depth embeddings and permutation-invariant probe pooling;
- symmetric signed-retention and normalized-nonadditivity heads;
- empirical pair supervision from an actual temporary `0.5 Delta_i + 0.5 Delta_j` PEFT adapter;
- compact SVD of every LoRA update, including PEFT's `alpha/r` scaling;
- probe-activation contribution `gamma`, signed subspace collisions `rho`, and the paper's learned logistic component gate;
- fixed-rank compact TSVD synthesis and rank-16 PEFT serialization with output `alpha/r = 1`;
- episodic validation-cross-entropy gate training with the paper's straight-through TSVD gradient;
- deterministic benchmark evaluation and metric-specific scoring from real locked records;
- MAE/RMSE, AUROC/AUPRC, calibration, bootstrap-CI, and family-disjoint interaction auditing;
- official two-adapter TaDA and a separately labelled, equation-matched TaDA-inspired K-way extension.

Merge-time inference requires a meta-trained FARMerge checkpoint. It does not use source-task examples, labels, or pair-merged forward passes.

## Repository layout

```text
farmerge/
  adapters.py       PEFT loading, compatibility checks, and serialization
  probing.py        64-probe signatures and base module-input sampling
  encoder.py        layer-aware set encoder, interaction heads, component gate
  interference.py   measured Eq. 5 and Eq. 6 targets
  metrics.py        interaction error, ranking, calibration, and split audits
  merging.py        SVD components, learned gating, fixed-rank synthesis
  tada.py           official pair TaDA and labelled K-way extension
  training.py       representation and episodic gate meta-training
prepare_farmerge_pairs.py  measured development-pair supervision
prepare_farmerge_episodes.py  real validation episodes for gate training
train_farmerge.py          FARMerge checkpoint training
train_lora_adapters.py     real standardized LoRA fine-tuning
merge.py                   source-data-free merge-time CLI
merge_tada.py              reproducible TaDA baseline CLI
evaluate.py                deterministic benchmark evaluation
evaluate_interference.py   pairwise interaction audit CLI
tests/test_farmerge_core.py
```

The paper's locked probe dictionary is `data/probes/probe_dictionary_64.json`: 16 general-instruction, 16 factual, 16 math/algorithmic, and 16 code/logic prompts. Selection is category-stratified before truncation. Thus `--probe_path data/probes/probes_512.jsonl --num_probes 64` also selects 16 prompts per category instead of the first 64 grouped records.

## Installation

```bash
pip install -r requirements.txt
```

A CUDA-capable environment is strongly recommended for probing, meta-training, and model evaluation.

## 1. Train compatible LoRA adapters

Every source adapter in one bank must use the same base revision, PEFT type, rank, alpha, and target modules. The CLI defaults reproduce the paper's rank, optimizer, schedule, epochs, weight decay, and effective per-process batch size.

```bash
python train_lora_adapters.py \
  --model_name_or_path meta-llama/Meta-Llama-3-8B \
  --task_name sst2 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --gradient_checkpointing
```

Standardized records must contain `input` and `target` fields. Loss is masked over the prompt and applied only to target tokens.

## 2. Measure development-task pair targets

Use a development task bank disjoint from deployment tasks. An adapter-bank JSONL row has this form:

```json
{"task":"dev_task_001","adapter_path":"adapters/dev_task_001","validation_path":"data/dev_task_001/validation.jsonl"}
```

Then measure oracle scores, true 50/50 pair scores, single signatures, and actual pair signatures:

```bash
python prepare_farmerge_pairs.py \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapter_bank meta_train_adapters.jsonl \
  --output_dir artifacts/meta_train
```

The default validation metric is normalized generative exact match, suitable for standardized Super-NaturalInstructions tasks. Use `--score_function module:function` for another metric. Pre-measured oracle and pair scores can also be supplied through `oracle_score` fields and `--pair_scores`; signatures are still measured from the real temporary pair adapter.

## 3. Meta-train FARMerge

`input_dim` is the base model hidden width. A separate measured manifest can be used for validation and early stopping.

```bash
python train_farmerge.py \
  --train_pairs artifacts/meta_train/interaction_pairs.jsonl \
  --validation_pairs artifacts/meta_validation/interaction_pairs.jsonl \
  --input_dim 4096 \
  --output_checkpoint checkpoints/farmerge_llama3_8b.pt
```

Build variable-size development episodes and train `G_omega` end-to-end on real validation cross-entropy:

```bash
python prepare_farmerge_episodes.py \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapter_bank meta_train_adapters.jsonl \
  --interaction_pairs artifacts/meta_train/interaction_pairs.jsonl \
  --episodes 100 \
  --output_file artifacts/meta_train/gate_episodes.pt

python train_farmerge.py \
  --resume_checkpoint checkpoints/farmerge_llama3_8b.pt \
  --gate_episodes artifacts/meta_train/gate_episodes.pt \
  --gate_validation_episodes artifacts/meta_validation/gate_episodes.pt \
  --base_model meta-llama/Meta-Llama-3-8B \
  --output_checkpoint checkpoints/farmerge_llama3_8b_complete.pt
```

The bundle de-duplicates SVD factors across episodes; each episode stores only its task indices, equal-weight real validation batches, and optional measured interaction targets. `rho` is recomputed lazily for the selected task subset, and the low-rank STE forward avoids dense 7B weight copies. The helper `farmerge.build_gate_episode` is also available for streaming/custom pipelines. No deployment-task data is used.

## 4. Merge unseen adapters

```bash
python merge.py \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapters checkpoints/task_a checkpoints/task_b checkpoints/task_c \
  --farmerge_checkpoint checkpoints/farmerge_llama3_8b.pt \
  --target_rank 16 \
  --output_dir merged_farmerge
```

The command validates the adapter bank, extracts 64 real functional signatures, samples base module inputs, predicts all pair interactions, gates SVD components, writes a rank-16 PEFT adapter, and records hashes and layer diagnostics in `farmerge_audit.json`.

The SVD is taken over each effective PEFT update `(alpha/r) * B @ A`. The merged adapter is saved with `lora_alpha = r = 16`, so its runtime scaling is one; retaining `alpha=32` at rank 16 without compensating the factors would double the update and is explicitly avoided.

## 5. Evaluate

Run deterministic evaluation across benchmarks to generate verified metrics:

```bash
python evaluate.py \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapter_path merged_farmerge/farmerge \
  --tasks sst2 mnli qnli boolq arc_challenge commonsense_qa piqa hellaswag gsm8k svamp xsum \
  --output_file results/farmerge.json
```

MBPP, HumanEval+, and strict IFEval require their official executable or constraint evaluator via `--official_evaluator module:function`.

The paper reports 12 primary tasks (the 11 above plus MBPP) and 7 held-out external suites: MMLU-Pro, BBH, IFEval, MATH-500, HumanEval+, TruthfulQA (MC2) and MedQA. `prepare_external_benchmarks.py` builds all seven locked splits under `data/external/` (run it once to add the TruthfulQA and MedQA files). `evaluate.py --benchmark_type external_7` scores all seven: TruthfulQA uses the 0-shot MC2 normalized-probability metric on the validation split (log-likelihood scoring), and MedQA (USMLE, 4 options) uses 4-shot exact match on the answer letter with four fixed training exemplars.

Audit measured pair predictions (the `--require_family_disjoint` flag checks every row's `family`, `held_out_family`, and `train_families` metadata and rejects leakage):

```bash
python evaluate_interference.py \
  --input artifacts/family_folds/predictions.jsonl \
  --output results/interference_metrics.json \
  --require_family_disjoint
```

## Reproduce the TaDA comparisons

Original TaDA is an asymmetric two-adapter task/domain method. Adapter order is task first, domain second:

```bash
python merge_tada.py --variant pair \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapters adapters/task adapters/domain \
  --general_probe_path probes/general.jsonl \
  --domain_probe_path probes/domain.jsonl
```

The paper's 12-task row is explicitly labelled as a symmetric TaDA-inspired extension:

```bash
python merge_tada.py --variant kway \
  --base_model meta-llama/Meta-Llama-3-8B \
  --adapters adapters/task_01 adapters/task_02 adapters/task_03 \
  --probe_path data/probes/probe_dictionary_64.json \
  --num_probes 64
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover balanced selection from grouped probe files, probe permutation invariance, symmetric bounded interaction heads, target/metric audits, compact scaled-LoRA SVD reconstruction, fixed-rank synthesis, TaDA calibration/overlap rules, gate bounds, and the STE gradient.

## Citation

```bibtex
@inproceedings{farmerge2027,
  title={FARMerge: Learning Functional Task Representations for Source-Data-Free Adapter Merging},
  author={Anonymous Authors},
  booktitle={Submitted to the International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## License

Apache 2.0. See [LICENSE](./LICENSE).
