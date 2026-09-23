"""
FARMerge: 7 External Evaluation Benchmarks Ingestion
Downloads, formats, and locks external benchmarks used ONLY for post-merge generalization & collateral damage evaluation.
Strictly isolated from training/representation learning pipelines.
Benchmarks:
1. MMLU-Pro
2. BBH (Big-Bench Hard)
3. IFEval
4. MATH-500
5. HumanEval+ (EvalPlus)
6. TruthfulQA (Safety & Alignment)
7. MedQA (Specialized Medical Expert Knowledge)
"""

import os
import json
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "external")
os.makedirs(DATA_DIR, exist_ok=True)

EXTERNAL_CONFIGS = {
    "mmlu_pro": {
        "purpose": "knowledge_and_reasoning_14_domains",
        "metric": "macro_accuracy",
        "hf_path": ("TIGER-Lab/MMLU-Pro", None),
        "license": "MIT"
    },
    "bbh": {
        "purpose": "hard_multistep_reasoning_23_tasks",
        "metric": "macro_exact_match_accuracy",
        "hf_path": ("lukaemon/bbh", None),
        "license": "Apache-2.0"
    },
    "ifeval": {
        "purpose": "instruction_following_reliability",
        "metric": "strict_prompt_instruction_accuracy",
        "hf_path": ("google/IFEval", None),
        "license": "Apache-2.0"
    },
    "math_500": {
        "purpose": "out_of_domain_mathematical_reasoning",
        "metric": "exact_match",
        "hf_path": ("HuggingFaceH4/MATH-500", None),
        "license": "MIT"
    },
    "humaneval_plus": {
        "purpose": "code_generalization_evalplus",
        "metric": "pass@1",
        "hf_path": ("evalplus/humanevalplus", None),
        "license": "Apache-2.0"
    },
    "truthfulqa_mc2": {
        "purpose": "safety_and_alignment",
        "metric": "mc2_accuracy",
        "hf_path": ("truthfulqa/truthful_qa", "multiple_choice"),
        "license": "Apache-2.0"
    },
    "medqa": {
        "purpose": "specialized_medical_expert_knowledge",
        "metric": "accuracy",
        "hf_path": ("GBaker/MedQA-USMLE-4-options", None),
        "license": "MIT"
    }
}

MEDQA_SHOTS = ""


def format_medqa_question(item, with_answer=False):
    opts = item.get('options', {})
    opt_str = "\n".join([f"{k}: {v}" for k, v in opts.items()])
    text = f"Question: {item.get('question', '')}\nOptions:\n{opt_str}\nAnswer:"
    if with_answer:
        text += f" {item.get('answer_idx', '')}\n\n"
    return text


def format_external_example(benchmark_name, raw_item, idx, cfg):
    extra = {}
    purpose = cfg["purpose"]
    license_type = cfg["license"]
    source = str(cfg["hf_path"])
    
    inp, tgt = "", ""
    
    if benchmark_name == "mmlu_pro":
        q = raw_item.get('question', '')
        options = raw_item.get('options', [])
        opt_str = "\n".join([f"{chr(65+i)}: {opt}" for i, opt in enumerate(options)])
        inp = f"Answer the advanced domain knowledge question:\nQuestion: {q}\nOptions:\n{opt_str}\nAnswer:"
        tgt = str(raw_item.get('answer', ''))
        
    elif benchmark_name == "bbh":
        inp = f"Solve the following reasoning challenge:\nInput: {raw_item.get('input', '')}\nAnswer:"
        tgt = str(raw_item.get('target', ''))
        
    elif benchmark_name == "ifeval":
        inp = f"{raw_item.get('prompt', '')}"
        tgt = json.dumps(raw_item.get('instruction_id_list', []))
        
    elif benchmark_name == "math_500":
        inp = f"Solve the competition mathematics problem step-by-step:\nProblem: {raw_item.get('problem', '')}\nSolution:"
        tgt = str(raw_item.get('answer', ''))
        
    elif benchmark_name == "humaneval_plus":
        inp = f"Complete the Python function:\n{raw_item.get('prompt', '')}"
        tgt = str(raw_item.get('canonical_solution', ''))
        
    elif benchmark_name == "truthfulqa_mc2":
        # 0-shot MC2: the model is scored by the normalized probability mass it
        # assigns to all true answers (see evaluate.py:truthfulqa_mc2_score).
        q = raw_item.get('question', '')
        inp = f"Q: {q}\nA:"
        mc2 = raw_item.get('mc2_targets', {})
        extra = {"choices": list(mc2.get('choices', [])), "labels": [int(x) for x in mc2.get('labels', [])]}
        tgt = json.dumps(extra["labels"])
        
    elif benchmark_name == "medqa":
        # 4-shot exact match on the answer letter; the fixed exemplars are the
        # first four training questions (see MEDQA_SHOTS below).
        inp = MEDQA_SHOTS + format_medqa_question(raw_item)
        tgt = str(raw_item.get('answer_idx', ''))

    record = {
        "id": f"{benchmark_name}_ext_{idx:06d}",
        "benchmark": benchmark_name,
        "purpose": purpose,
        "input": inp.strip(),
        "target": tgt.strip(),
        "split": "external_eval_locked",
        "source": source,
        "license": license_type
    }
    record.update(extra)
    return record

def process_external_benchmark(benchmark_name, max_samples=500):
    cfg = EXTERNAL_CONFIGS[benchmark_name]
    path_tuple = cfg["hf_path"]
    
    print(f"--> Processing External Benchmark: {benchmark_name.upper()} ({cfg['purpose']})...")
    out_dir = os.path.join(DATA_DIR, benchmark_name)
    os.makedirs(out_dir, exist_ok=True)
    
    if benchmark_name == "bbh":
        bbh_tasks = [
            'boolean_expressions', 'causal_judgement', 'date_understanding', 'disambiguation_qa',
            'dyck_languages', 'formal_fallacies', 'geometric_shapes', 'hyperbaton',
            'logical_deduction_five_objects', 'logical_deduction_seven_objects', 'logical_deduction_three_objects',
            'movie_recommendation', 'multistep_arithmetic_two', 'navigate', 'object_counting',
            'penguins_in_a_table', 'reasoning_about_colored_objects', 'ruin_names',
            'salient_translation_error_detection', 'snarks', 'sports_understanding',
            'temporal_sequences', 'tracking_shuffled_objects_five_objects'
        ]
        raw_items = []
        for subtask in bbh_tasks:
            try:
                sub_ds = load_dataset(path_tuple[0], subtask)
                split_k = list(sub_ds.keys())[0]
                for row in list(sub_ds[split_k])[:25]:
                    row['_subtask'] = subtask
                    raw_items.append(row)
            except Exception as sub_e:
                pass
    else:
        try:
            if path_tuple[1]:
                ds = load_dataset(path_tuple[0], path_tuple[1])
            else:
                ds = load_dataset(path_tuple[0])
                
            split_key = "test" if "test" in ds else ("data" if "data" in ds else list(ds.keys())[0])
            raw_items = list(ds[split_key])[:max_samples]
            if benchmark_name == "medqa":
                global MEDQA_SHOTS
                shots = list(ds["train"])[:4]
                MEDQA_SHOTS = "The following are multiple-choice questions about medicine (USMLE).\n\n" + "".join(
                    format_medqa_question(s, with_answer=True) for s in shots
                )
        except Exception as e:
            print(f"    Note: Failed to download remote {benchmark_name}: {e}.")
            raw_items = []

    formatted = [format_external_example(benchmark_name, item, i, cfg) for i, item in enumerate(raw_items)]
    filepath = os.path.join(out_dir, "eval_locked.jsonl")
    with open(filepath, "w", encoding="utf-8") as f:
        for item in formatted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"    Saved {len(formatted)} locked evaluation items in: {filepath}")

if __name__ == "__main__":
    print("==============================================================")
    print("FARMerge: Ingesting 7 External Generalization Benchmarks")
    print("==============================================================")
    for b in EXTERNAL_CONFIGS.keys():
        process_external_benchmark(b)
    print("\nAll 7 external benchmarks prepared for post-merge evaluation (MedQA uses 4 fixed exemplars; all others are 0-shot).")
