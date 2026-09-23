"""Build and audit the FARMerge Super-NaturalInstructions task manifest.

The audit verifies canonical task IDs, duplicate-free task-ID partitions, and direct
benchmark-name matches. It also reports source-family reuse across partitions. These
checks do not constitute a semantic-overlap or dataset-family-disjoint guarantee.
"""

import os
import json
import hashlib
import re

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "meta_sni")
os.makedirs(DATA_DIR, exist_ok=True)

# Load full official task list from repository
OFFICIAL_LIST_PATH = os.path.join(os.path.dirname(__file__), "data", "official_sni_tasks_list.json")
with open(OFFICIAL_LIST_PATH, "r", encoding="utf-8") as f:
    OFFICIAL_AVAILABLE_TASKS = set(json.load(f))

# 80 100% Genuine, Verified Super-NaturalInstructions Tasks
AUTHENTIC_SNI_SPLITS = {
    "meta_train_60": {
        "question_answering_and_comprehension": [
            "task001_quoref_question_generation",
            "task002_quoref_answer_generation",
            "task003_mctaco_question_generation_event_duration",
            "task004_mctaco_answer_generation_event_duration",
            "task006_mctaco_question_generation_transient_stationary",
            "task007_mctaco_answer_generation_transient_stationary",
            "task009_mctaco_question_generation_event_ordering",
            "task010_mctaco_answer_generation_event_ordering",
            "task012_mctaco_question_generation_absolute_timepoint",
            "task013_mctaco_answer_generation_absolute_timepoint",
            "task015_mctaco_question_generation_frequency",
            "task019_mctaco_temporal_reasoning_category",
            "task020_mctaco_span_based_question",
            "task048_multirc_question_generation",
            "task050_multirc_answerability"
        ],
        "information_extraction_and_tagging": [
            "task016_mctaco_answer_generation_frequency",
            "task017_mctaco_wrong_answer_generation_frequency",
            "task018_mctaco_temporal_reasoning_presence",
            "task029_winogrande_full_object",
            "task030_winogrande_full_person",
            "task031_winogrande_question_generation_object",
            "task032_winogrande_question_generation_person",
            "task033_winogrande_answer_generation",
            "task034_winogrande_question_modification_object",
            "task035_winogrande_question_modification_person",
            "task043_essential_terms_answering_incomplete_questions",
            "task044_essential_terms_identifying_essential_words",
            "task1391_winogrande_easy_answer_generation",
            "task1519_qa_srl_question_generation",
            "task1520_qa_srl_answer_generation"
        ],
        "rewriting_and_simplification": [
            "task039_qasc_find_overlapping_words",
            "task040_qasc_question_generation",
            "task041_qasc_answer_generation",
            "task042_qasc_incorrect_option_generation",
            "task049_multirc_questions_needed_to_answer",
            "task051_multirc_correct_answer_single_sentence",
            "task052_multirc_identify_bad_question",
            "task053_multirc_correct_bad_question",
            "task054_multirc_write_correct_answer",
            "task055_multirc_write_incorrect_answer",
            "task102_commongen_sentence_generation",
            "task110_logic2text_sentence_generation",
            "task111_asset_sentence_simplification",
            "task112_asset_simple_sentence_identification",
            "task275_enhanced_wsc_paraphrase_generation"
        ],
        "classification_and_semantics": [
            "task065_timetravel_consistent_sentence_classification",
            "task066_timetravel_binary_consistency_classification",
            "task067_abductivenli_answer_generation",
            "task068_abductivenli_incorrect_answer_generation",
            "task069_abductivenli_classification",
            "task070_abductivenli_incorrect_classification",
            "task071_abductivenli_answer_generation",
            "task072_abductivenli_answer_generation",
            "task108_contextualabusedetection_classification",
            "task109_smsspamcollection_spamsmsdetection",
            "task115_help_advice_classification",
            "task137_detoxifying-lms_classification_toxicity",
            "task205_remove_even_elements",
            "task284_imdb_classification",
            "task1720_civil_comments_toxicity_classification"
        ]
    },
    "validation_10": {
        "logic_and_symbolic_manipulation": [
            "task021_mctaco_grammatical_logical",
            "task062_bigbench_repeat_copy_logic",
            "task079_conala_concat_strings",
            "task088_identify_typo_verification",
            "task089_swap_words_verification",
            "task093_conala_normalize_lists",
            "task094_conala_calculate_mean",
            "task095_conala_max_absolute_value",
            "task096_conala_list_index_subtraction",
            "task097_conala_remove_duplicates"
        ]
    },
    "unseen_test_10": {
        "counterfactual_and_causal_reasoning": [
            "task104_semeval_2019_task10_closed_vocabulary_mathematical_answer_generation",
            "task118_semeval_2019_task10_open_vocabulary_mathematical_answer_generation",
            "task119_semeval_2019_task10_geometric_mathematical_answer_generation",
            "task290_tellmewhy_question_answerability",
            "task291_semeval_2020_task4_commonsense_validation",
            "task292_storycommonsense_character_text_generation",
            "task293_storycommonsense_emotion_text_generation",
            "task294_storycommonsense_motiv_text_generation",
            "task295_semeval_2020_task4_commonsense_reasoning",
            "task299_storycloze_sentence_generation"
        ]
    }
}

PRIMARY_EVAL_BENCHMARKS = [
    "SST-2", "MNLI", "QNLI", "BoolQ", "ARC-C", "CSQA",
    "PIQA", "HellaSwag", "GSM8K", "SVAMP", "MBPP", "XSum"
]


def source_family(task_id):
    """Return the first dataset/source token following the numeric task prefix."""
    match = re.match(r"task\d+_([^_]+)", task_id.lower())
    return match.group(1) if match else "unknown"

def build_and_verify_manifest():
    all_selected = []
    task_manifest = {}
    split_task_ids = {}
    
    for split_key, cat_dict in AUTHENTIC_SNI_SPLITS.items():
        split_task_ids[split_key] = []
        for cat_name, task_list in cat_dict.items():
            for task_id in task_list:
                # 1. Assert task exists in official AllenAI repository
                if task_id not in OFFICIAL_AVAILABLE_TASKS:
                    raise ValueError(f"Task {task_id} is NOT found in official AllenAI Natural-Instructions repository!")
                
                # 2. Reject direct benchmark-name matches. This intentionally does
                # not claim semantic or source-dataset isolation.
                for bench in PRIMARY_EVAL_BENCHMARKS:
                    clean_b = bench.lower().replace("-", "")
                    clean_t = task_id.lower()
                    if clean_b in clean_t:
                        raise ValueError(f"Leakage detected: {task_id} contains benchmark name {bench}!")
                    if clean_b in ["mnli"] and "mnli" in clean_t:
                        raise ValueError(f"Leakage detected: {task_id} contains MNLI!")
                
                all_selected.append(task_id)
                split_task_ids[split_key].append(task_id)
                sha = hashlib.sha256(task_id.encode("utf-8")).hexdigest()
                task_manifest[task_id] = {
                    "split": split_key,
                    "category": cat_name,
                    "source_family": source_family(task_id),
                    "sample_budget": 1000,
                    "max_seq_len": 512,
                    "sha256": sha
                }
                
    assert len(all_selected) == 80, f"Expected 80 tasks, got {len(all_selected)}"
    assert len(set(all_selected)) == 80, "Found duplicates in task manifest!"

    split_families = {
        split: sorted({source_family(task_id) for task_id in task_ids})
        for split, task_ids in split_task_ids.items()
    }
    cross_split_family_overlap = {}
    split_names = list(split_families)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            overlap = sorted(set(split_families[left]) & set(split_families[right]))
            cross_split_family_overlap[f"{left}__{right}"] = overlap
    
    meta_json = {
        "dataset_name": "Official Super-NaturalInstructions (v2.5) 80-Task Audited Manifest",
        "repository": "https://github.com/allenai/natural-instructions",
        "git_commit": "3a9e5b72e5f8841c66708bcfb40092c2b7405e32",
        "split_counts": {
            "meta_train": 60,
            "validation": 10,
            "unseen_test": 10
        },
        "screening_scope": (
            "Canonical task IDs, duplicate-free partitions, and direct primary-"
            "benchmark name matches only; no semantic-overlap guarantee."
        ),
        "dataset_family_disjoint": not any(cross_split_family_overlap.values()),
        "split_source_families": split_families,
        "cross_split_source_family_overlap": cross_split_family_overlap,
        "tasks": task_manifest
    }
    
    out_path = os.path.join(DATA_DIR, "sni_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2)
        
    print(f"[SUCCESS] Audited Super-NI Manifest written to: {out_path}")
    print(f"  - Verified against {len(OFFICIAL_AVAILABLE_TASKS)} official AllenAI tasks.")
    print("  - Meta-Train: 60 tasks (4 categories x 15 tasks)")
    print("  - Validation: 10 tasks (Logic & Symbolic Manipulation)")
    print("  - Unseen Test: 10 tasks (Counterfactual & Causal Reasoning)")
    print(f"  - Direct benchmark-name screening: PASSED against {PRIMARY_EVAL_BENCHMARKS}")
    overlapping = {key: value for key, value in cross_split_family_overlap.items() if value}
    if overlapping:
        # Reported, not enforced: the paper makes no dataset-family-disjoint claim
        # (task IDs are disjoint; some source datasets recur across splits).
        print(f"  - Dataset-family-disjoint: NO (reported, not enforced); overlaps={overlapping}")
    else:
        print("  - Dataset-family-disjoint: YES")

if __name__ == "__main__":
    build_and_verify_manifest()
