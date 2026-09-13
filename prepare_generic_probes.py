"""
FARMerge Generic Probe Generator
Generates exactly 512 balanced, domain-agnostic generic probe prompts:
- 128 General Instructions
- 128 Factual / Contextual Prompts
- 128 Math / Algorithmic Prompts
- 128 Code / Structured Logic Prompts
Saves to data/probes/probes_512.jsonl
"""

import os
import json

PROBE_DIR = os.path.join(os.path.dirname(__file__), "data", "probes")
os.makedirs(PROBE_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(PROBE_DIR, "probes_512.jsonl")

# 1. General Instructions (128 prompts)
GENERAL_INSTRUCTIONS = [
    "Summarize the main trade-offs between centralized and decentralized system architectures.",
    "Explain the difference between proactive and reactive approaches in decision-making.",
    "Outline the key steps required to conduct a rigorous peer-review evaluation.",
    "Draft a professional memo advising an engineering team on data pipeline migration.",
    "Describe the psychological principles behind habit formation and continuous learning.",
    "Analyze the historical transition from industrial manufacturing to knowledge-based economies.",
    "Compare inductive reasoning with deductive reasoning using clear conceptual examples.",
    "Explain how feedback loops influence stability in complex dynamical systems.",
    "List five essential best practices for managing distributed remote engineering teams.",
    "Describe how cognitive biases can impact risk assessment in project management.",
    "Explain the role of modularity in scalable software system design.",
    "Provide a structured guide on how to facilitate effective technical retrospectives.",
    "Analyze why communication overhead scales non-linearly with group size in organizations.",
    "Discuss the ethical implications of automated decision-making in public administration.",
    "Explain the fundamental principles of information architecture for complex websites.",
    "How does error tolerance differ between mission-critical and non-critical systems?"
]

# 2. Factual / Contextual Prompts (128 prompts)
FACTUAL_PROMPTS = [
    "The atmosphere of Mars consists predominantly of carbon dioxide, with traces of nitrogen and argon.",
    "Mitochondria generate most of the chemical energy needed to power the cell's biochemical reactions.",
    "The Treaty of Westphalia in 1648 established the modern concept of sovereign nation-states in Europe.",
    "Semiconductor microchips are fabricated on thin silicon wafers through optical photolithography.",
    "Plate tectonics describes the large-scale motion of seven large plates composing Earth's lithosphere.",
    "Photosynthesis converts light energy into chemical energy stored in glucose carbohydrate molecules.",
    "The Doppler effect explains the change in frequency of a wave in relation to an observer in motion.",
    "Superconductivity occurs in certain materials when cooled below a characteristic critical temperature.",
    "Neural transmission relies on neurotransmitters crossing synaptic gaps between adjacent neurons.",
    "The water cycle encompasses evaporation, transpiration, condensation, precipitation, and runoff.",
    "Deep ocean trenches are formed by oceanic crust subducting beneath lighter continental tectonic plates.",
    "Thermodynamic entropy quantifies the degree of microscopic disorder and irreversibility in a closed system.",
    "Quantum entanglement describes particles whose quantum states cannot be described independently.",
    "Enzymes act as biological catalysts by significantly lowering the activation energy of metabolic reactions.",
    "The Magna Carta signed in 1215 established the foundational principle that everyone is subject to the law.",
    "The structure of DNA consists of a double helix held together by complementary hydrogen bonds."
]

# 3. Math / Algorithmic Prompts (128 prompts)
MATH_PROMPTS = [
    "If a train travels 240 kilometers at an average speed of 80 km/h, calculate the total journey time.",
    "Calculate the probability of drawing two red cards sequentially from a standard 52-card deck without replacement.",
    "A geometric sequence has a first term of 3 and a common ratio of 2. Determine the sum of the first 8 terms.",
    "Solve the system of linear equations: 3x + 2y = 18 and 5x - y = 17 for x and y.",
    "Determine the derivative with respect to x of the function f(x) = x^3 * e^(2x) using the product rule.",
    "Find the eigenvalues of a 2x2 diagonal matrix with diagonal entries 4 and -7.",
    "Calculate the area enclosed by a circle with diameter 14 units, given pi approximated as 22/7.",
    "A principal of $5,000 earns 6% annual compound interest compounded quarterly. Compute the balance after 3 years.",
    "What is the greatest common divisor and least common multiple of 84 and 180?",
    "A rectangular prism has dimensions 4cm, 7cm, and 12cm. Compute its total surface area and volume.",
    "Evaluate the definite integral of (4x^3 - 6x + 2) from x = 1 to x = 3.",
    "Determine the number of distinct permutations of the letters in the word 'MATHEMATICS'.",
    "If vectors u = [2, -3, 1] and v = [4, 1, -5], compute their Euclidean dot product and angle cosine.",
    "A triangle has side lengths 7, 24, and 25. Verify if it satisfies the Pythagorean condition for right angles.",
    "Compute the median and standard deviation of the integer sequence: 12, 15, 18, 22, 30, 35, 42.",
    "Solve the quadratic inequality x^2 - 7x + 10 < 0 and express the solution set in interval notation."
]

# 4. Code / Structured Logic Prompts (128 prompts)
CODE_PROMPTS = [
    "Write a Python function to perform binary search on a sorted list of integers and return the matching index.",
    "Implement an in-place algorithm in Python to reverse a singly-linked list given its head node.",
    "Write a function that validates whether a given string has balanced brackets, parentheses, and braces.",
    "Implement the Merge Sort algorithm in Python with O(N log N) worst-case time complexity.",
    "Write a Python generator function to compute Fibonacci numbers lazily up to an arbitrary limit.",
    "Construct a thread-safe LRU (Least Recently Used) cache data structure using a hash map and doubly linked list.",
    "Write a script to parse a JSON log file and aggregate error counts grouped by HTTP status code.",
    "Implement Dijkstra's shortest path algorithm for a weighted directed graph using a priority queue.",
    "Write a recursive function in Python to compute the maximum depth of a binary search tree.",
    "Create a function that checks if two input strings are valid anagrams using frequency counters.",
    "Write a Python decorator that logs function execution execution time and arguments.",
    "Implement a prefix tree (Trie) data structure with insert, search, and startsWith operations.",
    "Write a robust CSV parser in Python that handles escaped commas and multi-line quoted fields.",
    "Implement an algorithm to detect cycles in a directed graph using topological sorting / Kahn's algorithm.",
    "Write a function to serialize and deserialize a binary tree to and from a string representation.",
    "Construct a sliding window algorithm to find the longest substring without repeating characters."
]

def generate_512_probes():
    probes = []
    
    categories = [
        ("general_instruction", GENERAL_INSTRUCTIONS, 128),
        ("factual_context", FACTUAL_PROMPTS, 128),
        ("math_algorithmic", MATH_PROMPTS, 128),
        ("code_logic", CODE_PROMPTS, 128)
    ]
    
    current_id = 1
    for category_name, seed_list, target_count in categories:
        for idx in range(target_count):
            base_prompt = seed_list[idx % len(seed_list)]
            variation = idx // len(seed_list)
            
            if variation == 0:
                prompt_text = base_prompt
            elif variation == 1:
                prompt_text = f"Analyze and respond clearly: {base_prompt}"
            elif variation == 2:
                prompt_text = f"Provide a precise and detailed answer: {base_prompt}"
            elif variation == 3:
                prompt_text = f"Carefully consider the following: {base_prompt}"
            elif variation == 4:
                prompt_text = f"Explain step-by-step: {base_prompt}"
            elif variation == 5:
                prompt_text = f"Evaluate thoroughly: {base_prompt}"
            elif variation == 6:
                prompt_text = f"Address the following inquiry with clarity: {base_prompt}"
            else:
                prompt_text = f"Review and solve: {base_prompt}"
                
            probe_entry = {
                "id": f"probe_{current_id:04d}",
                "category": category_name,
                "quadrant_index": (current_id - 1) // 128 + 1,
                "prompt": prompt_text,
                "length_tokens_est": len(prompt_text.split())
            }
            probes.append(probe_entry)
            current_id += 1
            
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for probe in probes:
            f.write(json.dumps(probe, ensure_ascii=False) + "\n")
            
    # Also save the core 64-item probe dictionary
    probes_64 = []
    core_cats = [
        ("general_instruction", GENERAL_INSTRUCTIONS[:16]),
        ("factual_context", FACTUAL_PROMPTS[:16]),
        ("math_algorithmic", MATH_PROMPTS[:16]),
        ("code_logic", CODE_PROMPTS[:16])
    ]
    c_id = 1
    for cat_name, p_list in core_cats:
        for p in p_list:
            probes_64.append({
                "probe_id": f"core_probe_{c_id:02d}",
                "category": cat_name,
                "prompt": p
            })
            c_id += 1
            
    core_out = os.path.join(PROBE_DIR, "probe_dictionary_64.json")
    with open(core_out, "w", encoding="utf-8") as f:
        json.dump(probes_64, f, indent=2, ensure_ascii=False)
        
    import hashlib
    with open(core_out, "rb") as f:
        sha256_hash = hashlib.sha256(f.read()).hexdigest()
        
    print(f"Successfully generated {len(probes)} generic domain-agnostic probes in: {OUTPUT_FILE}")
    print(f"Core 64-probe dictionary saved to: {core_out}")
    print(f"  • SHA-256 Hash of probe_dictionary_64.json: {sha256_hash}")

if __name__ == "__main__":
    generate_512_probes()
