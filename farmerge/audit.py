"""
FARMerge: Layer-Wise and Rank-Wise Functional Auditing Module
Provides fine-grained diagnostic transparency to trace cross-task conflicts and positive transfer.
"""

import torch
import numpy as np
from typing import List, Dict, Any

class FunctionalAuditor:
    """
    Analyzes layer-by-layer functional contributions and rank-level conflicts.
    """
    def __init__(self, num_layers: int = 32):
        self.num_layers = num_layers

    def generate_audit_report(
        self,
        signatures: List[torch.Tensor],
        task_names: List[str]
    ) -> Dict[str, Any]:
        """
        signatures: List of K tensors, each [L, N, d]
        task_names: List of K task names
        """
        k = len(task_names)
        num_layers = signatures[0].shape[0]

        layer_contributions = np.zeros((k, num_layers))
        for i in range(k):
            for l in range(num_layers):
                layer_contributions[i, l] = torch.norm(signatures[i][l], p="fro").item()
                
        # Normalize contributions
        layer_contributions /= (layer_contributions.sum(axis=1, keepdims=True) + 1e-8)

        # Layer-wise pairwise conflict
        layer_conflicts = np.zeros((num_layers,))
        for l in range(num_layers):
            conf_sum = 0.0
            pairs = 0
            for i in range(k):
                for j in range(i + 1, k):
                    cos = torch.cosine_similarity(signatures[i][l], signatures[j][l], dim=-1).mean().item()
                    # Opposition penalty
                    conf_sum += max(0.0, -cos)
                    pairs += 1
            layer_conflicts[l] = conf_sum / max(1, pairs)

        # Categorize layers
        early_conflict = float(layer_conflicts[:num_layers // 4].mean())
        mid_conflict = float(layer_conflicts[num_layers // 4 : 3 * num_layers // 4].mean())
        late_conflict = float(layer_conflicts[3 * num_layers // 4 :].mean())

        return {
            "num_tasks": k,
            "tasks": task_names,
            "num_layers": num_layers,
            "layer_contribution_matrix": layer_contributions.tolist(),
            "layer_conflict_profile": layer_conflicts.tolist(),
            "summary": {
                "early_layers_conflict_level": "Low" if early_conflict < 0.1 else "Moderate",
                "middle_layers_conflict_level": "Low" if mid_conflict < 0.1 else "Moderate",
                "late_layers_conflict_level": "High" if late_conflict > 0.2 else "Moderate"
            }
        }
