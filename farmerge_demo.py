"""Toy numerical sanity check for FARMerge.

This file is not the paper implementation and must not be used to produce
reported results.  It uses synthetic matrices, has no trained compatibility
predictor, no transformer hooks, and no benchmark evaluation.  Its only role
is to check tensor shapes, normalized non-additivity, and LoRA refactorization.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class SetEncoder(nn.Module):
    """
    Architectural sketch only. A real implementation pools over probes within
    each site, adds layer/module identity, and is meta-trained on retention.
    """
    def __init__(self, layer_dim=512, hidden_dim=256, embed_dim=128, num_heads=4):
        super().__init__()
        self.proj = nn.Linear(layer_dim, hidden_dim)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, signatures):
        # signatures shape: [Batch, Num_Layers, Feature_Dim]
        x = self.proj(signatures)
        x = self.transformer_encoder(x)
        # Permutation invariant pooling over layers
        z = torch.mean(x, dim=1)
        return self.head(z)


class FARMergeEngine:
    """
    Core engine for computing functional interference, spectral rank utility,
    and synthesizing merged LoRA adapters.
    """
    def __init__(self, d_in=4096, d_out=4096, rank=16, probe_samples=64, tau=0.15, beta=0.25):
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.probe_samples = probe_samples
        self.tau = tau
        self.beta = beta
        
        # Synthetic probe activations and a synthetic frozen base module.
        self.probes = torch.randn(probe_samples, d_in)
        self.base_weight = torch.randn(d_out, d_in) / np.sqrt(d_in)
        self.set_encoder = SetEncoder(layer_dim=d_out, hidden_dim=256, embed_dim=128)

    def compute_functional_signature(self, delta_w, base_weight=None):
        """
        Computes a one-site toy signature after a shared nonlinearity.
        """
        with torch.no_grad():
            base_pre = torch.matmul(self.probes, self.base_weight.T)
            h_base = F.layer_norm(base_pre, [self.d_out])
            h_adapted = F.layer_norm(
                base_pre + torch.matmul(self.probes, delta_w.T), [self.d_out]
            )
            delta_h = h_adapted - h_base
        return delta_h

    def compute_nonadditivity_matrix(self, delta_ws):
        """
        Computes unsigned pairwise non-additivity N_ij. Large N_ij does not by
        itself imply destructive interference; the paper learns signed
        retention from real development adapters.
        """
        k = len(delta_ws)
        interference_matrix = np.zeros((k, k))
        signatures = [self.compute_functional_signature(dw) for dw in delta_ws]
        
        for i in range(k):
            for j in range(k):
                if i == j:
                    interference_matrix[i, j] = 0.0
                    continue
                # Simulated combined activation through the same base module.
                combined_dw = delta_ws[i] + delta_ws[j]
                h_combined = self.compute_functional_signature(combined_dw)
                h_i = signatures[i]
                h_j = signatures[j]
                
                diff = torch.norm(h_combined - (h_i + h_j), p=2, dim=-1) ** 2
                normalizer = torch.norm(h_i, p=2, dim=-1)**2 + torch.norm(h_j, p=2, dim=-1)**2 + 1e-6
                interference_matrix[i, j] = (diff / normalizer).mean().item()
        return interference_matrix

    def spectral_rank_merge(self, adapters):
        """
        Toy magnitude/subspace merge. The paper method instead consumes a
        learned compatibility graph and solves a rank-budgeted selection.
        """
        k = len(adapters)
        active_components = []
        
        # Step 1: SVD of each adapter
        decompositions = []
        for i, delta_w in enumerate(adapters):
            u, s, vh = torch.linalg.svd(delta_w, full_matrices=False)
            u = u[:, :self.rank]
            s = s[:self.rank]
            vh = vh[:self.rank, :]
            decompositions.append((u, s, vh))

        # Step 2: Compute utility and filter components
        for i in range(k):
            u_i, s_i, vh_i = decompositions[i]
            for r in range(self.rank):
                # Rank-1 component C_{i,r} = s_{i,r} * u_{i,r} * v_{i,r}^T
                c_ir = s_i[r] * torch.outer(u_i[:, r], vh_i[r, :])
                
                # Functional contribution
                delta_h_c = torch.matmul(self.probes, c_ir.T)
                gamma = torch.norm(delta_h_c, p='fro').item()
                
                # Cross-adapter interference penalty
                psi = 0.0
                for j in range(k):
                    if i != j:
                        u_j = decompositions[j][0]
                        cosine_sim = torch.abs(torch.matmul(u_i[:, r], u_j)).max().item()
                        psi += cosine_sim
                
                utility = gamma - self.beta * psi
                if utility >= self.tau:
                    active_components.append(c_ir)

        # Step 3: Synthesis & Truncated SVD
        if len(active_components) == 0:
            accumulated_w = torch.zeros(self.d_out, self.d_in)
        else:
            accumulated_w = torch.stack(active_components, dim=0).sum(dim=0)
            
        u_star, s_star, vh_star = torch.linalg.svd(accumulated_w, full_matrices=False)
        u_star = u_star[:, :self.rank]
        s_star = s_star[:self.rank]
        vh_star = vh_star[:self.rank, :]
        
        # Factorized LoRA matrices
        b_star = u_star * torch.sqrt(s_star).unsqueeze(0)
        a_star = torch.sqrt(s_star).unsqueeze(1) * vh_star
        delta_w_merged = torch.matmul(b_star, a_star)
        
        return delta_w_merged, b_star, a_star


if __name__ == "__main__":
    print("=" * 60)
    print("FARMerge toy sanity check (not a benchmark implementation)")
    print("=" * 60)
    
    torch.manual_seed(42)
    engine = FARMergeEngine(d_in=512, d_out=512, rank=8, probe_samples=32)
    
    # Generate 3 simulated task adapters
    tasks = ["Reasoning (GSM8K)", "Knowledge (MMLU)", "Code (HumanEval)"]
    adapters = []
    for _ in range(3):
        a = torch.randn(8, 512) * 0.02
        b = torch.randn(512, 8) * 0.02
        adapters.append(torch.matmul(b, a))
        
    print(f"\n[1] Computing unsigned functional non-additivity (N_ij)...")
    N_matrix = engine.compute_nonadditivity_matrix(adapters)
    for i, t1 in enumerate(tasks):
        for j, t2 in enumerate(tasks):
            if i != j:
                print(f"  • Non-additivity ({t1} <-> {t2}): {N_matrix[i, j]:.4f}")
                
    print(f"\n[2] Executing Spectral Rank Component Merge (FARMerge)...")
    merged_dw, B_star, A_star = engine.spectral_rank_merge(adapters)
    
    print(f"  • Merged LoRA Matrix Shape: {merged_dw.shape}")
    print(f"  • Low-Rank B*: {B_star.shape}, A*: {A_star.shape}")
    print(f"  • Shape/refactorization check completed; no performance claim is implied.")
    print("=" * 60)
