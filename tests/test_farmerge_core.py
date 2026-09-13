"""Tensor-level regression tests for the FARMerge paper implementation."""

from __future__ import annotations

import unittest

import torch

from farmerge.encoder import ComponentGate, FunctionalSetEncoder, SymmetricInteractionHeads
from farmerge.interference import normalized_nonadditivity, signed_relative_retention
from farmerge.merging import (
    compact_svd_from_lora,
    compact_truncated_synthesis,
    straight_through_truncated_svd,
)
from farmerge.training import GateEpisodeBank, ste_gated_linear
from farmerge.probing import FunctionalProber, Probe
from farmerge.metrics import (
    family_disjoint_metrics,
    interference_drop_metrics,
    interference_metrics,
    validate_family_disjoint_records,
)
from farmerge.merging import CompactSVD
from farmerge.tada import (
    TADAConfig,
    joint_uv_overlap,
    tada_kway_component_weights,
    tada_pair_calibrated_scores,
)


class ProbeTests(unittest.TestCase):
    def test_large_grouped_dictionary_is_sampled_evenly(self) -> None:
        prober = FunctionalProber.__new__(FunctionalProber)
        prober.probes = [
            Probe(f"{category}_{index}", category, f"{category} prompt {index}")
            for category in FunctionalProber.EXPECTED_BALANCED_COUNTS
            for index in range(128)
        ]
        selected = prober.get_probes(limit=64)
        counts = {
            category: sum(probe.category == category for probe in selected)
            for category in FunctionalProber.EXPECTED_BALANCED_COUNTS
        }
        self.assertEqual(counts, FunctionalProber.EXPECTED_BALANCED_COUNTS)

    def test_probe_limit_cannot_exceed_dictionary(self) -> None:
        prober = FunctionalProber.__new__(FunctionalProber)
        prober.probes = [
            Probe(f"p{index}", "general_instruction", f"prompt {index}")
            for index in range(4)
        ]
        with self.assertRaisesRegex(ValueError, "dictionary contains"):
            prober.get_probes(limit=5)


class EncoderTests(unittest.TestCase):
    def test_probe_permutation_invariance(self) -> None:
        torch.manual_seed(7)
        encoder = FunctionalSetEncoder(
            input_dim=4,
            hidden_dim=8,
            embed_dim=6,
            num_layers=2,
            num_heads=2,
            max_layers=8,
            dropout=0.0,
        ).eval()
        signature = torch.randn(2, 3, 5, 4)
        permutation = torch.tensor([3, 0, 4, 1, 2])
        expected = encoder(signature)
        actual = encoder(signature[:, :, permutation])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_interaction_heads_are_symmetric_and_bounded(self) -> None:
        torch.manual_seed(11)
        heads = SymmetricInteractionHeads(embed_dim=6, hidden_dim=8, dropout=0.0).eval()
        z_i, z_j = torch.randn(4, 6), torch.randn(4, 6)
        retention_ij, interference_ij = heads(z_i, z_j)
        retention_ji, interference_ji = heads(z_j, z_i)
        torch.testing.assert_close(retention_ij, retention_ji)
        torch.testing.assert_close(interference_ij, interference_ji)
        self.assertTrue(torch.all((-1.0 <= retention_ij) & (retention_ij <= 1.0)))
        self.assertTrue(torch.all((0.0 <= interference_ij) & (interference_ij <= 1.0)))

    def test_gate_outputs_one_probability_per_component(self) -> None:
        gate = ComponentGate(
            embed_dim=6,
            layer_embedding_dim=8,
            max_layers=4,
            hidden_dim=0,
            dropout=0.0,
        )
        components = 9
        values = gate(
            gamma=torch.rand(components),
            rho=torch.randn(components, 3),
            task_embedding=torch.randn(components, 6),
            mean_retention=torch.randn(components),
            mean_nonadditivity=torch.rand(components),
            layer_index=torch.zeros(components, dtype=torch.long),
            layer_embedding=torch.randn(8),
        )
        self.assertEqual(values.shape, (components,))
        self.assertTrue(torch.all((0.0 <= values) & (values <= 1.0)))


class TargetTests(unittest.TestCase):
    def test_additive_pair_has_zero_nonadditivity(self) -> None:
        torch.manual_seed(13)
        signature_i = torch.randn(3, 5, 4)
        signature_j = torch.randn(3, 5, 4)
        pair = 0.5 * (signature_i + signature_j)
        value = normalized_nonadditivity(signature_i, signature_j, pair)
        torch.testing.assert_close(value, torch.tensor(0.0))

    def test_nonadditivity_and_retention_are_bounded(self) -> None:
        value = normalized_nonadditivity(
            torch.ones(2, 3, 4),
            -torch.ones(2, 3, 4),
            torch.ones(2, 3, 4),
        )
        self.assertGreaterEqual(float(value), 0.0)
        self.assertLessEqual(float(value), 1.0)
        retention = signed_relative_retention(
            torch.tensor(-100.0),
            torch.tensor(1.0),
            torch.tensor(100.0),
            torch.tensor(1.0),
        )
        self.assertGreaterEqual(float(retention), -1.0)
        self.assertLessEqual(float(retention), 1.0)


class MetricTests(unittest.TestCase):
    def test_interference_metrics_reward_perfect_predictions(self) -> None:
        values = [0.05, 0.20, 0.70, 0.90]
        metrics = interference_metrics(values, values, harm_threshold=0.5, calibration_bins=4)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)
        self.assertAlmostEqual(metrics["ece"], 0.0)

    def test_drop_metrics_use_fixed_linear_calibration(self) -> None:
        scores = [0.1, 0.3, 0.7, 0.9]
        drops = [1.0, 3.0, 7.0, 9.0]
        metrics = interference_drop_metrics(
            scores,
            drops,
            calibration_slope=10.0,
            calibration_intercept=0.0,
            harm_threshold_points=5.0,
            calibration_bins=4,
        )
        self.assertAlmostEqual(metrics["mae_points"], 0.0)
        self.assertAlmostEqual(metrics["auroc"], 1.0)
        self.assertAlmostEqual(metrics["auprc"], 1.0)

    def test_family_disjoint_metadata_rejects_leakage(self) -> None:
        leaking = [{
            "family": "llama",
            "held_out_family": "llama",
            "train_families": ["llama", "mistral"],
            "prediction": 0.1,
            "target": 0.2,
        }]
        with self.assertRaisesRegex(ValueError, "leaks held-out family"):
            validate_family_disjoint_records(leaking)

    def test_family_disjoint_metrics_are_reported_per_fold(self) -> None:
        records = []
        for family, train in (("llama", ["mistral"]), ("mistral", ["llama"])):
            for prediction, target in ((0.1, 0.1), (0.8, 0.9)):
                records.append({
                    "family": family,
                    "held_out_family": family,
                    "train_families": train,
                    "prediction": prediction,
                    "target": target,
                })
        report = family_disjoint_metrics(records, harm_threshold=0.5)
        self.assertEqual(set(report), {"llama", "mistral"})


class SynthesisTests(unittest.TestCase):
    def test_compact_lora_svd_reconstructs_scaled_update(self) -> None:
        torch.manual_seed(17)
        b_factor = torch.randn(7, 3)
        a_factor = torch.randn(3, 5)
        decomposition = compact_svd_from_lora(b_factor, a_factor, scaling=0.25)
        reconstructed = (decomposition.u * decomposition.s.unsqueeze(0)) @ decomposition.v.T
        expected = 0.25 * (b_factor @ a_factor)
        torch.testing.assert_close(reconstructed, expected, rtol=1e-4, atol=1e-5)

    def test_compact_synthesis_matches_dense_tsvd(self) -> None:
        torch.manual_seed(19)
        left = torch.randn(7, 5)
        right = torch.randn(6, 5)
        b_star, a_star = compact_truncated_synthesis(left, right, target_rank=3)
        dense = left @ right.T
        u, singular, vh = torch.linalg.svd(dense, full_matrices=False)
        expected = (u[:, :3] * singular[:3].unsqueeze(0)) @ vh[:3]
        self.assertEqual(b_star.shape, (7, 3))
        self.assertEqual(a_star.shape, (3, 6))
        torch.testing.assert_close(b_star @ a_star, expected, rtol=1e-4, atol=1e-5)

    def test_fixed_rank_padding_preserves_update(self) -> None:
        torch.manual_seed(23)
        left = torch.randn(4, 2)
        right = torch.randn(3, 2)
        b_star, a_star = compact_truncated_synthesis(left, right, target_rank=6)
        self.assertEqual(b_star.shape, (4, 6))
        self.assertEqual(a_star.shape, (6, 3))
        torch.testing.assert_close(b_star @ a_star, left @ right.T, rtol=1e-4, atol=1e-5)

    def test_tsvd_uses_identity_straight_through_gradient(self) -> None:
        torch.manual_seed(29)
        matrix = torch.randn(5, 4, requires_grad=True)
        straight_through_truncated_svd(matrix, rank=1).sum().backward()
        torch.testing.assert_close(matrix.grad, torch.ones_like(matrix))

    def test_low_memory_gated_linear_has_ste_gate_gradient(self) -> None:
        torch.manual_seed(31)
        inputs = torch.randn(2, 3, requires_grad=True)
        gates = torch.rand(2, requires_grad=True)
        left = torch.randn(2, 4)
        right = torch.randn(2, 3)
        with torch.no_grad():
            b_star, a_star = compact_truncated_synthesis(
                (left * gates.detach().unsqueeze(1)).T,
                right.T,
                target_rank=2,
            )
        output = ste_gated_linear(inputs, gates, left, right, b_star, a_star)
        dense = (left * gates.detach().unsqueeze(1)).T @ right
        torch.testing.assert_close(output, inputs.detach() @ dense.T, rtol=1e-4, atol=1e-5)

        upstream = torch.randn_like(output)
        output.backward(upstream)
        expected_gate_gradient = (
            (inputs.detach() @ right.T) * (upstream @ left.T)
        ).sum(dim=0)
        expected_input_gradient = (upstream @ b_star) @ a_star
        torch.testing.assert_close(gates.grad, expected_gate_gradient, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(inputs.grad, expected_input_gradient, rtol=1e-4, atol=1e-5)


class TADATests(unittest.TestCase):
    @staticmethod
    def decomposition(scale: float = 1.0) -> CompactSVD:
        return CompactSVD(
            u=torch.eye(3, 2),
            s=torch.tensor([2.0, 0.5]) * scale,
            v=torch.eye(3, 2),
        )

    def test_joint_uv_overlap_detects_identical_components(self) -> None:
        overlap = joint_uv_overlap(self.decomposition(), self.decomposition())
        torch.testing.assert_close(overlap, torch.eye(2))

    def test_pair_calibration_is_invariant_to_adapter_rescaling(self) -> None:
        torch.manual_seed(41)
        task = self.decomposition()
        domain = self.decomposition(scale=0.7)
        domain_inputs = torch.randn(16, 3)
        general_inputs = torch.randn(16, 3)
        expected = tada_pair_calibrated_scores(
            task, domain, domain_inputs, general_inputs
        )
        actual = tada_pair_calibrated_scores(
            self.decomposition(scale=4.0),
            self.decomposition(scale=0.7 * 9.0),
            domain_inputs,
            general_inputs,
        )
        torch.testing.assert_close(actual, expected)

    def test_kway_extension_suppresses_overlapping_components(self) -> None:
        torch.manual_seed(43)
        current = self.decomposition()
        config = TADAConfig(overlap_threshold=0.10)
        gates = tada_kway_component_weights(
            current,
            [self.decomposition()],
            torch.randn(32, 3),
            config,
        )
        torch.testing.assert_close(gates, torch.zeros_like(gates))


class EpisodeBankTests(unittest.TestCase):
    def test_component_bank_materializes_only_selected_tasks(self) -> None:
        torch.manual_seed(37)
        task_count, rank, output_width, input_width = 3, 2, 4, 3
        modules = {
            "model.layers.0.proj.weight": {
                "left": [torch.randn(rank, output_width) for _ in range(task_count)],
                "right": [
                    torch.linalg.qr(torch.randn(input_width, rank), mode="reduced").Q.T
                    for _ in range(task_count)
                ],
                "gamma": [torch.full((rank,), 0.5) for _ in range(task_count)],
                "layer_index": 0,
            }
        }
        bank = GateEpisodeBank(
            signatures=torch.randn(task_count, 2, 5, 6),
            modules=modules,
            episode_records=[
                {
                    "task_indices": [0, 2],
                    "validation_batches": [
                        {
                            "input_ids": torch.ones(1, 2, dtype=torch.long),
                            "labels": torch.ones(1, 2, dtype=torch.long),
                        }
                    ],
                }
            ],
        )
        episode = bank[0]
        self.assertEqual(episode.signatures.shape, (2, 2, 5, 6))
        self.assertEqual(episode.gamma.shape, (4,))
        self.assertEqual(episode.rho.shape, (4, 3))
        self.assertEqual(episode.modules["model.layers.0.proj.weight"].left.shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
