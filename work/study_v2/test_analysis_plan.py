"""Count, alias, pairing, and sign checks for the outcome-free contrast registry."""
from collections import Counter
import json
import math
import unittest
from design import Design
from analysis_plan import build_contrasts, analysis_manifest, equality_checks, EXPECTED_FAMILY_COUNTS


class AnalysisPlanChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design()
        cls.contrasts = build_contrasts(cls.design)

    def test_exact_family_counts(self):
        counts = Counter(c["family"] for c in self.contrasts)
        self.assertEqual(dict(counts), EXPECTED_FAMILY_COUNTS)
        self.assertEqual(len(self.contrasts), 5176)

    def test_primary_has_endpoint_and_direct_mixing_contrasts(self):
        primary = [c for c in self.contrasts if c["family"] == "primary"]
        self.assertEqual(Counter(c["kind"] for c in primary), {
            "endpoint_threat_effect": 648,
            "difference_in_threat_effect_by_mixing": 144})
        self.assertTrue(all(c["graph_count"] == 30 and c["draws"] == 2 for c in primary))

    def test_all_physical_ids_resolve_and_pairings_are_available(self):
        for contrast in self.contrasts:
            for ident in contrast["weights"]:
                self.assertIn(ident, self.design.by_id)
                self.assertGreaterEqual(self.design.by_id[ident].graphs, contrast["graph_count"])
                self.assertGreaterEqual(self.design.by_id[ident].draws, contrast["draws"])

    def test_weights_cancel_and_structural_zeros_are_explicit(self):
        for contrast in self.contrasts:
            self.assertEqual(sum(contrast["weights"].values()), 0)
            self.assertTrue(all(math.isfinite(w) and w != 0 for w in contrast["weights"].values()))
            self.assertEqual(contrast["structurally_zero"], not contrast["weights"])
        zeros = Counter(c["family"] for c in self.contrasts if c["structurally_zero"])
        self.assertEqual(dict(zeros), {"M6": 36, "M10": 36})

    def test_unique_ids_and_json_roundtrip(self):
        self.assertEqual(len({c["id"] for c in self.contrasts}), len(self.contrasts))
        self.assertEqual(json.loads(json.dumps(self.contrasts)), self.contrasts)

    def test_replication_counts_by_family(self):
        for contrast in self.contrasts:
            expected = 30 if contrast["family"] in ("primary", "supporting", "M2", "M3") else (
                10 if contrast["family"] in ("M11", "M12") else 20)
            self.assertEqual(contrast["graph_count"], expected)
            self.assertEqual(contrast["draws"], 2)

    def test_endpoint_contrast_is_high_minus_low(self):
        sample = next(c for c in self.contrasts if c["family"] == "primary"
                      and c["kind"] == "endpoint_threat_effect")
        self.assertEqual(len(sample["weights"]), 2)
        for ident, weight in sample["weights"].items():
            scenario = self.design.by_id[ident]
            self.assertEqual(weight, 1 if scenario.threat == 1 else -1)

    def test_mixing_interaction_is_difference_of_threat_effects(self):
        samples = [c for c in self.contrasts if c["kind"] == "difference_in_threat_effect_by_mixing"]
        self.assertEqual({(c["condition"]["mu_low"], c["condition"]["mu_high"]) for c in samples},
                         {(.02, .15), (.15, .5)})
        for sample in samples:
            self.assertEqual(len(sample["weights"]), 4)
            for ident, weight in sample["weights"].items():
                scenario = self.design.by_id[ident]
                expected = (1 if scenario.mu == sample["condition"]["mu_high"] else -1)
                expected *= 1 if scenario.threat == 1 else -1
                self.assertEqual(weight, expected)

    def test_supporting_uses_final_community_beliefs_and_fixed_B_amplification(self):
        supporting = [c for c in self.contrasts if c["family"] == "supporting"]
        self.assertEqual(Counter(c["metric"] for c in supporting), {
            "group1_share_rate": 324, "low_belief_rate": 324,
            "group0_mean_belief": 324, "group1_mean_belief": 324})

    def test_M2_M3_use_correct_threat_and_cached_main_baselines(self):
        for contrast in self.contrasts:
            if contrast["family"] not in ("M2", "M3"):
                continue
            pos = [self.design.by_id[i] for i, w in contrast["weights"].items() if w == 1]
            neg = [self.design.by_id[i] for i, w in contrast["weights"].items() if w == -1]
            self.assertEqual(len(pos), 1)
            self.assertEqual(len(neg), 1)
            self.assertEqual(pos[0].threat, 1 if contrast["family"] == "M2" else .5)
            self.assertEqual(neg[0].module, "M1")
            self.assertEqual(neg[0].threat, 0)

    def test_control_differences_include_own_and_main_baselines(self):
        for family in ("M5", "M7", "M8", "M9", "M11", "M12"):
            c = next(c for c in self.contrasts if c["family"] == family
                     and c["kind"] == "control_minus_main_threat_effect")
            own_high = next(self.design.by_id[i] for i, w in c["weights"].items()
                            if w == 1 and self.design.by_id[i].module == family)
            expected = {}
            for ident, weight in [(own_high.id, 1), (own_high.baseline_id, -1),
                                  (self.design.main(own_high.mu, own_high.q, own_high.beta_N, 1, own_high.mode), -1),
                                  (self.design.main(own_high.mu, own_high.q, own_high.beta_N, 0, own_high.mode), 1)]:
                expected[ident] = expected.get(ident, 0) + weight
            self.assertEqual(c["weights"], {i: float(w) for i, w in expected.items() if w})

    def test_M6_cached_reference_is_exact_zero_only_for_method_difference(self):
        cached = [c for c in self.contrasts if c["family"] == "M6" and c["condition"]["cached_reference"]]
        self.assertEqual(len(cached), 72)
        for contrast in cached:
            is_method = contrast["kind"] == "control_minus_main_threat_effect"
            self.assertEqual(contrast["structurally_zero"], is_method)
            self.assertTrue(all(self.design.by_id[i].module == "M1" for i in contrast["weights"]))

    def test_M10_h0_alias_does_not_erase_comparison_to_main_direct(self):
        h0 = [c for c in self.contrasts if c["family"] == "M10" and c["condition"]["h"] == 0]
        self.assertEqual(len(h0), 72)
        for contrast in h0:
            within = contrast["kind"] == "within_control_threat_effect"
            self.assertEqual(contrast["structurally_zero"], within)
            if not within:
                high = next(self.design.by_id[i] for i, w in contrast["weights"].items() if w == -1)
                self.assertEqual(high.module, "M1")
                self.assertEqual(high.mode, "direct")
                self.assertEqual(high.threat, 1)

    def test_M4_checks_separate_public_observables_from_belief(self):
        checks = equality_checks(self.design)
        self.assertEqual(len(checks), 72)
        self.assertNotIn("M4", {c["family"] for c in self.contrasts})
        for check in checks:
            self.assertIn(check["scenario_id"], self.design.by_id)
            self.assertIn(check["reference_id"], self.design.by_id)
            self.assertEqual(check["graph_count"], 20)
            self.assertNotIn("belief", check["required_equal"])
            self.assertNotIn("low_belief_rate", check["required_equal"])
            self.assertIn("belief", check["not_required_equal"])

    def test_inference_metadata_preserves_scope_and_margins(self):
        manifest = analysis_manifest(self.design)
        self.assertEqual(manifest["inference"]["bootstrap_replicates"], 5000)
        self.assertEqual(manifest["inference"]["coverage"], .95)
        self.assertEqual(manifest["inference"]["primary_joint_family"]["contrasts"], 792)
        self.assertEqual(manifest["regime_rules"]["main_margin"], .02)
        self.assertEqual(manifest["regime_rules"]["sensitivity_margins"], [.01, .05])
        self.assertEqual(manifest["metrics"]["B"], "mean_belief")
        self.assertEqual(len(manifest["M4_structural_checks"]), 72)
        json.dumps(manifest, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
