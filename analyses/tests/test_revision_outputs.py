"""Automated unit and integrity tests for all minor-revision analyses (Workstreams A and B)."""
import sys
sys.dont_write_bytecode = True
import csv
import json
import unittest
from pathlib import Path

PB = Path(__file__).resolve().parents[1]
REPL = PB.parent
R = PB / 'results'
REV_SPEC = PB / 'revision_specification.json'
sys.path.insert(0, str(PB))
import analysis_common as ac


def load(name):
    return json.loads((R / name).read_text(encoding='utf-8'))


class RevisionProvenance(unittest.TestCase):
    FILES = (
        'revision_criterion_endpoints_summary.json',
        'revision_graph_and_block_diagnostics.json',
        'revision_unified_bonferroni_summary.json',
        'revision_joint_factorial_30blk.json',
        'revision_joint_lhs_screen.json',
    )

    def test_all_revision_outputs_exist_and_hashes_match(self):
        spec_sha = ac.sha256_file(REV_SPEC)
        for name in self.FILES:
            obj = load(name)
            prov = obj['provenance']
            self.assertEqual(prov['specification_sha256'], spec_sha, name)
            self.assertEqual(prov['python'], '3.12.14', name)
            self.assertEqual(prov['numpy'], '2.3.5', name)
            for rel, h in {**prov['input_sha256'], **prov['code_sha256']}.items():
                self.assertEqual(ac.sha256_file(REPL / rel), h, f'{name}: {rel}')


class CriterionEndpointsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load('revision_criterion_endpoints_summary.json')

    def test_no_inclusive_strict_ties(self):
        self.assertEqual(self.c['inclusive_vs_strict_approx_ties'], 0)

    def test_original_studentized_m02_exact_counts(self):
        t = self.c['datasets']['original']['studentized']['by_coupled_margin']['0.02']['all']['total']
        self.assertEqual(t['all_contexts']['count'], 324)
        self.assertEqual(t['material_amplification']['count'], 217)
        self.assertEqual(t['no_material_belief_increase']['count'], 229)
        self.assertEqual(t['joint_dissociation']['count'], 124)
        self.assertEqual(t['dissoc_belief_decrease']['count'], 45)
        self.assertEqual(t['dissoc_belief_straddles_zero']['count'], 23)
        self.assertEqual(t['dissoc_belief_positive_below_margin']['count'], 56)
        self.assertEqual(t['approx_equiv_standalone']['count'], 141)
        self.assertEqual(t['approx_equiv_joint']['count'], 91)
        self.assertEqual(t['belief_decrease_joint']['count'], 45)
        self.assertEqual(t['belief_decrease_joint_overlapping_approx_equiv']['count'], 12)
        self.assertEqual(t['belief_decrease_joint_not_approx_equiv']['count'], 33)
        self.assertEqual(t['belief_decrease_joint_entire_band_below_neg_margin']['count'], 25)
        self.assertEqual(t['belief_decrease_joint_straddles_neg_margin']['count'], 8)
        self.assertEqual(t['belief_decrease_standalone']['count'], 124)
        self.assertEqual(t['both_materially_rise']['count'], 64)
        self.assertEqual(t['amp_ruled_out']['count'], 94)
        self.assertEqual(t['unresolved']['count'], 42)
        self.assertEqual(t['unresolved_amp_material_belief_straddles']['count'], 29)
        self.assertEqual(t['unresolved_amp_straddles']['count'], 13)

    def test_original_bonferroni_m02(self):
        t = self.c['datasets']['original']['bonferroni_t']['by_coupled_margin']['0.02']['all']['total']
        self.assertEqual(t['joint_dissociation']['count'], 125)
        self.assertEqual(t['belief_decrease_joint']['count'], 47)
        self.assertAlmostEqual(self.c['critical_values']['original']['bonferroni_t'], 4.671659485, places=7)

    def test_fresh92_max_upper_precision(self):
        t = self.c['datasets']['confirmation_92']['studentized']['by_coupled_margin']['0.02']['all']['total']
        hi = t['belief_decrease_joint']['B_pp']['upper_max_pp']
        self.assertLess(hi, 0.0)
        self.assertAlmostEqual(hi, -0.0005527006, places=6)

    def test_csv_row_counts_and_consistency(self):
        with open(R / 'primary_324_contexts_all_bands.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 972)
        orig_stud_diss = sum(int(r['dissoc_stud_m0p02']) for r in rows if r['sample'] == 'original')
        orig_bonf_diss = sum(int(r['dissoc_bonf_m0p02']) for r in rows if r['sample'] == 'original')
        self.assertEqual(orig_stud_diss, 124)
        self.assertEqual(orig_bonf_diss, 125)
        with open(R / 'primary_144_mixing_interactions_all_bands.csv', encoding='utf-8') as f:
            mrows = list(csv.DictReader(f))
        self.assertEqual(len(mrows), 432)


class GraphDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load('revision_graph_and_block_diagnostics.json')

    def test_all_930_graphs_and_420_populations_verified(self):
        gd = self.g['graph_diagnostics']
        self.assertEqual(gd['original']['graphs_verified'], 390)
        self.assertEqual(gd['confirmation_91']['graphs_verified'], 270)
        self.assertEqual(gd['confirmation_92']['graphs_verified'], 270)
        self.assertEqual(gd['original']['populations_verified']
                         + gd['confirmation_91']['populations_verified']
                         + gd['confirmation_92']['populations_verified'], 420)

    def test_zero_m1_seeds_outside_giant_and_realized_zero_b(self):
        for ds in ('original', 'confirmation_91', 'confirmation_92'):
            for mu, stats in self.g['graph_diagnostics'][ds]['M1_by_mu'].items():
                self.assertEqual(stats['seed_placements']['seeds_isolate'], 0, (ds, mu))
                self.assertEqual(stats['seed_placements']['seeds_outside_giant'], 0, (ds, mu))
        rd = self.g['realized_diffusion']
        self.assertEqual(rd['original']['M1_zero_endogenous_sharing'], 0)
        self.assertEqual(rd['original']['M1_positive_mu_zero_community_B_amplification'], 133)
        self.assertEqual(rd['confirmation_91']['M1_positive_mu_zero_community_B_amplification'], 103)
        self.assertEqual(rd['confirmation_92']['M1_positive_mu_zero_community_B_amplification'], 97)
        self.assertEqual(rd['original']['all_modules_zero_endogenous_sharing_count'], 2)

    def test_whole_block_isolate_exclusion(self):
        wb = self.g['block_influence']['whole_block_isolate_exclusion']
        self.assertEqual(wb['original']['isolate_blocks'], [2, 13, 25])
        self.assertEqual(wb['original']['studentized']['reduced_dissociation'], 124)
        self.assertEqual(wb['original']['studentized']['reduced_decrease'], 45)
        self.assertEqual(wb['original']['studentized']['four_class_changes_count'], 1)
        self.assertEqual(wb['original']['fixed_SE']['reduced_dissociation'], 126)
        self.assertEqual(wb['original']['fixed_SE']['reduced_decrease'], 50)
        self.assertEqual(wb['confirmation_91']['isolate_blocks'], [13])
        self.assertEqual(wb['confirmation_91']['studentized']['reduced_dissociation'], 125)
        self.assertEqual(wb['confirmation_91']['studentized']['reduced_decrease'], 51)
        self.assertEqual(wb['confirmation_92']['isolate_blocks'], [])


class UnifiedBonferroniTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u = load('revision_unified_bonferroni_summary.json')

    def test_all_12_families_present(self):
        self.assertEqual(len(self.u['families_12']), 12)
        self.assertAlmostEqual(self.u['families_12']['primary']['bonferroni_t_multiplier'], 4.671659485, places=7)
        self.assertAlmostEqual(self.u['families_12']['supporting']['bonferroni_t_multiplier'], 4.828530, places=5)
        self.assertEqual(self.u['families_12']['supporting']['m_estimable'], 1224)

    def test_m2_m3_alias_and_block_counts(self):
        al = self.u['m2_m3_direct_alias_check']
        self.assertEqual(al['contrasts_compared'], 48)
        self.assertEqual(al['max_abs_estimate_diff'], 0.0)
        self.assertEqual(al['max_abs_se_diff'], 0.0)
        self.assertFalse(self.u['controls']['M2']['within_family_control_minus_main']['has_registered_contrasts'])
        self.assertFalse(self.u['controls']['M3']['within_family_control_minus_main']['has_registered_contrasts'])
        self.assertEqual(self.u['controls']['M11']['within_family_control_minus_main']['blocks_used'], 10)
        self.assertEqual(self.u['controls']['M12']['within_family_control_minus_main']['blocks_used'], 10)
        self.assertEqual(self.u['controls']['M5']['overall']['bonferroni_t']['dissociation'], 17)
        self.assertEqual(self.u['controls']['M5']['overall']['matched_m1_bonferroni_t']['dissociation'], 18)


class JointSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = load('revision_joint_factorial_30blk.json')
        cls.l = load('revision_joint_lhs_screen.json')

    def test_factorial_replay_and_iso_w_exact(self):
        rep = self.f['replay_verification_vs_archived_M1_M2_M4']
        self.assertEqual(rep['nested_runs_checked'], 7200)
        self.assertLessEqual(rep['max_abs_share_rate_diff'], 1e-15)
        self.assertLessEqual(rep['max_abs_mean_belief_diff'], 1e-15)
        self.assertEqual(self.f['iso_w_invariance_check']['pairs_checked'], 48)
        self.assertEqual(self.f['iso_w_invariance_check']['max_abs_dR_diff'], 0.0)

    def test_factorial_partitions_and_csv(self):
        sm = self.f['summary_m0.02']['studentized']['overall']
        self.assertEqual(sm['tested'], 384)
        self.assertEqual(sm['dissociation'] + sm['both_materially_rise'] + sm['amp_ruled_out'] + sm['unresolved'], 384)
        with open(R / 'revision_joint_factorial_384_contexts.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 384)
        self.assertEqual(sum(int(r['dissoc_stud_m0p02']) for r in rows), sm['dissociation'])

    def test_lhs_screen_counts_and_csv(self):
        for akey in ('mu=0.15|q=0.8', 'mu=0.15|q=0.2'):
            m10 = self.l['main_10d_box']['pooled_256'][akey]
            self.assertEqual(m10['n_total'], 256)
            self.assertEqual(m10['baseline_interior_count'] + m10['baseline_extinct_lt_0.05_count'] + m10['baseline_saturated_gt_0.95_count'], 256)
        # Verify exact rational tie fix on main_10d rep2 draw12 (396/19800 == 0.02 exactly -> not > 0.02)
        q8_b = self.l['main_10d_box']['pooled_256']['mu=0.15|q=0.8']['unconditional']['both']
        self.assertEqual(q8_b['exact_dR_margin_ties'], 1)
        self.assertEqual(q8_b['point_dissociation_count'], 134)
        self.assertEqual(q8_b['point_amp_and_belief_decrease_count'], 106)
        self.assertEqual(q8_b['point_amp_le_margin_count'], 86)
        c13 = self.l['companion_13d_e_chi_box']
        self.assertEqual(c13['varied_dimensions'], 13)
        self.assertEqual(c13['n_partial_cancellation_alphaB_chi_le_alphaD'], 57)
        self.assertEqual(c13['n_over_cancellation_alphaB_chi_gt_alphaD'], 7)
        with open(R / 'revision_joint_lhs_draws.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 640)


if __name__ == '__main__':
    unittest.main()
