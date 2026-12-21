"""Integrity tests on the generated JSON outputs: provenance freshness, headline counts that
reconcile with the archived CSV tables / supplement, reconciliation of the replay, and isolation."""
import sys
sys.dont_write_bytecode = True
import json
import subprocess
import unittest
from pathlib import Path

PB = Path(__file__).resolve().parents[1]
REPL = PB.parent
sys.path.insert(0, str(PB))
import analysis_common as pc  # noqa: E402

R = PB / 'results'
FILES = ('primary_studentized_summary.json', 'independent_margins.json', 'controls_summary.json',
         'supporting_and_estimand_anchors.json', 'm4_fixed_w_contrasts.json', 'combined_pathway_replay.json')


def load(name):
    return json.loads((R / name).read_text())


class Provenance(unittest.TestCase):
    def test_every_output_has_fresh_hashes(self):
        for name in FILES:
            prov = load(name)['provenance']
            self.assertEqual(prov['specification_sha256'], pc.sha256_file(pc.SPEC_FILE))
            self.assertEqual(prov['python'], '3.12.14')
            self.assertEqual(prov['numpy'], '2.3.5')
            self.assertTrue(prov['input_sha256'] and prov['code_sha256'])
            for rel, h in {**prov['input_sha256'], **prov['code_sha256']}.items():
                self.assertEqual(pc.sha256_file(REPL / rel), h, f'{name}: {rel} changed after the output was produced')

    def test_frozen_inputs_match_recorded_study_hashes(self):
        reg = json.loads(pc.ANALYSIS_RESULTS.read_text())
        self.assertEqual(pc.sha256_file(pc.MAIN_RESULTS), reg['provenance']['results_file_sha256'])
        self.assertEqual(pc.sha256_file(pc.ANALYSIS_PLAN), reg['provenance']['analysis_plan_sha256'])
        self.assertEqual(pc.sha256_file(pc.EXECUTION_PLAN), reg['provenance']['execution_plan_sha256'])


class PrimaryNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load('primary_studentized_summary.json')

    def total(self, ds, method, m='0.02', scope='all'):
        return self.p['counts'][ds][method]['by_margin'][m][scope]['total']

    def test_headline_counts(self):
        want = {('original', 'fixed_SE'): (127, 52), ('original', 'studentized'): (124, 45),
                ('confirmation_91', 'fixed_SE'): (127, 54), ('confirmation_91', 'studentized'): (125, 51),
                ('confirmation_92', 'fixed_SE'): (127, 54), ('confirmation_92', 'studentized'): (125, 52)}
        for (ds, method), (d, dec) in want.items():
            t = self.total(ds, method)
            self.assertEqual((t['dissociation'], t['amp_and_belief_decrease']), (d, dec), (ds, method))
            self.assertEqual(t['cases'], 324)

    def test_original_margins_and_modes(self):
        self.assertEqual([self.total('original', 'fixed_SE', m)['dissociation'] for m in ('0.01', '0.02', '0.05')], [97, 127, 175])
        bm = self.p['counts']['original']['fixed_SE']['by_margin']['0.02']['all']['by_mode']
        self.assertEqual([bm[m]['dissociation'] for m in ('direct', 'reweight', 'both')], [44, 1, 82])
        self.assertEqual([bm[m]['amp_and_belief_decrease'] for m in ('direct', 'reweight', 'both')], [2, 0, 50])

    def test_partition_closes_in_every_group(self):
        for ds, d in self.p['counts'].items():
            for method, e in d.items():
                for m, scopes in e['by_margin'].items():
                    for scope, v in scopes.items():
                        for t in [v['total'], *v['by_mode'].values(), *v['by_beta_mode'].values()]:
                            self.assertEqual(t['dissociation'] + t['both_materially_rise'] + t['amp_ruled_out'] + t['unresolved'], t['cases'] - t['not_estimable'])
                            self.assertLessEqual(t['approx_unchanged_and_amp'], t['approx_unchanged'])
                            self.assertLessEqual(t['amp_and_belief_decrease'], t['belief_decrease'])

    def test_csv_reconciliation_clean(self):
        rec = self.p['sanity']['csv_reconciliation']
        self.assertEqual(rec['n_cells_compared'], 810)
        self.assertEqual(rec['n_mismatches'], 0)

    def test_halfwidth_matches_manuscript_precision_statement(self):
        h = self.p['counts']['original']['fixed_SE']['halfwidths']
        self.assertEqual(h['all_primary_396_R']['n_halfwidth_gt_0.02'], 31)
        self.assertAlmostEqual(h['all_primary_396_R']['max_halfwidth'], 0.0271, places=4)
        self.assertAlmostEqual(h['all_primary_396_B']['max_halfwidth'], 0.0121, places=4)

    def test_forty_eight_reweight_interactions_in_every_sample(self):
        for ds, d in self.p['reweight_mixing_interactions_48'].items():
            for method, s in d.items():
                self.assertEqual(s['n'], 48)
                self.assertEqual(len(s['rows']), 48)
                for lab in 'RB':
                    self.assertEqual(s[lab]['estimate_positive'] + s[lab]['estimate_negative'] + s[lab]['estimate_zero'], 24)

    def test_table3_interactions_have_four_bands_per_method(self):
        for ds, d in self.p['table3_and_mixing_interactions'].items():
            for method, e in d.items():
                self.assertEqual(sorted(e['mixing_interactions']), sorted(['0.02->0.15|R', '0.02->0.15|B', '0.15->0.5|R', '0.15->0.5|B']))
                self.assertEqual(sorted(e['table3_endpoints']), ['mu=0.02', 'mu=0.15', 'mu=0.5'])
                b = e['mixing_interactions']['0.02->0.15|B']
                self.assertAlmostEqual(b['up'] - b['est'], b['est'] - b['lo'], places=14)

    def test_direct_decrease_cells_are_the_two_original_cells(self):
        cells = self.p['original_cell_facts']['original_fixed_SE_direct_path_amp_and_belief_decrease_cells_m0.02']
        self.assertEqual([(c['mu'], c['q'], c['beta_N']) for c in cells], [(0.02, 0.2, 0.0), (0.05, 0.2, 0.0)])
        for c in cells:
            self.assertEqual(c['mode'], 'direct')
            self.assertLess(c['fixed_SE']['B']['up'], 0)
            self.assertGreater(c['studentized']['B']['up'], 0)       # lost under studentization

    def test_belief_sign_tallies_close(self):
        for k, e in self.p['original_cell_facts']['original_dissociation_belief_sign_tallies'].items():
            self.assertEqual(e['belief_band_strictly_positive'] + e['belief_band_strictly_negative'] + e['belief_band_includes_zero'], e['n_dissociation'], k)
        e = self.p['original_cell_facts']['original_dissociation_belief_sign_tallies']
        self.assertEqual(e['fixed_SE|margin=0.02']['n_dissociation'], 127)
        self.assertEqual(e['studentized|margin=0.02']['n_dissociation'], 124)


class IndependentMarginNumbers(unittest.TestCase):
    def test_diagonal_equals_primary_counts_and_no_mismatch(self):
        im = load('independent_margins.json')
        p = load('primary_studentized_summary.json')
        self.assertEqual(im['diagonal_vs_stored_tally_mismatches'], [])
        for ds, d in im['datasets'].items():
            for method, grid in d.items():
                for m in ('0.01', '0.02', '0.05'):
                    self.assertEqual(grid[f'deltaR={m}|deltaB={m}']['all']['total']['joint_dissociation'],
                                     p['counts'][ds][method]['by_margin'][m]['all']['total']['dissociation'])
                self.assertEqual(len(grid), 9)
                # larger deltaB with fixed deltaR can only add dissociation cells
                for dR in ('0.01', '0.02', '0.05'):
                    v = [grid[f'deltaR={dR}|deltaB={dB}']['all']['total']['joint_dissociation'] for dB in ('0.01', '0.02', '0.05')]
                    self.assertEqual(v, sorted(v))
                # larger deltaR with fixed deltaB can only remove them
                for dB in ('0.01', '0.02', '0.05'):
                    v = [grid[f'deltaR={dR}|deltaB={dB}']['all']['total']['joint_dissociation'] for dR in ('0.01', '0.02', '0.05')]
                    self.assertEqual(v, sorted(v, reverse=True))


class ControlsNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load('controls_summary.json')

    def test_supplement_table_reproduced(self):
        for fam, d in self.c['supplement_table_check_fixed_SE_0.02'].items():
            self.assertEqual(d['expected'], d['found'], fam)

    def test_block_matrix_reconciles_with_registry(self):
        for fam, d in self.c['block_matrix_reconciliation_vs_stored'].items():
            self.assertLess(d['max_abs_estimate_error'], 1e-12, fam)
            self.assertLess(d['max_abs_se_error'], 1e-12, fam)

    def test_bonferroni_table(self):
        t = self.c['bonferroni_t_table']
        self.assertEqual(sorted(t), ['M10', 'M11', 'M12', 'M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9'])
        self.assertEqual((t['M6']['m_estimable'], t['M10']['m_estimable'], t['M11']['m_estimable']), (180, 108, 1344))
        for fam, v in t.items():
            self.assertEqual(v['df'], v['blocks'] - 1)
            self.assertGreater(v['bonferroni_t_multiplier'], v['fixed_SE_critical'], fam)

    def test_m11_infinite_studentized_probability_is_12_97_percent(self):
        p = self.c['bonferroni_t_table']['M11']['exact_probability_resampled_studentized_max_is_infinite']
        self.assertTrue(p['computed'])
        self.assertAlmostEqual(p['probability'], 0.1296859538, places=9)
        self.assertTrue(self.c['bonferroni_t_table']['M11']['studentized_95pct_critical_infinite_if_probability_exceeds_0.05'])
        for fam in ('M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M12'):
            self.assertLess(self.c['bonferroni_t_table'][fam]['exact_probability_resampled_studentized_max_is_infinite']['probability'], 0.05, fam)
        pp = self.c['primary_family_infinite_studentized_probability']['exact_probability_resampled_studentized_max_is_infinite']
        self.assertTrue(pp['computed'])
        self.assertEqual(pp['probability_exact_fraction'], '52317301537554746849/11438396227480500000000000000000000000000000')
        self.assertAlmostEqual(pp['probability'], 4.5738318989041105e-24, delta=1e-34)

    def test_m11_has_fourteen_factors_and_m12_four_settings(self):
        f = self.c['families']['M11']['factor_table']
        self.assertEqual(len(f), 14)
        self.assertTrue(all(x['contexts'] == 24 for x in f))
        self.assertEqual(sum(x['summary']['fixed_0.02']['qualifying'] for x in f), 114)
        self.assertEqual(len(self.c['families']['M12']['kappa_eta_table']), 8)

    def test_m7_row_level_check(self):
        m7 = self.c['families']['M7']['special']
        chk = m7['row_level_check_M7_both_vs_M1_reweight_high_threat']
        self.assertEqual(chk['matched_pairs'], 720)
        self.assertEqual(chk['max_abs_share_rate_diff'], 0.0)   # skepticism = direct coefficient: sharing identical, belief lower
        self.assertLess(chk['mean_belief_diff_max'], 0.0)
        self.assertEqual(m7['mode_split']['both']['contexts'], 18)
        self.assertEqual(m7['mode_split']['reweight']['contexts'], 18)
        self.assertEqual(len(m7['qualifying_cells_fixed_0.02']), 1)

    def test_m10_split_is_alias_vs_physical(self):
        b = self.c['families']['M10']['special']['breakdown']
        keys = sorted(b)
        self.assertEqual(len(keys), 2)
        h0 = next(v for k, v in b.items() if k.startswith('h=0'))
        h1 = next(v for k, v in b.items() if k.startswith('h=1'))
        self.assertEqual((h0['contexts'], h0['structural_zero_contexts']), (18, 18))
        self.assertEqual((h1['contexts'], h1['structural_zero_contexts']), (18, 0))


class AnchorsAndReplay(unittest.TestCase):
    def test_anchor_contrasts_recomputed_from_rows(self):
        a = load('supporting_and_estimand_anchors.json')
        self.assertEqual(len(a['anchors']), 5)
        for e in a['anchors']:
            self.assertLess(e['max_abs_prior_difference_D1_vs_D0_runs'], 1e-12)
            for lab in ('R', 'B', 'B_A', 'B_B', 'C', 'U'):
                self.assertLess(e['paired_D1_minus_D0'][lab].get('recomputed_from_rows_error', 0.0), 1e-12)
        mu0 = [e for e in a['anchors'] if e['anchor']['mu'] == 0.0]
        for e in mu0:
            self.assertEqual(e['paired_D1_minus_D0']['B_B']['status'], 'not_estimable')

    def test_community_sign_tables(self):
        a = load('supporting_and_estimand_anchors.json')['community_signs_among_original_amp_and_belief_decrease_cells_m0.02']
        self.assertEqual(a['fixed_SE']['n_cells'], 52)
        self.assertEqual(a['studentized']['n_cells'], 45)
        for method in a:
            self.assertEqual(sum(a[method]['point_estimate_sign_categories'].values()), a[method]['n_cells'])

    def test_mixing_maximum_series_complete(self):
        m = load('supporting_and_estimand_anchors.json')['intermediate_mixing_maximum_original']
        self.assertEqual(m['n_series'], 3 * 4 * 3 * 2)
        for s in m['series']:
            self.assertEqual(len(s['estimates_by_mu']), 9)
            if s['max_location'] == 'interior':
                self.assertTrue(0 < s['argmax_mu'] < 0.5)

    def test_replay_reconciliation(self):
        r = load('combined_pathway_replay.json')
        self.assertEqual(r['reconciliation']['executions_replayed'], 360)
        self.assertEqual(r['reconciliation']['pairs'], 180)
        self.assertTrue(all(v < 1e-12 for v in r['reconciliation']['max_abs_error_vs_results_jsonl'].values()))
        self.assertTrue(all(v < 1e-14 for k, v in r['exactness_checks'].items() if k.startswith('cue_plus_relay')))
        self.assertEqual([e['anchor']['mu'] for e in r['anchors']], [0.02, 0.15, 0.5])
        for e in r['anchors']:
            self.assertEqual(e['pairs'], 60)
            self.assertLess(abs(e['replay_minus_stored_delta_B']), 1e-12)
            a = e['aggregate']
            tot = a['delta_B_total']['mean']
            for cue, relay in (('cue_first_cue', 'cue_first_relay'), ('relay_first_cue', 'relay_first_relay'), ('symmetric_cue', 'symmetric_relay')):
                s = a['overall.' + cue]['mean'] + a['overall.' + relay]['mean'] + a['overall.gained_exposure']['mean'] + a['overall.lost_exposure']['mean']
                self.assertAlmostEqual(s, tot, places=14)
            # community contributions sum to the total
            c = sum(a[f'communities.{k}.contribution_to_overall_delta_B']['mean'] for k in 'AB')
            self.assertAlmostEqual(c, tot, places=14)
            self.assertEqual(len(e['pair_records']), 60)


class Isolation(unittest.TestCase):
    def test_no_changes_outside_posthoc_dir_in_frozen_trees(self):
        if (REPL / '.git').exists():
            out = subprocess.run(['git', '-C', str(REPL), 'status', '--porcelain', '--', 'work'], capture_output=True, text=True, check=True).stdout
            self.assertEqual(out.strip(), '')
        self.assertTrue((REPL / 'work' / 'study_v2' / 'main' / 'results.jsonl').is_file())
        self.assertTrue((REPL / 'work' / 'manuscript' / 'statistics' / 'original_sensitivity' / 'analysis.json').is_file())


if __name__ == '__main__':
    unittest.main()
