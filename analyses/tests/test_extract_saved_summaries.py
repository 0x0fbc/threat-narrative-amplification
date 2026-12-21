"""Unit tests for the saved-summary extraction logic (synthetic fixtures, brute-force oracles)."""
import sys
sys.dont_write_bytecode = True
import itertools
import unittest
from pathlib import Path
import numpy as np

PB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PB))
import analysis_common as pc  # noqa: E402
import extract_saved_summaries as ex  # noqa: E402


def case(Rlo, Rup, Blo, Bup, mu=0.1, mode='both', beta=0.0, q=0.2):
    mk = lambda lo, up: {'id': 'x', 'est': (lo + up) / 2, 'se': 0.0, 'lo': lo, 'up': up, 'status': 'estimated'}
    return {'mu': mu, 'q': q, 'beta_N': beta, 'mode': mode, 'R': mk(Rlo, Rup), 'B': mk(Blo, Bup)}


M = 0.02
FIX = {
    'dissociation_decline': case(0.05, 0.08, -0.03, -0.01),          # R_lo>m, B_up<0 (and B_lo<-m)
    'dissociation_equiv': case(0.05, 0.08, -0.01, 0.01),             # equivalent, B straddles 0
    'both_rise': case(0.05, 0.08, 0.03, 0.05),                       # B_lo > m
    'ruled_out': case(-0.01, 0.015, -0.01, 0.01),                    # R_up <= m
    'unresolved_belief': case(0.05, 0.08, 0.01, 0.04),               # material, B straddles m
    'unresolved_R': case(0.01, 0.04, -0.01, 0.01),                   # R neither material nor ruled out
}


class Tally(unittest.TestCase):
    def test_exact_partition_and_counts(self):
        t = ex.tally(list(FIX.values()), M)
        self.assertEqual(t['cases'], 6)
        self.assertEqual(t['dissociation'], 2)
        self.assertEqual(t['amp_and_belief_decrease'], 1)
        self.assertEqual(t['belief_decrease'], 1)
        self.assertEqual(t['approx_unchanged'], 3)           # equiv, ruled_out, unresolved_R
        self.assertEqual(t['approx_unchanged_and_amp'], 1)   # only dissociation_equiv is also material
        self.assertEqual(t['both_materially_rise'], 1)
        self.assertEqual(t['amp_ruled_out'], 1)
        self.assertEqual(t['unresolved'], 2)
        self.assertEqual(t['unresolved_amp_material_belief_straddles'], 1)
        self.assertEqual(t['unresolved_amp_not_material_not_ruled_out'], 1)
        self.assertEqual(t['dissociation'] + t['both_materially_rise'] + t['amp_ruled_out'] + t['unresolved'], t['cases'] - t['not_estimable'])

    def test_planted_fault_changes_counts(self):
        bad = dict(FIX)
        bad['dissociation_decline'] = case(0.015, 0.08, -0.03, -0.01)   # R_lo below margin: no longer dissociation
        t = ex.tally(list(bad.values()), M)
        self.assertEqual(t['dissociation'], 1)
        self.assertEqual(t['amp_and_belief_decrease'], 0)

    def test_not_estimable_is_not_counted(self):
        c = case(0.05, 0.08, -0.03, -0.01)
        c['B'].update(lo=None, up=None)
        t = ex.tally([c], M)
        self.assertEqual((t['cases'], t['not_estimable'], t['dissociation']), (1, 1, 0))

    def test_scope_filter(self):
        cs = [case(0.05, 0.08, -0.01, 0.01, mu=0.0), case(0.05, 0.08, -0.01, 0.01, mu=0.1)]
        self.assertEqual(len(ex.scope_filter(cs, 'zero_mixing')), 1)
        self.assertEqual(len(ex.scope_filter(cs, 'positive_mixing')), 1)
        self.assertEqual(len(ex.scope_filter(cs, 'all')), 2)


class IndependentMargins(unittest.TestCase):
    def test_diagonal_matches_tally_and_grid_is_not_symmetric(self):
        cases = list(FIX.values())
        cb = {('ds', 'fixed_SE'): cases}
        out = ex.independent_margins(cb)
        # The fixture deliberately places belief bounds exactly on the 0.01 and 0.05 margins: the stored approx-equivalence
        # rule is non-strict, the independent grid strict, so ONLY those diagonals may disagree and the check must flag them.
        flagged = {tuple(x) for x in out['diagonal_vs_stored_tally_mismatches']}
        self.assertEqual(flagged, {('ds', 'fixed_SE', 0.01), ('ds', 'fixed_SE', 0.05)})
        grid = out['datasets']['ds']['fixed_SE']
        # B_up of 'both_rise' is 0.05: dissociation at deltaB=0.05 requires strict B_up<0.05 -> fails
        g = grid['deltaR=0.02|deltaB=0.05']['all']['total']
        # R_lo > .02 in 4 cases; of these B_up < .05 in decline (-.01), equiv (.01), unresolved_belief (.04), not both_rise (.05)
        self.assertEqual(g['joint_dissociation'], 3)
        # independence of the two margins
        self.assertEqual(grid['deltaR=0.02|deltaB=0.01']['all']['total']['joint_dissociation'], 1)   # only B_up=-.01 < .01
        self.assertEqual(grid['deltaR=0.02|deltaB=0.02']['all']['total']['joint_dissociation'], 2)
        self.assertEqual(grid['deltaR=0.01|deltaB=0.02']['all']['total']['joint_dissociation'], 2)
        self.assertEqual(grid['deltaR=0.05|deltaB=0.02']['all']['total']['joint_dissociation'], 0)   # R_lo = .05 is not > .05
        self.assertEqual(grid['deltaR=0.05|deltaB=0.01']['all']['total']['joint_and_approx_equivalence'], 0)
        # strict decrease subset does not depend on deltaB
        self.assertEqual(grid['deltaR=0.02|deltaB=0.01']['all']['total']['joint_and_belief_decrease'],
                         grid['deltaR=0.02|deltaB=0.05']['all']['total']['joint_and_belief_decrease'])

    def test_by_mode_sums_to_total(self):
        cases = [case(0.05, 0.08, -0.03, -0.01, mode=m) for m in ('direct', 'reweight', 'both', 'both')]
        out = ex.independent_margins({('d', 'fixed_SE'): cases})
        e = out['datasets']['d']['fixed_SE']['deltaR=0.02|deltaB=0.02']['all']
        self.assertEqual(sum(v['joint_dissociation'] for v in e['by_mode'].values()), e['total']['joint_dissociation'])


class InfiniteStudentizedProbability(unittest.TestCase):
    @staticmethod
    def brute(X):
        n, p = X.shape
        mean = X.mean(axis=0)
        se = X.std(axis=0, ddof=1) / np.sqrt(n)
        se[np.all(X == X[:1], axis=0)] = 0
        valid = se > 0
        hit = 0
        for idx in itertools.product(range(n), repeat=n):
            s = X[list(idx)][:, valid]
            m = s.mean(axis=0)
            delta = np.abs(m - mean[valid])
            star = s.std(axis=0, ddof=1) / np.sqrt(n)
            const = np.all(s == s[:1], axis=0)
            star[const] = 0
            z = star == 0
            if np.any(z & (delta != 0)):
                hit += 1
        return hit / n ** n, valid, mean

    def check(self, X):
        want, valid, mean = self.brute(X)
        got = ex.infinite_studentized_probability(X, valid, mean)
        self.assertTrue(got['computed'])
        self.assertAlmostEqual(got['probability'], want, places=14)

    def test_ties_match_enumeration_n5(self):
        X = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.5], [0.5, 4.0], [0.7, 4.5]])
        self.check(X)

    def test_many_ties_n6(self):
        X = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 3.0, 2.5], [0.0, 3.0, 4.0], [1.0, 3.0, 5.0], [2.0, 7.0, 6.0]])
        self.check(X)

    def test_no_ties_is_n_over_n_pow_n(self):
        X = np.random.default_rng(1).normal(size=(5, 3))
        want = 5 / 5 ** 5
        _, valid, mean = self.brute(X)
        got = ex.infinite_studentized_probability(X, valid, mean)
        self.assertAlmostEqual(got['probability'], want, places=14)

    def test_surjection_probabilities_sum_to_one(self):
        from math import comb
        n = 6
        total = sum(comb(n, k) * ex.surjection_probability(n, k) for k in range(1, n + 1))
        self.assertEqual(total, 1)


class ControlHelpers(unittest.TestCase):
    def test_apply_band_keeps_structural_zero_and_widens_nonzero(self):
        zero = {'status': 'structural_zero', 'structurally_zero': True, 'lower': 0.0, 'upper': 0.0, 'estimate': 0.0, 'standard_error': 0.0}
        live = {'status': 'estimated', 'structurally_zero': False, 'lower': 0.9, 'upper': 1.1, 'estimate': 1.0, 'standard_error': 0.02}
        self.assertEqual(ex.apply_band(zero, 5.0), (0.0, 0.0))
        lo, up = ex.apply_band(live, 5.0)
        self.assertAlmostEqual(lo, 0.9)
        self.assertAlmostEqual(up, 1.1)

    def test_flags_for_decrease_requires_negative_upper(self):
        self.assertEqual(ex.flags_for(0.05, 0.01, 0.02), {'dissociation': True, 'decrease': False})
        self.assertEqual(ex.flags_for(0.05, -0.001, 0.02), {'dissociation': True, 'decrease': True})
        self.assertEqual(ex.flags_for(0.01, -0.01, 0.02), {'dissociation': False, 'decrease': False})


if __name__ == '__main__':
    unittest.main()
