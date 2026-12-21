"""Tests for the stdlib Student-t machinery and write guard in analysis_common."""
import sys
sys.dont_write_bytecode = True
import math
import unittest
from pathlib import Path

PB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PB))
import analysis_common as pc  # noqa: E402


class StudentT(unittest.TestCase):
    def test_known_quantiles(self):
        # textbook values (tables to 7+ digits)
        cases = [(0.025, 29, 2.045229642), (0.025, 9, 2.262157163), (0.005, 10, 3.169272667), (0.025, 19, 2.093024054)]
        for p, df, want in cases:
            self.assertAlmostEqual(pc.student_t_upper_quantile(p, df), want, places=7)

    def test_df1_closed_form_cauchy(self):
        for p in (0.25, 0.025, 1e-4, 1e-6):
            self.assertAlmostEqual(pc.student_t_upper_quantile(p, 1), math.tan(math.pi * (0.5 - p)), delta=1e-9 * math.tan(math.pi * (0.5 - p)))

    def test_df2_closed_form_deep_tail(self):
        for p in (0.025, 1e-3, 1e-6, 1e-8):
            want = (1 - 2 * p) * math.sqrt(2) / (2 * math.sqrt(p * (1 - p)))   # no cancellation in 1-u^2
            self.assertAlmostEqual(pc.student_t_upper_quantile(p, 2) / want, 1.0, places=9)

    def test_sf_is_inverse_of_quantile(self):
        for df in (4, 9, 19, 29):
            for p in (0.05, 1e-3, 1e-5):
                self.assertAlmostEqual(pc.student_t_sf(pc.student_t_upper_quantile(p, df), df) / p, 1.0, places=9)

    def test_bonferroni_m1_equals_two_sided_quantile(self):
        self.assertAlmostEqual(pc.bonferroni_t(0.05, 1, 29), 2.045229642, places=7)

    def test_bonferroni_monotone_in_m(self):
        vals = [pc.bonferroni_t(0.05, m, 9) for m in (1, 10, 100, 1344)]
        self.assertEqual(vals, sorted(vals))
        # exceeds the normal-theory Bonferroni quantile (thicker t tails): z_{1-0.05/2688} ~ 4.12
        self.assertGreater(vals[-1], 4.12)

    def test_betainc_symmetry(self):
        a, b, x = 2.5, 0.5, 0.3
        self.assertAlmostEqual(pc.betainc_reg(a, b, x) + pc.betainc_reg(b, a, 1 - x), 1.0, places=12)

    def test_planted_fault_is_detected(self):
        # a wrong df would change the multiplier materially: the table check is not vacuous
        self.assertGreater(abs(pc.bonferroni_t(0.05, 192, 29) - pc.bonferroni_t(0.05, 192, 19)), 0.1)


class WriteGuard(unittest.TestCase):
    def test_refuses_outside_analyses_dir(self):
        with self.assertRaises(AssertionError):
            pc.write_json(PB.parent / 'work' / 'should_never_exist.json', {})
        self.assertFalse((PB.parent / 'work' / 'should_never_exist.json').exists())

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            pc.write_json(PB / 'results' / '_nan_probe.json', {'x': float('nan')})
        self.assertFalse((PB / 'results' / '_nan_probe.json').exists())


if __name__ == '__main__':
    unittest.main()
