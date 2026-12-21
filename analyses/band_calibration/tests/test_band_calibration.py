"""FAST unit tests for the band-calibration port (seconds, not minutes).

These check the pieces: critical values from results.jsonl, zero-denominator handling,
package-relative paths, deterministic seeding, and the pooled-90 stand-in plumbing on small
synthetic matrices. They do NOT run the full 1,000-replication x 5,000-resample coverage runs;
those are invoked via `calibrate_original_bands.py --mode ...`.

Run from anywhere:
    PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s <this dir> -p "test_*.py" -v
"""
import csv
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import bands  # noqa: E402
import calibrate_original_bands as cob  # noqa: E402

FIXED_CRITICAL = 3.7418882383616485
STUDENTIZED_CRITICAL = 5.1768110232736815


class OriginalMatrix(unittest.TestCase):
    """Reproduces the manuscript's critical values from the frozen results.jsonl."""

    @classmethod
    def setUpClass(cls):
        cls.X, cls.seed, cls.meta = cob.load_original_matrix()
        cls.bands = bands.max_deviation_bands(cls.X, seed=cls.seed, replicates=cob.REPLICATES)

    def test_shape_and_rows(self):
        self.assertEqual(self.X.shape, (30, 792))
        self.assertEqual(self.meta["primary_contrasts"], 792)
        self.assertEqual(self.meta["m1_rows"], 25920)
        self.assertEqual(int(self.bands["valid"].sum()), 792)

    def test_seed_is_the_amendment_seed(self):
        self.assertEqual(list(self.seed), [20261031, 2, 60, 1])

    def test_critical_values_exact(self):
        self.assertAlmostEqual(self.bands["fixed_SE"]["critical"], FIXED_CRITICAL, delta=1e-9)
        self.assertAlmostEqual(self.bands["studentized"]["critical"], STUDENTIZED_CRITICAL, delta=1e-9)

    def test_critical_values_match_manuscript_rounding(self):
        self.assertEqual(round(self.bands["fixed_SE"]["critical"], 5), 3.74189)
        self.assertEqual(round(self.bands["studentized"]["critical"], 5), 5.17681)

    def test_critical_values_match_frozen_csv(self):
        with (cob.STATS / "critical_values.csv").open(encoding="utf-8") as file:
            row = next(r for r in csv.DictReader(file) if r["dataset"] == "original")
        self.assertAlmostEqual(self.bands["fixed_SE"]["critical"], float(row["fixed_SE_critical"]), delta=1e-9)
        self.assertAlmostEqual(self.bands["studentized"]["critical"], float(row["studentized_critical"]), delta=1e-9)


class Pooled90Population(unittest.TestCase):
    def test_stack_matches_archived_matrices(self):
        P, meta = cob.load_pooled90()
        self.assertEqual(P.shape, (90, 792))
        self.assertTrue(np.isfinite(P).all())
        self.assertEqual(list(meta), list(cob.DATASETS))
        for k, name in enumerate(cob.DATASETS):
            saved = np.load(cob.STATS / name / "primary_block_matrix.npy")
            self.assertTrue(np.array_equal(P[30 * k:30 * (k + 1)], saved))
            self.assertTrue(meta[name]["rebuilt_equals_archived_npy"])
        self.assertTrue((P.std(axis=0, ddof=1) > 0).all())   # all 792 contrasts estimable in the stand-in


class ZeroDenominators(unittest.TestCase):
    def test_constant_column_is_invalid_and_not_nan_poisoned(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((12, 5))
        X[:, 2] = 0.7                                           # constant: se = 0
        out = bands.max_deviation_bands(X, seed=3, replicates=300)
        self.assertEqual(out["valid"].tolist(), [True, True, False, True, True])
        self.assertEqual(out["standard_error"][2], 0.0)
        for name in bands.METHODS:
            self.assertTrue(out[name]["finite"])
            self.assertTrue(np.isnan(out[name]["lower"][2]) and np.isnan(out[name]["upper"][2]))
            self.assertTrue(np.isfinite(out[name]["lower"][[0, 1, 3, 4]]).all())

    def test_all_constant_matrix_has_nan_critical(self):
        out = bands.max_deviation_bands(np.ones((6, 3)), seed=1, replicates=50)
        self.assertFalse(out["valid"].any())
        for name in bands.METHODS:
            self.assertTrue(np.isnan(out[name]["critical"]))
            self.assertFalse(out[name]["finite"])

    def test_resample_constant_column_gives_infinite_studentized_critical(self):
        # Column [0, 0, 1] resamples to an all-equal column (zero resample SE, nonzero deviation)
        # with probability 2/27 > 5%, so the studentized order statistic is +inf and no finite band
        # is claimed; the fixed-SE band stays finite.
        X = np.array([[0.0, 1.0], [0.0, -1.0], [1.0, 0.5]])
        out = bands.max_deviation_bands(X, seed=5, replicates=4000)
        self.assertGreater(out["infinite_replicates"], 0.05 * 4000)
        self.assertTrue(out["fixed_SE"]["finite"])
        self.assertFalse(out["studentized"]["finite"])
        self.assertTrue(np.isinf(out["studentized"]["critical"]))
        self.assertTrue(np.isnan(out["studentized"]["lower"]).all())

    def test_constant_contrast_skipped_in_calibration_check(self):
        rng = np.random.default_rng(2)
        P = rng.standard_normal((8, 4))
        P[:, 1] = 0.0
        r = cob.calibrate_population(P, replications=5, seed=9, stream=2, draw=6, replicates=100)
        self.assertEqual(r["contrasts"], 4)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in r["coverage"].values()))


class DeterministicSeeding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261128)
        cls.X = rng.standard_normal((10, 6)) @ np.diag([1.0, 2.0, 0.5, 1.5, 1.0, 3.0])
        cls.P = rng.standard_normal((18, 6))

    def test_bands_repeatable_and_seed_dependent(self):
        a = bands.max_deviation_bands(self.X, seed=[1, 2], replicates=400)
        b = bands.max_deviation_bands(self.X, seed=[1, 2], replicates=400)
        c = bands.max_deviation_bands(self.X, seed=[1, 3], replicates=400)
        self.assertEqual(a["fixed_SE"]["critical"], b["fixed_SE"]["critical"])
        self.assertEqual(a["studentized"]["critical"], b["studentized"]["critical"])
        self.assertNotEqual(a["fixed_SE"]["critical"], c["fixed_SE"]["critical"])

    def test_pooled_population_repeatable(self):
        a = cob.calibrate_population(self.P, 6, cob.POOLED_SEED, cob.STREAM_TAG[cob.POOLED_MODE], draw=7, replicates=200)
        b = cob.calibrate_population(self.P, 6, cob.POOLED_SEED, cob.STREAM_TAG[cob.POOLED_MODE], draw=7, replicates=200)
        self.assertEqual(a, b)

    def test_pooled_draw_stream_is_the_documented_one(self):
        # First draw of the pooled stand-in: SeedSequence([11220402, 7919, 2]) -> integers(0, 90, size=30).
        rng = np.random.default_rng(np.random.SeedSequence([cob.POOLED_SEED, 7919, 2]))
        expected = rng.integers(0, 90, size=30)
        r = cob.calibrate_population(np.arange(90.0 * 3).reshape(90, 3) ** 1.3, 1, cob.POOLED_SEED, 2, draw=30,
                                     replicates=50)
        self.assertEqual(r["distinct_population_rows_per_sample"]["mean"], float(len(np.unique(expected))))

    def test_population_function_reproduces_bands_resample_mode(self):
        ref = bands.calibrate_on_matrix(self.X, replications=8, seed=11, mode="resample", replicates=200)
        mine = cob.calibrate_population(self.X, 8, 11, cob.STREAM_TAG["resample"], draw=self.X.shape[0], replicates=200)
        self.assertEqual(ref["coverage"], mine["coverage"])
        self.assertEqual(ref["finite_fraction"], mine["finite_fraction"])

    def test_gaussian_mode_repeatable(self):
        a = bands.calibrate_on_matrix(self.X, replications=5, seed=7, mode="gaussian", replicates=200)
        b = bands.calibrate_on_matrix(self.X, replications=5, seed=7, mode="gaussian", replicates=200)
        self.assertEqual(a, b)

    def test_stream_tags_and_seeds(self):
        self.assertEqual(cob.STREAM_TAG, {"resample": 0, "gaussian": 1, "pooled90_resample": 2})
        self.assertEqual((cob.CALIBRATION_SEED, cob.POOLED_SEED, cob.REPLICATIONS, cob.REPLICATES),
                         (11220401, 11220402, 1000, 5000))


class PortablePathsAndHashes(unittest.TestCase):
    def test_paths_are_package_relative(self):
        root = HERE.parents[1]
        self.assertEqual(cob.ROOT, root)
        for path in (cob.STATS, cob.STUDY, cob.RESULTS, cob.PLAN, cob.OUT):
            self.assertTrue(str(path).startswith(str(root)))
        self.assertTrue((cob.STUDY / "main" / "results.jsonl").is_file())
        self.assertTrue(cob.STATS.is_dir())

    def test_no_absolute_or_foreign_paths_in_sources(self):
        for name in ("calibrate_original_bands.py", "bands.py", "tests/test_band_calibration.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            body = text if name.startswith("tests") is False else text.split("class PortablePathsAndHashes")[0]
            for forbidden in ("/home/", "/workspace/", "parents[1] / \"../", "C:\\"):
                self.assertNotIn(forbidden, body, f"{name} references {forbidden!r}")
            self.assertIsNone(re.search(r"Path\([\"']/", body), f"{name} has an absolute Path literal")

    def test_root_discovery_fails_cleanly_outside_package(self):
        with self.assertRaises(FileNotFoundError):
            cob.find_package_root(Path("/usr/lib"))

    def test_code_hashes_record_the_four_files(self):
        h = cob.code_hashes()
        self.assertEqual(set(h), {"bands.py", "calibrate_original_bands.py", "results.jsonl",
                                  "prospective_analysis_plan.json"})
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", v) for v in h.values()))
        self.assertEqual(h["results.jsonl"], "4dd76b05a157bdfee0f8fbb8ce2d1993f90c9c0c62f234aa29ecd7077acdea4b")
        self.assertEqual(h["prospective_analysis_plan.json"],
                         "22f7ea57a06d0006ce0d31d558ce0d009eada044ace9a8c52ae4dcf953bb05e9")

    def test_runs_from_foreign_working_directory(self):
        done = subprocess.run([sys.executable, "-B", str(HERE / "calibrate_original_bands.py"), "--help"],
                              cwd="/", capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("pooled90_resample", done.stdout)


class OutputProvenance(unittest.TestCase):
    def test_run_mode_writes_hashes_to_json_on_small_run(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            r = cob.run_mode("resample", replications=2, replicates=60, out_dir=Path(tmp), verbose=False)
            saved = json.loads((Path(tmp) / "calibration_resample.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["code_sha256"], cob.code_hashes())
        self.assertEqual(r["calibration_seed"], 11220401)
        self.assertEqual(saved["stand_in_population"]["shape"], [30, 792])
        # the tie diagnostic replayed in run_mode equals the one from the shared draw stream
        X, _, _ = cob.load_original_matrix()
        again = cob.calibrate_population(X, 2, cob.CALIBRATION_SEED, 0, replicates=60)
        self.assertEqual(saved["distinct_population_rows_per_sample"], again["distinct_population_rows_per_sample"])
        self.assertEqual(saved["coverage"], again["coverage"])


if __name__ == "__main__":
    unittest.main()
