"""Meaningful synthetic checks of the pairing and simultaneous inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analyze import (bootstrap_family, build_family_blocks, classify_primary,
                     collect_records, load_results, scientific_json,
                     sha256_file, strict_json_loads, validate_main_context,
                     validate_registry)


def contrast(ident, weights, metric="share_rate", zero=False, family="primary", n=4):
    return dict(id=ident, family=family, kind="endpoint_threat_effect", metric=metric,
                graph_count=n, draws=2, weights=weights, structurally_zero=zero,
                condition=dict(mu=.15, q=.8, beta_N=1., mode="both", D_high=1., D_low=0.))


def fixture():
    execution = dict(protocol_version="2.0", nominal_runs=16, physical_scenario_count=2,
                     scenarios=[dict(id=sid, module="M1", graphs=4, draws=2) for sid in ("low", "high")])
    contrasts = [contrast("R", {"low": -1, "high": 1}),
                 contrast("B", {"low": -1, "high": 1}, metric="mean_belief")]
    plan = dict(protocol_version="2.0", metrics={"R": "share_rate", "B": "mean_belief"},
                families={"primary": 2}, total_contrasts_including_structural_zeros=2,
                contrasts=contrasts,
                inference=dict(coverage=.95, bootstrap_replicates=5000,
                               bootstrap_stream=dict(master_entropy=[20261031, 2, 60], family_codes={"primary": 1})),
                regime_rules=dict(main_margin=.02, sensitivity_margins=[.01, .05]))
    records = []
    for s in execution["scenarios"]:
        for gid in range(4):
            for draw in range(2):
                base = .1 + .1 * gid + .01 * draw
                r = base + ([.02, .04, .08, .10][gid] if s["id"] == "high" else 0)
                b = .6 - base + ([-.01, .005, -.02, .01][gid] if s["id"] == "high" else 0)
                records.append(dict(run_id=f"main/{s['id']}/g{gid:02d}/b{draw}",
                                    scenario_id=s["id"], module="M1", graph_id=gid, draw=draw,
                                    metrics=dict(share_rate=r, mean_belief=b)))
    return plan, execution, records


class PairingTests(unittest.TestCase):
    def test_graph_means_precede_weighted_contrast(self):
        plan, execution, rows = fixture()
        validate_registry(plan, execution)
        arrays = collect_records(execution, rows, ("share_rate", "mean_belief"))
        _, blocks = build_family_blocks(plan, arrays, ("share_rate", "mean_belief"))["primary"]
        np.testing.assert_allclose(blocks[:, 0], [.02, .04, .08, .10])
        np.testing.assert_allclose(blocks[:, 1], [-.01, .005, -.02, .01])
        self.assertEqual(blocks.shape, (4, 2))

    def test_paired_opposite_columns_remain_jointly_dependent(self):
        c = [contrast("a", {"x": 1, "y": -1}), contrast("b", {"x": -1, "y": 1})]
        vector = np.array([.01, .04, .07, .14])
        results, summary = bootstrap_family(c, np.column_stack([vector, -vector]),
                                            5000, .95, np.random.default_rng(77))
        single, one = bootstrap_family(c[:1], vector[:, None], 5000, .95, np.random.default_rng(77))
        self.assertAlmostEqual(summary["critical_value"], one["critical_value"])
        self.assertAlmostEqual(results[0]["lower"], -results[1]["upper"])
        self.assertAlmostEqual(results[0]["upper"], -results[1]["lower"])
        self.assertAlmostEqual(results[0]["lower"], single[0]["lower"])

    def test_missing_duplicate_and_wrong_family_results_fail(self):
        _, execution, rows = fixture()
        for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], run_id="pilot/low/g00/b0")] + rows[1:]):
            with self.assertRaises(ValueError):
                collect_records(execution, bad, ("share_rate", "mean_belief"))

    def test_result_schema_metric_and_replication_mismatches_fail(self):
        _, execution, rows = fixture()
        variants = [dict(rows[0], graph_id=True), dict(rows[0], graph_id=4),
                    dict(rows[0], module="wrong"), dict(rows[0], unexpected=True),
                    dict(rows[0], metrics={"share_rate": 0.2}),
                    dict(rows[0], metrics={"share_rate": 1.2, "mean_belief": .5})]
        for row in variants:
            with self.subTest(row=row), self.assertRaises(ValueError):
                collect_records(execution, [row] + rows[1:], ("share_rate", "mean_belief"))

    def test_missing_registry_ids_and_inconsistent_structural_flags_fail(self):
        plan, execution, _ = fixture()
        bad = deepcopy(plan);bad["contrasts"][0]["weights"] = {"absent": 1, "low": -1}
        with self.assertRaises(ValueError):validate_registry(bad, execution)
        bad = deepcopy(plan);bad["contrasts"][0]["structurally_zero"] = True
        with self.assertRaises(ValueError):validate_registry(bad, execution)
        bad = deepcopy(plan);bad["contrasts"][1]["id"] = "R"
        with self.assertRaises(ValueError):validate_registry(bad, execution)

    def test_results_hash_uses_canonical_sorted_inventory(self):
        _, execution, rows = fixture()
        expected = hashlib.sha256()
        for row in sorted(rows, key=lambda r: r["run_id"]):
            expected.update((scientific_json(row) + "\n").encode())
        temporary_root = Path(__file__).resolve().parent / ".test_tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            p = Path(directory) / "results.jsonl"
            p.write_text("\n".join(json.dumps(r, indent=None) for r in rows[::-1]) + "\n", encoding="utf-8")
            arrays, digest, count = load_results(p, execution, ("share_rate", "mean_belief"))
        self.assertEqual(digest, expected.hexdigest())
        self.assertEqual(count, 16)
        self.assertEqual(arrays["high"].shape, (4, 2, 2))


class InferenceTests(unittest.TestCase):
    def test_structural_zero_is_constant_but_unknown_zero_se_is_not_estimable(self):
        cs = [contrast("known", {}, zero=True), contrast("unknown", {"x": 1, "y": -1})]
        data = np.column_stack([np.zeros(4), np.full(4, .1)])
        result, summary = bootstrap_family(cs, data, 5000, .95, np.random.default_rng(1))
        self.assertEqual(result[0]["status"], "structural_zero")
        self.assertEqual((result[0]["lower"], result[0]["upper"]), (0., 0.))
        self.assertEqual(result[1]["status"], "not_estimable")
        self.assertIsNone(result[1]["lower"])
        self.assertIsNone(summary["critical_value"])
        json.dumps(result, allow_nan=False)

    def test_structural_zero_cannot_hide_nonzero_data(self):
        with self.assertRaises(ValueError):
            bootstrap_family([contrast("bad", {}, zero=True)], np.ones((4, 1)),
                             50, .95, np.random.default_rng(1))

    def test_bootstrap_reproducible_across_memory_chunks(self):
        c = [contrast("x", {"a": 1, "b": -1})]
        matrix = np.array([-.03, .01, .04, .10])[:, None]
        a, sa = bootstrap_family(c, matrix, 5000, .95, np.random.default_rng(99), chunk_size=31)
        b, sb = bootstrap_family(c, matrix, 5000, .95, np.random.default_rng(99), chunk_size=256)
        self.assertEqual(a, b)
        self.assertEqual(sa, sb)

    def test_standard_error_counts_graphs_not_individual_draws(self):
        c = [contrast("x", {"a": 1, "b": -1})]
        v = np.array([.01, .03, .05, .07])
        result, _ = bootstrap_family(c, v[:, None], 100, .95, np.random.default_rng(2))
        self.assertAlmostEqual(result[0]["standard_error"], v.std(ddof=1) / 2)

    def test_primary_join_and_strict_materiality_rules(self):
        plan, _, _ = fixture()
        results = [dict(plan["contrasts"][0], estimate=.06, lower=.03, upper=.09, status="estimated"),
                   dict(plan["contrasts"][1], estimate=0., lower=-.01, upper=.01, status="estimated")]
        classes = classify_primary(plan, results)
        middle = next(row for row in classes if row["margin"] == .02)
        self.assertTrue(middle["dissociation"])
        self.assertTrue(middle["approximately_unchanged_belief"])
        self.assertFalse(middle["belief_decrease"])
        high = next(row for row in classes if row["margin"] == .05)
        self.assertFalse(high["dissociation"])
        low = next(row for row in classes if row["margin"] == .01)
        self.assertFalse(low["no_material_net_belief_increase"])

    def test_primary_unknown_bands_are_not_classified_as_negative_findings(self):
        plan, _, _ = fixture()
        results = [dict(plan["contrasts"][0], estimate=.06, lower=.03, upper=.09, status="estimated"),
                   dict(plan["contrasts"][1], estimate=0., lower=None, upper=None, status="not_estimable")]
        for row in classify_primary(plan, results):
            self.assertIsNone(row["dissociation"])
            self.assertEqual(row["classification_status"], "not_estimable")

    def test_duplicate_json_keys_and_nonfinite_numbers_fail(self):
        for text in ['{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}']:
            with self.assertRaises(ValueError):strict_json_loads(text)

    def test_pilot_or_incomplete_main_manifest_rejected(self):
        plan, execution, _ = fixture()
        for run in [dict(status="complete", configuration=dict(family="pilot", main_study_results=False)),
                    dict(status="running", configuration=dict(family="main", main_study_results=True))]:
            with self.assertRaises(ValueError):
                validate_main_context(plan, execution, run, {}, "missing", "missing", "missing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
