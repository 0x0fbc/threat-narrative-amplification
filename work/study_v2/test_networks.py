"""Structural tests for the actual graph assumptions and M6 control."""
import unittest

import numpy as np

from networks import (RewiringError, block_graph, degree_preserving_chain,
                      graph_diagnostics, graph_digest, graph_from_edges,
                      validate_graph)


class GraphTests(unittest.TestCase):
    def test_simple_symmetric_and_reproducible_sbm(self):
        a = block_graph(120, 10, .15, 17)
        b = block_graph(120, 10, .15, 17)
        self.assertTrue(validate_graph(a))
        self.assertEqual(graph_digest(a), graph_digest(b))
        for row in a:
            self.assertTrue(np.all(np.diff(row) > 0))

    def test_block_extremes_and_no_edges(self):
        internal = block_graph(40, 5, 0, 23)
        external = block_graph(40, 5, 1, 23)
        self.assertEqual(graph_diagnostics(internal)["cross_edges"], 0)
        self.assertEqual(graph_diagnostics(external)["realized_mixing"], 1)
        empty = block_graph(40, 0, .5, 23)
        diag = graph_diagnostics(empty)
        self.assertEqual(diag["components"], 40)
        self.assertEqual(diag["isolates"], 40)
        self.assertEqual(diag["edge_count"], 0)
        self.assertEqual(diag["clustering"], 0)

    def test_erdos_renyi_probability_and_expected_degree(self):
        # Average across independent graphs; this checks the stated generator,
        # not a test that a particular graph has exactly its expected degree.
        means = [graph_diagnostics(block_graph(120, 10, mu, s))["mean_degree"]
                 for mu in (0, .15, .5) for s in range(12)]
        self.assertLess(abs(np.mean(means) - 10), .3)

    def test_exact_clustering_modularity_and_components(self):
        g = graph_from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4)])
        d = graph_diagnostics(g)
        self.assertEqual(d["component_sizes"], [3, 2, 1])
        self.assertEqual(d["edge_count"], 4)
        self.assertEqual(d["cross_edges"], 0)
        self.assertAlmostEqual(d["clustering"], .5)
        self.assertAlmostEqual(d["partition_modularity"], 1 - (.75**2 + .25**2))

    def test_digest_canonical_and_graph_sensitive(self):
        g = graph_from_edges(4, [(0, 1), (0, 2)])
        reverse = tuple(row[::-1].astype(np.int32) for row in g)
        self.assertEqual(graph_digest(g), graph_digest(reverse))
        self.assertNotEqual(graph_digest(g), graph_digest(graph_from_edges(4, [(0, 1), (1, 2)])))

    def test_invalid_edges_rejected(self):
        bad = [[(0, 0)], [(0, 4)], [(0, 1), (1, 0)], [(0., 1)], [(True, 2)], [(0, 1, 2)]]
        for edges in bad:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                graph_from_edges(4, edges)

    def test_invalid_adjacency_rejected(self):
        bad = [[], [[1], [], [], []], [[1, 1], [0], [], []], [[0], [], [], []],
               [[1.0], [0], [], []], [[4], [], [], []], [[[1]], [0], [], []]]
        for g in bad:
            with self.subTest(graph=g), self.assertRaises(ValueError):
                validate_graph(g)

    def test_invalid_sbm_inputs_rejected(self):
        bad = [(5, 2, .2), (4.0, 2, .2), (True, 2, .2), (4, -1, .2),
               (4, float('nan'), .2), (4, 2, float('nan')), (4, 2, 1.1), (4, 5, .2)]
        for n, degree, mu in bad:
            with self.subTest(inputs=(n, degree, mu)), self.assertRaises(ValueError):
                block_graph(n, degree, mu, 1)


class DegreeControlTests(unittest.TestCase):
    def setUp(self):
        self.source = block_graph(160, 12, .02, 192)

    def test_chain_preserves_every_degree_and_exact_parity_target(self):
        before = graph_digest(self.source)
        degrees = np.array([len(row) for row in self.source])
        source_diag = graph_diagnostics(self.source)
        chain = degree_preserving_chain(self.source, (.15, .5), seed=77)
        previous_hash = before
        cumulative_accepted = 0
        for target, (g, meta) in chain.items():
            self.assertTrue(validate_graph(g))
            np.testing.assert_array_equal([len(row) for row in g], degrees)
            self.assertEqual(meta["edge_count"], source_diag["edge_count"])
            self.assertEqual(meta["achieved_cross_edges"] % 2, source_diag["cross_edges"] % 2)
            self.assertEqual(meta["target_cross_edges"], meta["achieved_cross_edges"])
            self.assertLessEqual(abs(meta["achieved_mixing"] - target), 1 / meta["edge_count"] + 1e-12)
            self.assertEqual(meta["previous_graph_sha256"], previous_hash)
            self.assertFalse(meta["uniform_constrained_sample"])
            self.assertTrue(meta["actor_degrees_preserved"])
            cumulative_accepted += meta["accepted_swaps"]
            self.assertEqual(cumulative_accepted, meta["cumulative_accepted_swaps"])
            previous_hash = graph_digest(g)
        self.assertEqual(before, graph_digest(self.source))

    def test_nested_chain_only_adds_cross_edges_and_removes_internal_edges(self):
        chain = degree_preserving_chain(self.source, (.15, .5), seed=77)
        graphs = [self.source] + [g for g, _ in chain.values()]
        for a, b in zip(graphs, graphs[1:]):
            ca = {(i, int(j)) for i in range(80) for j in a[i] if j >= 80}
            cb = {(i, int(j)) for i in range(80) for j in b[i] if j >= 80}
            self.assertTrue(ca <= cb)
            for i in range(160):
                ia = {int(j) for j in a[i] if (j < 80) == (i < 80)}
                ib = {int(j) for j in b[i] if (j < 80) == (i < 80)}
                self.assertTrue(ib <= ia)

    def test_reproducible_chain_and_metadata(self):
        a = degree_preserving_chain(self.source, seed=77)
        b = degree_preserving_chain(self.source, seed=77)
        for key in a:
            self.assertEqual(graph_digest(a[key][0]), graph_digest(b[key][0]))
            self.assertEqual(a[key][1], b[key][1])

    def test_tie_breaks_to_lower_parity_count(self):
        # Four edges, no cross edges: target .25 means raw cross count 1,
        # equidistant from allowed 0 and 2, so select 0.
        g = graph_from_edges(8, [(0, 1), (1, 2), (4, 5), (5, 6)])
        new, meta = degree_preserving_chain(g, (.25,), seed=2)[.25]
        self.assertEqual(meta["target_cross_edges"], 0)
        self.assertEqual(meta["accepted_swaps"], 0)
        self.assertEqual(graph_digest(g), graph_digest(new))

    def test_no_internal_edge_pair_fails_with_metadata(self):
        g = graph_from_edges(8, [(0, 1), (2, 3)])
        with self.assertRaises(RewiringError) as error:
            degree_preserving_chain(g, (1.,), seed=1)
        self.assertEqual(error.exception.metadata["status"], "failed")
        self.assertEqual(error.exception.metadata["target_cross_edges"], 2)

    def test_cross_capacity_failure_does_not_reseed_or_modify_source(self):
        g = graph_from_edges(4, [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)])
        digest = graph_digest(g)
        with self.assertRaises(RewiringError) as error:
            degree_preserving_chain(g, (1.,), seed=1)
        self.assertEqual(error.exception.metadata["necessary_cross_edge_capacity_bound"], 4)
        self.assertEqual(graph_digest(g), digest)

    def test_proposal_exhaustion_is_explicit_and_source_unchanged(self):
        # One matching collides with an existing cross edge while the other
        # is valid. The fixed seed selects the colliding proposal first.
        g = graph_from_edges(4, [(0, 1), (2, 3), (0, 2)])
        digest = graph_digest(g)
        with self.assertRaises(RewiringError) as error:
            degree_preserving_chain(g, (1.,), seed=1, max_attempts_per_swap=1)
        meta = error.exception.metadata
        self.assertEqual(meta["reason"], "proposal limit reached without a valid swap")
        self.assertEqual(meta["attempts"], 1)
        self.assertEqual(meta["duplicate_rejections"], 1)
        self.assertEqual(graph_digest(g), digest)

    def test_decreasing_target_and_bad_chain_rejected(self):
        cross = graph_from_edges(4, [(0, 2), (1, 3)])
        with self.assertRaises(RewiringError):
            degree_preserving_chain(cross, (.5,), seed=1)
        for targets in [(.5, .15), (.15, .15), (-.1,), (float('nan'),)]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                degree_preserving_chain(self.source, targets, seed=1)

    def test_empty_graph_only_accepts_zero_target(self):
        g = graph_from_edges(4, [])
        new, meta = degree_preserving_chain(g, (0.,), seed=1)[0.]
        self.assertEqual(graph_digest(g), graph_digest(new))
        self.assertEqual(meta["achieved_mixing"], 0)
        with self.assertRaises(RewiringError):
            degree_preserving_chain(g, (.15,), seed=1)

    def test_multiple_production_sized_sources(self):
        for seed in [713, 714, 715]:
            source = block_graph(1000, 12, .02, seed)
            chain = degree_preserving_chain(source, (.15, .5), seed=seed + 1000)
            for g, meta in chain.values():
                np.testing.assert_array_equal([len(row) for row in g], [len(row) for row in source])
                self.assertEqual(meta["status"], "completed")


if __name__ == '__main__':
    unittest.main(verbosity=2)
