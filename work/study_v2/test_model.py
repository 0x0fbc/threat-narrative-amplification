"""Structural tests for the revised model, independent of study-run estimates."""
import unittest
from dataclasses import replace
import math
import numpy as np
from model import Parameters, Population, MODES, graph_from_edges, logistic, scores, simulate, simulate_async


def fixture(n=80, seed=991):
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < .11]
    pop = Population(rng.beta(2, 4, n), rng.beta(2, 2, n), np.full(n, .5),
                     np.r_[np.ones(n // 2), -np.ones(n // 2)], rng.random(n), np.array([0, 2]))
    return graph_from_edges(n, edges), pop


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.graph, self.pop = fixture()

    def run_model(self, **kwargs):
        return simulate(self.graph, self.pop, keep_nodes=True, **kwargs)

    def test_zero_threat_variants_equal(self):
        runs = [self.run_model(threat=0, credibility=.8, mode=m) for m in MODES]
        for result in runs[1:]:
            for key in ("shared", "belief", "relayers", "share_time"):
                np.testing.assert_array_equal(result[key], runs[0][key])

    def test_neither_invariant(self):
        a = self.run_model(threat=0, credibility=.2, mode="neither")
        b = self.run_model(threat=1, credibility=.2, mode="neither")
        for key in ("shared", "belief", "relayers", "share_time"):
            np.testing.assert_array_equal(a[key], b[key])

    def test_q_zero_means_no_source_support(self):
        p = replace(Parameters(), identity_weight=0, norm_weight=0)
        base = np.log(self.pop.prior / (1 - self.pop.prior))
        for q in (0, .2, .8):
            ell, _ = scores(self.pop, np.zeros(80), 0, q, 0, "neither", p)
            np.testing.assert_allclose(ell, base + q, atol=1e-14)
            self.assertTrue(np.all(ell >= base - 1e-14))

    def test_source_monotone_fixed_exposure_all_modes(self):
        fractions = np.linspace(0, 1, 80)
        for mode in MODES:
            low = scores(self.pop, fractions, 1, .2, 0, mode)
            high = scores(self.pop, fractions, 1, .8, 0, mode)
            self.assertTrue(np.all(high[0] > low[0]))
            self.assertTrue(np.all(high[1] > low[1]))

    def test_fixed_exposure_derivatives_with_skepticism(self):
        fractions = np.linspace(0, 1, 80)
        threat, eps, q, evidence = .4, 1e-6, .8, -.2
        p = replace(Parameters(), skepticism=1)
        cue = p.evidence_weight * evidence + p.credibility_weight * q
        for mode in MODES:
            rw = mode in ("reweight", "both")
            direct = mode in ("direct", "both")
            plus = scores(self.pop, fractions, threat + eps, q, evidence, mode, p)
            minus = scores(self.pop, fractions, threat - eps, q, evidence, mode, p)
            z = self.pop.dread * threat
            derivative = (-p.attenuation * cue / (1 + p.attenuation * z) ** 2
                          + p.identity_weight * self.pop.identity * self.pop.congruence * p.identity_threat
                          - p.skepticism) if rw else np.zeros(80)
            np.testing.assert_allclose((plus[0] - minus[0]) / (2 * eps), self.pop.dread * derivative, atol=1e-8)
            np.testing.assert_allclose((plus[1] - minus[1]) / (2 * eps),
                                      self.pop.dread * (p.belief_share * derivative + (p.direct_threat if direct else 0)),
                                      atol=1e-8)

    def test_hand_chain_strict_threshold_and_unexposed_prior(self):
        graph = graph_from_edges(4, [(0, 1), (1, 2)])
        pop = Population(np.full(4, .2), np.full(4, .5), np.zeros(4), np.ones(4),
                         np.array([.9, .49, .5, .1]), np.array([0]))
        p = replace(Parameters(), share_intercept=0, belief_share=0, direct_threat=0,
                    expressive_identity=0, expressive_norm=0)
        result = simulate(graph, pop, 0, .5, mode="neither", p=p, keep_nodes=True)
        np.testing.assert_array_equal(result["shared"], [True, True, False, False])
        self.assertAlmostEqual(result["belief"][1], float(logistic(math.log(.2 / .8) + .5 + 1.25)))
        self.assertEqual(result["belief"][3], .2)
        self.assertEqual(result["share_rate"], 1 / 3)

    def test_no_edges_and_no_seeds(self):
        for graph, pop in [(graph_from_edges(80, []), self.pop),
                           (self.graph, replace(self.pop, seeds=np.array([], dtype=int)))]:
            result = simulate(graph, pop, 1, .8, keep_nodes=True)
            self.assertEqual(result["share_rate"], 0)
            self.assertIsNone(result["low_belief_fraction"])
            np.testing.assert_array_equal(result["belief"][~result["exposed"]], pop.prior[~result["exposed"]])

    def test_previously_amplifying_agents_update_belief(self):
        graph = graph_from_edges(4, [(0, 1), (1, 2)])
        pop = Population(np.full(4, .3), np.full(4, .5), np.zeros(4), np.ones(4),
                         np.array([1, 0, 0, 1.]), np.array([0]))
        result = simulate(graph, pop, 0, .8, mode="neither", keep_nodes=True)
        self.assertLess(result["at_share"][1], result["belief"][1])
        self.assertEqual(result["relayers"][1], 2)
        final, _ = scores(pop, result["fractions"], 0, .8, 0, "neither")
        self.assertEqual(result["belief"][1], float(logistic(final[1])))

    def test_source_not_repeatedly_accumulated(self):
        graph = graph_from_edges(4, [(0, 1), (0, 2), (1, 2)])
        pop = Population(np.full(4, .3), np.full(4, .5), np.zeros(4), np.ones(4),
                         np.array([1, 0, 1, 1.]), np.array([0]))
        result = simulate(graph, pop, 0, .8, mode="neither", keep_nodes=True)
        expected = float(logistic(math.log(.3 / .7) + .8 + 2.5))
        self.assertAlmostEqual(result["belief"][2], expected)
        self.assertEqual(result["relayers"][2], 2)

    def test_direct_reach_and_conditional_belief_monotonicity(self):
        for q in (.2, .5, .8):
            low = self.run_model(threat=0, credibility=q, mode="direct")
            high = self.run_model(threat=1, credibility=q, mode="direct")
            self.assertTrue(np.all(~low["shared"] | high["shared"]))
            self.assertTrue(np.all(~low["exposed"] | high["exposed"]))
            self.assertTrue(np.all(high["belief"][low["exposed"]] >= low["belief"][low["exposed"]]))
            congruent = self.pop.congruence == 1
            self.assertTrue(np.all(high["belief"][congruent] >= low["belief"][congruent]))
            if q >= .4:
                self.assertTrue(np.all(high["belief"] >= low["belief"]))

    def test_negative_evidence_non_decline_not_assumed(self):
        graph = graph_from_edges(4, [(0, 1), (1, 2)])
        pop = Population(np.full(4, .8), np.ones(4), np.full(4, .5), np.ones(4),
                         np.array([1, .35, .35, 1.]), np.array([0]))
        p = replace(Parameters(), norm_weight=0, expressive_norm=0, direct_threat=3)
        low = simulate(graph, pop, 0, .2, -2, "direct", p, True)
        high = simulate(graph, pop, 1, .2, -2, "direct", p, True)
        self.assertFalse(low["exposed"][2])
        self.assertTrue(high["exposed"][2])
        self.assertLess(high["belief"][2], low["belief"][2])

    def test_population_belief_decomposition(self):
        low = self.run_model(threat=0, credibility=.2, mode="direct")
        high = self.run_model(threat=1, credibility=.2, mode="direct")
        eligible = np.ones(80, dtype=bool)
        eligible[self.pop.seeds] = False
        old = eligible & low["exposed"]
        new = eligible & high["exposed"] & ~low["exposed"]
        term1 = np.sum(high["belief"][old] - low["belief"][old])
        term2 = np.sum(high["belief"][new] - self.pop.prior[new])
        self.assertGreaterEqual(term1, 0)
        self.assertAlmostEqual((term1 + term2) / eligible.sum(),
                               high["mean_belief_change"] - low["mean_belief_change"])

    def test_fixed_w_full_public_trajectory_exact(self):
        p0 = Parameters()
        for mode in MODES:
            for threat in (0, 1):
                ref = self.run_model(threat=threat, credibility=.8, mode=mode, p=p0)
                for beta, alpha in [(0, 4), (.5, 3.5), (1, 3)]:
                    other = self.run_model(threat=threat, credibility=.8, mode=mode,
                                           p=replace(p0, norm_weight=beta, expressive_norm=alpha))
                    for key in ("shared", "exposed", "relayers", "share_time", "fractions"):
                        np.testing.assert_array_equal(other[key], ref[key])
                    self.assertEqual(other["history"], ref["history"])
                    recipients = ref["exposed"].copy()
                    recipients[self.pop.seeds] = False
                    self.assertTrue(np.any(other["belief"][recipients] != ref["belief"][recipients]))

    def test_perturbing_total_w_changes_a_threshold_activation(self):
        # A degree-two recipient sees one incoming broadcast, so f=0.5.
        # Scores 2 and 2.05 straddle its fixed logit threshold 2.025.
        graph = graph_from_edges(4, [(0, 1), (1, 2)])
        pop = Population(np.full(4, .5), np.zeros(4), np.zeros(4), np.ones(4),
                         np.array([1., float(logistic(2.025)), 1., 0.]), np.array([0]))
        p = replace(Parameters(), share_intercept=0., norm_weight=0.,
                    direct_threat=0., expressive_identity=0., expressive_norm=4.)
        low = simulate(graph, pop, 0., 0., mode="neither", p=p, keep_nodes=True)
        high = simulate(graph, pop, 0., 0., mode="neither",
                        p=replace(p, expressive_norm=4.1), keep_nodes=True)
        self.assertFalse(low["shared"][1])
        self.assertTrue(high["shared"][1])
        self.assertFalse(high["shared"][2])  # u=1 never passes a finite score.
        self.assertFalse(high["shared"][3])  # u=0 does not remove exposure gating.

    def test_newly_exposed_incongruent_agent_can_lower_population_belief(self):
        # Direct threat recruits node 1, whose broadcast newly exposes node 2.
        # Positive source support .2 does not offset node 2's identity cue -.4.
        graph = graph_from_edges(4, [(0, 1), (1, 2)])
        pop = Population(np.array([.5, .5, .8, .8]), np.ones(4), np.full(4, .5),
                         np.array([1., 1., -1., -1.]),
                         np.array([1., .4, 1., 1.]), np.array([0]))
        p = replace(Parameters(), norm_weight=0., expressive_norm=0.)
        low = simulate(graph, pop, 0., .2, mode="direct", p=p, keep_nodes=True)
        high = simulate(graph, pop, 1., .2, mode="direct", p=p, keep_nodes=True)
        eligible = np.array([False, True, True, True])
        old = eligible & low["exposed"]
        new = eligible & high["exposed"] & ~low["exposed"]
        np.testing.assert_array_equal(np.flatnonzero(old), [1])
        np.testing.assert_array_equal(np.flatnonzero(new), [2])
        self.assertTrue(np.all(high["shared"][low["shared"]]))
        self.assertEqual(high["belief"][1], low["belief"][1])
        self.assertLess(high["belief"][2], pop.prior[2])
        self.assertAlmostEqual(high["belief"][2], float(logistic(math.log(4.) - .2)))
        term1 = np.sum(high["belief"][old] - low["belief"][old])
        term2 = np.sum(high["belief"][new] - pop.prior[new])
        self.assertEqual(term1, 0.)
        self.assertLess(term2, 0.)
        self.assertAlmostEqual((term1 + term2) / eligible.sum(),
                               high["mean_belief_change"] - low["mean_belief_change"])
        self.assertGreater(high["share_rate"], low["share_rate"])
        self.assertLess(high["mean_belief"], low["mean_belief"])

    def test_fair_async_terminal_closure_all_modes(self):
        for mode in MODES:
            for threat in (0, 1):
                sync = self.run_model(threat=threat, credibility=.8, mode=mode)
                for seed in (4, 31, 122):
                    async_result = simulate_async(self.graph, self.pop, threat, .8, mode=mode, seed=seed, keep_nodes=True)
                    for key in ("shared", "exposed", "relayers", "belief", "fractions"):
                        np.testing.assert_array_equal(async_result[key], sync[key])

    def test_zero_beta_relay_counts_do_not_change_belief(self):
        p = replace(Parameters(), norm_weight=0)
        a = scores(self.pop, np.zeros(80), 1, .8, 0, "both", p)
        b = scores(self.pop, np.ones(80), 1, .8, 0, "both", p)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertTrue(np.all(b[1] > a[1]))

    def test_numerical_threshold_boundaries_and_saturation_report(self):
        graph = graph_from_edges(4, [(0, 1), (0, 2)])
        pop = Population(np.full(4, .5), np.ones(4), np.zeros(4), np.ones(4),
                         np.array([1, 0, 1, 0.]), np.array([0]))
        p = replace(Parameters(), share_intercept=-1000)
        result = simulate(graph, pop, 0, .5, p=p, keep_nodes=True)
        self.assertTrue(result["shared"][1])  # u=0, despite floating propensity underflow
        self.assertFalse(result["shared"][2])  # u=1 never activates at a finite score
        self.assertFalse(result["shared"][3])  # u=0 still needs exposure
        self.assertGreater(result["numerical_saturation"]["propensity_zero"], 0)

    def test_bounded_finite_and_unique(self):
        result = self.run_model(threat=1, credibility=.8)
        self.assertTrue(((result["belief"] > 0) & (result["belief"] < 1)).all())
        self.assertLessEqual(result["transmitting_generations"], 80)
        self.assertTrue((result["relayers"] <= np.array([len(row) for row in self.graph])).all())
        self.assertEqual(sum(row["new_sharers"] for row in result["history"]), result["endogenous_sharers"])
        self.assertTrue(all(v == 0 for v in result["numerical_saturation"].values()))

    def test_reverse_and_balanced_seeds(self):
        reversed_pop = replace(self.pop, seeds=np.array([40, 42]))
        reverse = simulate(self.graph, reversed_pop, 1, .8)
        self.assertEqual(reverse["other_share_rate"], reverse["group0_share_rate"])
        balanced_pop = replace(self.pop, seeds=np.array([0, 40]))
        balanced = simulate(self.graph, balanced_pop, 1, .8)
        self.assertIsNone(balanced["other_share_rate"])
        self.assertIsNone(balanced["local_share_rate"])

    def test_invalid_inputs_rejected(self):
        for pop in (replace(self.pop, seeds=np.array([0, 0])),
                    replace(self.pop, seeds=np.array([80])),
                    replace(self.pop, seeds=np.array([1.5])),
                    replace(self.pop, dread=np.full(80, np.nan)),
                    replace(self.pop, prior=np.ones(80)),
                    replace(self.pop, congruence=np.zeros(80))):
            with self.assertRaises(ValueError):
                simulate(self.graph, pop, 1, .8)
        for params in (replace(Parameters(), attenuation=-1),
                       replace(Parameters(), credibility_weight=-1),
                       replace(Parameters(), skepticism=-1)):
            with self.assertRaises(ValueError):
                simulate(self.graph, self.pop, 1, .8, p=params)
        bad_graph = list(self.graph)
        bad_graph[0] = np.array([0])
        with self.assertRaises(ValueError):
            simulate(tuple(bad_graph), self.pop, 1, .8)

    def test_order_of_neighbors_does_not_change_sync_result(self):
        a = self.run_model(threat=1, credibility=.8)
        b = simulate(tuple(row[::-1] for row in self.graph),
                     replace(self.pop, seeds=self.pop.seeds[::-1]), 1, .8, keep_nodes=True)
        for key in ("belief", "shared", "relayers", "share_time"):
            np.testing.assert_array_equal(a[key], b[key])

    def test_unsigned_small_integer_adjacency_has_no_code_overflow(self):
        unsigned = tuple(row.astype(np.uint8) for row in self.graph)
        a = self.run_model(threat=1, credibility=.8)
        b = simulate(unsigned, self.pop, 1, .8, keep_nodes=True)
        np.testing.assert_array_equal(a["belief"], b["belief"])
        np.testing.assert_array_equal(a["shared"], b["shared"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
