"""Independent fixed-point oracle on every simple four-node graph.

The reference equations below are composed directly from protocol constants;
they do not call the simulator's scores, initialization, or summary helpers.
This is a structural verification, not a source of study estimates.
"""
import itertools
import unittest

import numpy as np

from model import Population, simulate


class DirectEquationOracleChecks(unittest.TestCase):
    def test_every_simple_four_node_graph_matches_written_equations(self):
        edge_options = list(itertools.combinations(range(4), 2))
        prior = np.array([.3, .4, .7, .6])
        sensitivity = np.array([.2, .8, .6, .4])
        identity = np.full(4, .5)
        congruence = np.array([1., 1., -1., -1.])
        threshold = np.array([.9, .23, .48, .69])
        pop = Population(prior, sensitivity, identity, congruence,
                         threshold, np.array([0]))
        threshold_logit = np.log(threshold) - np.log1p(-threshold)
        comparisons = 0

        for mask in range(1 << len(edge_options)):
            neighbors = [[] for _ in range(4)]
            for bit, (a, b) in enumerate(edge_options):
                if mask & (1 << bit):
                    neighbors[a].append(b)
                    neighbors[b].append(a)
            graph = tuple(np.asarray(row, dtype=np.int64) for row in neighbors)

            for threat, mode in itertools.product(
                    (0., 1.), ("neither", "direct", "reweight", "both")):
                with self.subTest(graph_mask=mask, threat=threat, mode=mode):
                    reweight = int(mode in ("reweight", "both"))
                    direct = int(mode in ("direct", "both"))
                    activation = sensitivity * threat
                    # Protocol defaults: e=0, q=.2, beta_E=beta_Q=kappa=eta=1.
                    base = (np.log(prior) - np.log1p(-prior)
                            + .2 / (1 + reweight * activation)
                            + .8 * identity * congruence
                            * (1 + reweight * activation))
                    nonrelay_score = (-1.8 + base + direct * activation
                                      + .4 * identity * congruence)
                    # alpha_B*beta_N + alpha_N = 1*2.5 + 1.5.
                    total_relay_weight = 4.
                    active = np.array([True, False, False, False])

                    def fractions(active_set):
                        return np.array([
                            active_set[row].sum() / len(row) if len(row) else 0.
                            for row in graph
                        ])

                    while True:
                        fraction = fractions(active)
                        next_active = active | (
                            (fraction > 0)
                            & (nonrelay_score + total_relay_weight * fraction
                               > threshold_logit))
                        if np.array_equal(next_active, active):
                            break
                        active = next_active

                    fraction = fractions(active)
                    exposed = np.array([
                        bool(active[row].any()) if len(row) else False
                        for row in graph
                    ])
                    exposed[0] = True
                    belief = prior.copy()
                    final_logits = base[exposed] + 2.5 * fraction[exposed]
                    # Independent ordinary logistic suffices at these mild scores.
                    belief[exposed] = 1. / (1. + np.exp(-final_logits))

                    result = simulate(graph, pop, threat, .2,
                                      mode=mode, keep_nodes=True)
                    np.testing.assert_array_equal(result["shared"], active)
                    np.testing.assert_array_equal(result["exposed"], exposed)
                    # Seed confidence is not an outcome; compare every nonseed.
                    np.testing.assert_allclose(result["belief"][1:], belief[1:],
                                               rtol=1e-14, atol=1e-14)
                    comparisons += 1

        self.assertEqual(comparisons, 512)


if __name__ == "__main__":
    unittest.main(verbosity=2)
