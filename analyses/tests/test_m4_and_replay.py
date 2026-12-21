"""Unit tests: combined-pathway decomposition on a synthetic population, and an independent
recomputation of M4 cells straight from results.jsonl."""
import sys
sys.dont_write_bytecode = True
import json
import unittest
from pathlib import Path
import numpy as np

PB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PB))
import analysis_common as pc  # noqa: E402
import replay_combined_anchors as rp  # noqa: E402

sm, sd, sr = rp.study_model, rp.study_design, rp.study_runner


def tiny_world(seed=7, n=80):
    rng = np.random.default_rng(seed)
    edges = set()
    for i in range(n):
        for j in rng.choice(n, size=5, replace=False):
            if i != j:
                edges.add((min(i, int(j)), max(i, int(j))))
    graph = sm.graph_from_edges(n, sorted(edges))
    pop = sm.Population(prior=np.clip(rng.beta(2, 4, n), 0.01, 0.99), dread=rng.uniform(size=n), identity=rng.uniform(size=n),
                        congruence=rng.choice([-1, 1], size=n), threshold=rng.uniform(size=n), seeds=np.array([0, 1, 2, 3]))
    sL = sd.Scenario('t-L', 'M1', 0.1, rp.Q, rp.BETA, 0.0, 'neither')
    sH = sd.Scenario('t-H', 'M1', 0.1, rp.Q, rp.BETA, 1.0, 'both')
    run = lambda s: sm.simulate(graph, pop, s.threat, s.q, s.evidence, s.mode, sr.parameters(s), keep_nodes=True)
    return graph, pop, sL, sH, run(sL), run(sH)


class Decomposition(unittest.TestCase):
    def test_identities_hold_in_every_agent_and_in_total(self):
        for seed in (7, 8, 9):
            _, pop, sL, sH, rL, rH = tiny_world(seed)
            out = rp.decompose_pair(pop, sL, sH, rL, rH)
            c = out['checks']
            self.assertLess(c['belief_reconstruction_max_abs_error'], 1e-15)
            self.assertEqual(c['unexposed_belief_equals_prior_max_abs_error'], 0.0)
            for k in ('cue_plus_relay_vs_agent_diff_cue_first', 'cue_plus_relay_vs_agent_diff_relay_first', 'cue_plus_relay_vs_agent_diff_symmetric'):
                self.assertLess(c[k], rp.AGENT_TOL)
            for k, v in out['overall_sum_checks'].items():
                self.assertLess(abs(v), 1e-14, k)
            self.assertLess(abs(out['community_contribution_sum_error']), 1e-14)
            cnt = out['counts']
            self.assertEqual(cnt['common'] + cnt['gained'] + cnt['lost'] + cnt['neither'], cnt['nonseeds'])
            ns = np.ones(len(pop.prior), bool)
            ns[pop.seeds] = False
            self.assertAlmostEqual(out['delta_B_total'], float((rH['belief'] - rL['belief'])[ns].mean()), places=15)
            self.assertAlmostEqual(out['delta_B_total'], rH['mean_belief'] - rL['mean_belief'], places=14)

    def test_symmetric_is_average_of_orderings(self):
        _, pop, sL, sH, rL, rH = tiny_world()
        o = rp.decompose_pair(pop, sL, sH, rL, rH)['overall']
        self.assertAlmostEqual(o['symmetric_cue'], 0.5 * (o['cue_first_cue'] + o['relay_first_cue']), places=16)
        self.assertAlmostEqual(o['symmetric_relay'], 0.5 * (o['cue_first_relay'] + o['relay_first_relay']), places=16)

    def test_community_fractions_are_within_unit_interval(self):
        _, pop, sL, sH, rL, rH = tiny_world()
        out = rp.decompose_pair(pop, sL, sH, rL, rH)
        for k in 'AB':
            e = out['communities'][k]
            parts = e['common_exposure_fraction'] + e['gained_exposure_fraction'] + e['lost_exposure_fraction'] + e['neither_exposed_fraction']
            self.assertAlmostEqual(parts, 1.0, places=14)
            self.assertAlmostEqual(e['exposure_fraction_D1'], e['common_exposure_fraction'] + e['gained_exposure_fraction'], places=14)
            self.assertAlmostEqual(e['exposure_fraction_D0'], e['common_exposure_fraction'] + e['lost_exposure_fraction'], places=14)

    def test_planted_fault_is_detected(self):
        _, pop, sL, sH, rL, rH = tiny_world()
        bad = dict(rH)
        belief = rH['belief'].copy()
        common = np.flatnonzero(rL['exposed'] & rH['exposed'] & ~np.isin(np.arange(len(belief)), pop.seeds))
        belief[common[0]] += 1e-3
        bad['belief'] = belief
        out = rp.decompose_pair(pop, sL, sH, rL, bad)
        self.assertGreater(out['checks']['belief_reconstruction_max_abs_error'], 5e-4)


class M4Independent(unittest.TestCase):
    def test_cells_recomputed_from_raw_rows_match_saved(self):
        saved = json.loads((PB / 'results' / 'm4_fixed_w_contrasts.json').read_text())
        plan = json.loads(pc.EXECUTION_PLAN.read_text())
        mu, q, mode = 0.15, 0.8, 'both'
        # independent id lookup: M4 scenarios by setting label, beta_N = 2.5 reference is the M1 scenario
        def pick(module, beta, threat, m, setting):
            hits = [s['id'] for s in plan['scenarios'] if s['module'] == module and s['mu'] == mu and s['q'] == q and s['beta_N'] == beta
                    and s['threat'] == threat and s['mode'] == m and s['setting'] == setting]
            self.assertEqual(len(hits), 1)
            return hits[0]
        spec = {0.5: ('M4', 'w4_beta_0.5'), 2.5: ('M1', 'default')}
        ids = {b: (pick(mod, b, 0.0, 'neither', st), pick(mod, b, 1.0, mode, st)) for b, (mod, st) in spec.items()}
        want = {i for pair in ids.values() for i in pair}
        vals = {}
        with open(pc.MAIN_RESULTS) as f:
            for line in f:
                if not any(f'"scenario_id":"{i}"' in line for i in want):
                    continue
                r = json.loads(line)
                if r['graph_id'] < 20:
                    vals[(r['scenario_id'], r['graph_id'], r['draw'])] = (r['metrics']['share_rate'], r['metrics']['mean_belief'])
        cell = next(c for c in saved['m4_fixed_w_contrasts'] if (c['mu'], c['q'], c['mode']) == (mu, q, mode))
        dR = {}
        for b, (i0, i1) in ids.items():
            for k, name in ((0, 'delta_R'), (1, 'delta_B')):
                blocks = [np.mean([vals[(i1, g, d)][k] - vals[(i0, g, d)][k] for d in range(2)]) for g in range(20)]
                got = cell['allocations'][f'beta_N={b:g}'][name]
                self.assertAlmostEqual(got['mean'], float(np.mean(blocks)), places=14)
                self.assertAlmostEqual(got['block_se'], float(np.std(blocks, ddof=1) / np.sqrt(20)), places=14)
                if k == 0:
                    dR[b] = blocks
        # Proposition 4: allocation does not change Delta R, block by block
        self.assertLess(max(abs(x - y) for x, y in zip(dR[0.5], dR[2.5])), 1e-12)
        # ...while Delta B differs (the check is not vacuous)
        self.assertGreater(abs(cell['allocations']['beta_N=0.5']['delta_B']['mean'] - cell['allocations']['beta_N=2.5']['delta_B']['mean']), 1e-4)

    def test_proposition4_and_raw_rows(self):
        saved = json.loads((PB / 'results' / 'm4_fixed_w_contrasts.json').read_text())
        chk = saved['proposition4_check']
        self.assertTrue(chk['proposition4_invariance_pass'])
        self.assertLess(chk['max_abs_block_delta_R_difference_across_allocations'], 1e-12)
        self.assertEqual(chk['raw_rows_compared'], 2880)
        for k, v in chk['raw_row_max_abs_difference_M4_vs_M1_reference'].items():
            self.assertLess(v, 1e-12, k)


if __name__ == '__main__':
    unittest.main()
