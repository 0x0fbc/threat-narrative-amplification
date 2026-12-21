"""Independent inventory and structural acceptance audit; no regime selection."""
from pathlib import Path
import sys, json, math, hashlib
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from design import Design, EXPECTED, Scenario
from runner import DataFactory
from networks import graph_digest


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_finite(obj):
    if isinstance(obj, float):
        assert math.isfinite(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            check_finite(value)
    elif isinstance(obj, list):
        for value in obj:
            check_finite(value)


def close(a, b, tol=2e-14):
    return abs(a-b) <= tol


def audit():
    d = Design()
    manifest = json.loads((ROOT/'main/run_manifest.json').read_text())
    freeze = json.loads((ROOT/'production_freeze.json').read_text())
    physical = json.loads((ROOT/'main/physical_design.json').read_text())
    # JSON normalizes tuple-valued prior shapes to lists.
    assert canonical(physical) == canonical(d.export())
    assert manifest['configuration']['source_hashes'] == freeze['source_hashes']
    assert all(sha(ROOT/name) == digest for name, digest in freeze['source_hashes'].items())
    assert sha(ROOT/'prospective_analysis_plan.json') == freeze['analysis_plan_sha256']
    assert sha(ROOT/'prospective_execution_plan.json') == freeze['execution_plan_sha256']
    protocol_path=ROOT/'protocol_design.json'
    if not protocol_path.exists():protocol_path=ROOT.parent/'protocol_v2/design_manifest.json'
    assert sha(protocol_path) == freeze['protocol_design_sha256']
    assert hashlib.sha256(canonical(physical).encode()).hexdigest() == manifest['configuration']['design_sha256']

    expected = {(s.id, g, b) for s in d.scenarios for g in range(s.graphs) for b in range(s.draws)}
    rows, seen_ids = {}, set()
    counts, saturation = Counter(), Counter()
    bound_checks = 0
    with (ROOT/'main/results.jsonl').open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            key = (row['scenario_id'], row['graph_id'], row['draw'])
            assert key not in rows and row['run_id'] not in seen_ids
            s = d.by_id[row['scenario_id']]
            assert row['module'] == s.module
            assert row['run_id'] == f"main/{s.id}/g{row['graph_id']:02d}/b{row['draw']}"
            metrics = row['metrics']
            check_finite(metrics)
            for name in ('share_rate', 'group0_share_rate', 'group1_share_rate', 'exposure_rate',
                         'mean_belief', 'group0_mean_belief', 'group1_mean_belief',
                         'endorsement_rate', 'low_belief_rate'):
                assert 0 <= metrics[name] <= 1, (row['run_id'], name)
            for name in ('mean_belief_change', 'group0_belief_change', 'group1_belief_change',
                         'endorsement_change', 'belief_gap_change'):
                assert -1 <= metrics[name] <= 1, (row['run_id'], name)
            if metrics['low_belief_fraction'] is not None:
                assert 0 <= metrics['low_belief_fraction'] <= 1
            seeds = max(1, round(s.n*.01))
            eligible = s.n-seeds
            assert 0 <= metrics['low_belief_count'] <= metrics['endogenous_sharers'] <= eligible
            assert close(metrics['share_rate'], metrics['endogenous_sharers']/eligible)
            assert close(metrics['low_belief_rate'], metrics['low_belief_count']/eligible)
            assert metrics['no_endogenous_sharing'] == (metrics['endogenous_sharers'] == 0)
            assert (metrics['low_belief_fraction'] is None) == (metrics['endogenous_sharers'] == 0)
            if s.seed_mode == 'A':
                den_a, den_b = s.n//2-seeds, s.n//2
            elif s.seed_mode == 'B':
                den_a, den_b = s.n//2, s.n//2-seeds
            else:
                den_a = den_b = s.n//2-seeds//2
            assert close(metrics['share_rate'], (den_a*metrics['group0_share_rate']+den_b*metrics['group1_share_rate'])/eligible)
            assert close(metrics['mean_belief'], (den_a*metrics['group0_mean_belief']+den_b*metrics['group1_mean_belief'])/eligible)
            assert close(metrics['mean_belief_change'], (den_a*metrics['group0_belief_change']+den_b*metrics['group1_belief_change'])/eligible)
            assert 1 <= metrics['transmitting_generations'] <= s.n
            assert metrics['schedule'] == 'synchronous'
            saturation.update(metrics['numerical_saturation'])
            counts[s.module] += 1
            bound_checks += 1
            rows[key] = row
            seen_ids.add(row['run_id'])

    assert set(rows) == expected
    assert counts == Counter({m: c*g*2 for m, (c, g) in EXPECTED.items()})
    assert counts == Counter(manifest['new_execution_counts'])
    assert manifest['status'] == 'complete' and manifest['completed_executions'] == len(rows) == 62560
    assert all(value == 0 for value in saturation.values())
    digest = hashlib.sha256()
    for row in sorted(rows.values(), key=lambda item: item['run_id']):
        digest.update((canonical(row)+'\n').encode())
    assert digest.hexdigest() == manifest['scientific_results_sha256']

    public = ['share_rate', 'local_share_rate', 'other_share_rate', 'group0_share_rate',
              'group1_share_rate', 'exposure_rate', 'endogenous_sharers', 'no_endogenous_sharing',
              'transmitting_generations', 'schedule', 'timing_unit']
    equality = 0
    for s in d.scenarios:
        if s.module != 'M4':
            continue
        for g in range(s.graphs):
            for b in range(s.draws):
                a = rows[(s.id, g, b)]['metrics']
                reference = rows[(s.reference_id, g, b)]['metrics']
                assert all(a[name] == reference[name] for name in public), (s.id, g, b)
                equality += 1
    assert equality == 2880

    monotone = global_belief = 0
    for s in d.scenarios:
        if not (s.module == 'M1' and s.threat == 1 and s.mode == 'direct'):
            continue
        for g in range(s.graphs):
            for b in range(s.draws):
                high = rows[(s.id, g, b)]['metrics']
                low = rows[(s.baseline_id, g, b)]['metrics']
                for name in ('share_rate', 'group0_share_rate', 'group1_share_rate',
                             'exposure_rate', 'group0_mean_belief'):
                    assert high[name]+2e-14 >= low[name], (s.id, g, b, name)
                if s.q >= .5:
                    assert high['mean_belief']+2e-14 >= low['mean_belief']
                    assert high['group1_mean_belief']+2e-14 >= low['group1_mean_belief']
                    global_belief += 1
                monotone += 1
    assert monotone == 6480 and global_belief == 4320

    provenance = json.loads((ROOT/'main/graph_provenance.json').read_text())
    preflight = json.loads((ROOT/'production_graph_preflight.json').read_text())
    assert provenance['degree_chains'] == preflight['degree_chains']
    assert len(provenance['degree_chains']) == 40
    factory = DataFactory('main')
    regenerated = 0
    for gid in range(20):
        source = factory.graph(Scenario('auditbase', 'M1', .02, .2, 2.5, 0., 'neither'), gid)
        degrees = np.asarray([len(row) for row in source])
        for mu in (.15, .5):
            s = Scenario('audit', 'M6', mu, .2, 2.5, 0., 'neither', graph_kind='degree_chain')
            graph = factory.graph(s, gid)
            key = f'N1000/k12/g{gid:02d}/mu{mu:g}'
            metadata = provenance['degree_chains'][key]
            np.testing.assert_array_equal(np.asarray([len(row) for row in graph]), degrees)
            assert metadata['actor_degrees_preserved'] and metadata['edge_count_preserved']
            assert metadata['status'] == 'completed'
            assert graph_digest(graph) == metadata['graph_sha256']
            assert factory.chain_metadata[key] == metadata
            regenerated += 1
    assert regenerated == 40

    report = {
        'status': 'passed',
        'scope': 'Independent acceptance audit of the completed new study; no scientific regime selection or effect summaries.',
        'result_rows': len(rows), 'complete_expected_run_id_inventory': True,
        'module_counts': dict(counts), 'unique_run_ids': len(seen_ids),
        'all_declared_source_hashes_match_preoutcome_freeze': True,
        'frozen_execution_analysis_and_protocol_hashes_match': True,
        'physical_design_matches_code_registry': True,
        'scientific_results_sha256': digest.hexdigest(),
        'manifest_digest_matches_recomputed_rows': True,
        'finite_bounds_and_weighted_denominator_rows_checked': bound_checks,
        'numerical_saturation_totals': dict(saturation),
        'fixed_w_public_scalar_comparisons': equality,
        'fixed_w_scope': 'All recorded transmission scalars; full node trajectories were checked separately in the pilot.',
        'direct_only_monotonicity_comparisons': monotone,
        'direct_only_metrics_checked': ['total and both community amplification', 'total exposure', 'congruent community mean belief'],
        'supportive_q_global_belief_nondec_comparisons': global_belief,
        'degree_chain_metadata_records_matching_preflight': len(provenance['degree_chains']),
        'degree_chain_graphs_independently_regenerated': regenerated,
        'degree_chain_regeneration_checks': ['exact actor degree vectors', 'edge-count flags', 'digests', 'complete metadata agreement'],
        'graph_provenance_records': len(provenance['graphs']),
        'population_provenance_records': len(provenance['populations'])
    }
    (ROOT/'analysis/main_acceptance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
