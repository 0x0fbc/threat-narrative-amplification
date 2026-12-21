"""Independent primary inference audit using raw rows and a naive bootstrap.

Does not import the analysis engine or its block/interval helpers.
"""
from pathlib import Path
from collections import Counter
import json, math, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def condition_key(condition):
    return json.dumps(condition, sort_keys=True, separators=(',', ':'))


def audit():
    plan = json.loads((ROOT/'prospective_analysis_plan.json').read_text())
    output = json.loads((ROOT/'main/analysis/analysis_results.json').read_text())
    reported = {c['id']: c for c in output['contrasts']}
    assert len(reported) == len(plan['contrasts']) == 5176
    assert output['main_execution_count'] == 62560
    assert output['interpretation'] == plan['inference']['interpretation']
    assert output['interpretation'] == 'Monte Carlo uncertainty within the simulator, not human-population uncertainty'
    assert output['coverage_scope'] == plan['inference']['coverage_scope']
    assert 'within each named family' in output['coverage_scope']
    raw = {}
    with (ROOT/'main/results.jsonl').open(encoding='utf-8') as file:
        for line in file:
            row = json.loads(line)
            key = (row['scenario_id'], row['graph_id'], row['draw'])
            assert key not in raw
            raw[key] = row['metrics']
    assert len(raw) == 62560
    cached = {}

    def scenario_block_means(sid, metric, graphs, draws):
        key = sid, metric, graphs, draws
        if key not in cached:
            # Explicitly average actor draws inside each graph before contrast.
            cached[key] = np.array([
                sum(raw[(sid, graph, draw)][metric] for draw in range(draws)) / draws
                for graph in range(graphs)
            ], dtype=float)
        return cached[key]

    def family_matrix(name):
        contrasts = [c for c in plan['contrasts'] if c['family'] == name]
        n = contrasts[0]['graph_count']
        result = np.zeros((n, len(contrasts)))
        for column, c in enumerate(contrasts):
            for sid, weight in c['weights'].items():
                result[:, column] += weight * scenario_block_means(
                    sid, c['metric'], c['graph_count'], c['draws'])
        return contrasts, result

    primary, matrix = family_matrix('primary')
    n, p = matrix.shape
    assert (n, p) == (30, 792)
    means = matrix.mean(axis=0)
    errors = matrix.std(axis=0, ddof=1)/math.sqrt(n)
    assert np.all(errors > 0)
    mean_error = se_error = 0.
    for column, contrast in enumerate(primary):
        result = reported[contrast['id']]
        assert result['weights'] == contrast['weights']
        assert result['metric'] == contrast['metric']
        assert result['graph_count'] == 30 and result['draws'] == 2
        assert result['status'] == 'estimated'
        mean_error = max(mean_error, abs(result['estimate']-means[column]))
        se_error = max(se_error, abs(result['standard_error']-errors[column]))
    assert mean_error <= 2e-15 and se_error <= 2e-15

    stream = plan['inference']['bootstrap_stream']
    seed = stream['master_entropy']+[stream['family_codes']['primary']]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    replicates = plan['inference']['bootstrap_replicates']
    assert replicates == 5000
    maxima = np.empty(replicates)
    for repeat in range(replicates):
        # Independent implementation: direct resampled means, no count matrix
        # and no call to production bootstrap or centering helpers.
        indices = rng.integers(0, n, size=n)
        resampled_mean = matrix[indices, :].mean(axis=0)
        maxima[repeat] = np.max(np.abs((resampled_mean-means)/errors))
    critical = float(np.quantile(maxima, plan['inference']['coverage'], method='higher'))
    saved_critical = output['families']['primary']['critical_value']
    assert abs(critical-saved_critical) <= 2e-12
    interval_error = 0.
    for column, contrast in enumerate(primary):
        result = reported[contrast['id']]
        lower, upper = means[column]-critical*errors[column], means[column]+critical*errors[column]
        interval_error = max(interval_error, abs(result['lower']-lower), abs(result['upper']-upper))
    assert interval_error <= 5e-14

    # Rebuild all endpoint pairings and every declared margin independently.
    pairs = {}
    for contrast in primary:
        if contrast['kind'] != 'endpoint_threat_effect':
            continue
        key = condition_key(contrast['condition'])
        pairs.setdefault(key, {})[contrast['metric']] = reported[contrast['id']]
    assert len(pairs) == 324
    margins = [plan['regime_rules']['main_margin']]+plan['regime_rules']['sensitivity_margins']
    saved_classes = {(condition_key(c['condition']), c['margin']): c
                     for c in output['primary_classifications']}
    assert len(saved_classes) == 972
    summaries = {}
    for margin in margins:
        counters = Counter(cases=324, dissociation=0, not_estimable=0,
                           approximately_unchanged_belief=0, belief_decrease=0)
        for key, pair in pairs.items():
            r, b = pair['share_rate'], pair['mean_belief']
            expected = {
                'material_amplification': r['lower'] > margin,
                'no_material_net_belief_increase': b['upper'] < margin,
                'dissociation': r['lower'] > margin and b['upper'] < margin,
                'approximately_unchanged_belief': b['lower'] >= -margin and b['upper'] <= margin,
                'belief_decrease': b['upper'] < 0,
            }
            saved = saved_classes[(key, margin)]
            assert saved['classification_status'] == 'estimable'
            assert all(saved[field] == value for field, value in expected.items())
            for field in ('dissociation', 'approximately_unchanged_belief', 'belief_decrease'):
                counters[field] += int(expected[field])
        summaries[str(margin)] = dict(counters)
    assert summaries == output['primary_classification_summary']
    assert summaries['0.02']['dissociation'] == 127

    supporting, support_matrix = family_matrix('supporting')
    constant = np.all(support_matrix == support_matrix[0, :], axis=0)
    unknown = 0
    for index, c in enumerate(supporting):
        result = reported[c['id']]
        if constant[index] and not c['structurally_zero']:
            assert result['status'] == 'not_estimable'
            assert result['standard_error'] == 0.
            assert result['lower'] is None and result['upper'] is None
            assert result['critical_value'] is None
            unknown += 1
    assert unknown == 72 == output['families']['supporting']['not_estimable_count']
    assert output['families']['supporting']['structural_zero_count'] == 0

    report = {
        'status': 'passed', 'scope': 'Independent primary inference and declared supporting zero-variance audit.',
        'raw_main_rows': len(raw), 'primary_graph_blocks': n,
        'actor_draws_averaged_within_each_block': 2,
        'primary_weighted_contrasts_checked': p,
        'maximum_primary_estimate_difference': float(mean_error),
        'maximum_primary_standard_error_difference': float(se_error),
        'bootstrap_replicates_independently_recomputed': replicates,
        'bootstrap_method': 'Naive direct resampled complete-block means with original standard errors; higher 95th percentile.',
        'bootstrap_stream_key': seed,
        'independent_primary_critical_value': critical,
        'production_primary_critical_value': saved_critical,
        'maximum_primary_interval_endpoint_difference': float(interval_error),
        'endpoint_case_pairs_checked': len(pairs), 'classification_records_checked': len(saved_classes),
        'primary_classification_summary_verified': summaries,
        'supporting_contrasts_with_unregistered_zero_variance': unknown,
        'supporting_zero_variance_bounds_remain_null': True,
        'uncertainty_interpretation': output['interpretation'],
        'coverage_scope': output['coverage_scope'],
        'production_analysis_source_sha256': output['provenance']['analysis_source_sha256'],
        'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }
    (ROOT/'analysis/inference_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
