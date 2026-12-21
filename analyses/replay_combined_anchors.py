"""Deterministic agent-level replay of the combined pathway at the Table 4 mixing anchors.

Replays the main M1 sample (DataFactory('main') + execute(..., keep_nodes=True)) for
(D=0, neither) versus (D=1, both) at beta_N=2.5, q=0.8, mu in {0.02, 0.15, 0.50}:
3 anchors x 30 blocks x 2 draws = 180 pairs = 360 executions. Every replayed execution is
reconciled to results.jsonl. The study code under work/ is imported read-only (no bytecode written).

Run (inside replication/):
  .venv-core/bin/python -B analyses/replay_combined_anchors.py
"""
import sys
sys.dont_write_bytecode = True
import time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from analysis_common import *

sys.path.insert(0, str(STUDY))
import design as study_design          # noqa: E402  frozen study code, read-only
import model as study_model            # noqa: E402
import runner as study_runner          # noqa: E402

ANCHORS = (0.02, 0.15, 0.5)
Q, BETA = 0.8, 2.5
NBLOCKS, NDRAWS = 30, 2
RECON_METRICS = ('mean_belief', 'share_rate', 'exposure_rate', 'group0_mean_belief', 'group1_mean_belief',
                 'group0_share_rate', 'group1_share_rate', 'low_belief_rate', 'mean_belief_change')
AGENT_TOL = 1e-14
RECON_TOL = 1e-12
sig = study_model.logistic


def find_scenario(design, mu, threat, mode):
    hits = [s for s in design.scenarios if s.module == 'M1' and s.mu == mu and s.q == Q and s.beta_N == BETA
            and s.threat == threat and s.mode == mode]
    assert len(hits) == 1
    return hits[0]


def decompose_pair(pop, sL, sH, rL, rH):
    """Exact agent-level decomposition of the nonseed mean belief difference b_H - b_L."""
    n = len(pop.prior)
    half = n // 2
    seed = np.zeros(n, bool)
    seed[pop.seeds] = True
    ns = ~seed
    idx = np.arange(n)
    comm = {'A': ns & (idx < half), 'B': ns & (idx >= half)}
    pL, pH = study_runner.parameters(sL), study_runner.parameters(sH)
    xL = study_model._base_scores(pop, sL.threat, sL.q, sL.evidence, sL.mode, pL)[0]
    xH = study_model._base_scores(pop, sH.threat, sH.q, sH.evidence, sH.mode, pH)[0]
    beta_L, beta_H = pL.norm_weight, pH.norm_weight
    assert beta_L == beta_H == BETA
    fL, fH = rL['fractions'], rH['fractions']
    EL, EH = rL['exposed'], rH['exposed']
    bL, bH = rL['belief'], rH['belief']
    prior = pop.prior
    # reconstruction of stored beliefs from (x, f): exposed -> sigma(x + beta f), else prior
    recL = np.where(EL, sig(xL + BETA * fL), prior)
    recH = np.where(EH, sig(xH + BETA * fH), prior)
    rec_err = float(max(np.max(np.abs(recL[ns] - bL[ns])), np.max(np.abs(recH[ns] - bH[ns]))))
    unexposed_err = float(max(np.max(np.abs(bL[ns & ~EL] - prior[ns & ~EL]), initial=0.0),
                              np.max(np.abs(bH[ns & ~EH] - prior[ns & ~EH]), initial=0.0)))
    common = ns & EL & EH
    gained = ns & EH & ~EL
    lost = ns & EL & ~EH
    neither = ns & ~EL & ~EH
    assert common.sum() + gained.sum() + lost.sum() + neither.sum() == ns.sum()
    diff = np.zeros(n)
    diff[ns] = bH[ns] - bL[ns]
    # per-agent terms (zero outside their class)
    cue_first = np.zeros(n); relay_first_relay = np.zeros(n)
    relay_cf = np.zeros(n); cue_rf = np.zeros(n)
    c = common
    cue_first[c] = sig(xH[c] + BETA * fL[c]) - sig(xL[c] + BETA * fL[c])
    relay_cf[c] = sig(xH[c] + BETA * fH[c]) - sig(xH[c] + BETA * fL[c])
    relay_first_relay[c] = sig(xL[c] + BETA * fH[c]) - sig(xL[c] + BETA * fL[c])
    cue_rf[c] = sig(xH[c] + BETA * fH[c]) - sig(xL[c] + BETA * fH[c])
    cue_sym = 0.5 * (cue_first + cue_rf)
    relay_sym = 0.5 * (relay_cf + relay_first_relay)
    # per-agent exactness checks
    tele_cf = float(np.max(np.abs((cue_first + relay_cf - diff)[c]), initial=0.0))
    tele_rf = float(np.max(np.abs((cue_rf + relay_first_relay - diff)[c]), initial=0.0))
    tele_sym = float(np.max(np.abs((cue_sym + relay_sym - diff)[c]), initial=0.0))
    gain_term = np.zeros(n); gain_term[gained] = bH[gained] - prior[gained]
    lost_term = np.zeros(n); lost_term[lost] = bH[lost] - bL[lost]          # = prior - b_L
    terms = {'cue_first_cue': cue_first, 'cue_first_relay': relay_cf,
             'relay_first_relay': relay_first_relay, 'relay_first_cue': cue_rf,
             'symmetric_cue': cue_sym, 'symmetric_relay': relay_sym,
             'gained_exposure': gain_term, 'lost_exposure': lost_term}
    N = int(ns.sum())
    out = {'checks': {'belief_reconstruction_max_abs_error': rec_err, 'unexposed_belief_equals_prior_max_abs_error': unexposed_err,
                      'cue_plus_relay_vs_agent_diff_cue_first': tele_cf, 'cue_plus_relay_vs_agent_diff_relay_first': tele_rf,
                      'cue_plus_relay_vs_agent_diff_symmetric': tele_sym},
           'counts': {'nonseeds': N, 'common': int(common.sum()), 'gained': int(gained.sum()), 'lost': int(lost.sum()), 'neither': int(neither.sum())}}
    total = float(diff[ns].mean())
    out['delta_B_total'] = total
    out['overall'] = {k: float(v[ns].sum() / N) for k, v in terms.items()}
    out['overall_sum_checks'] = {
        'cue_first_total': out['overall']['cue_first_cue'] + out['overall']['cue_first_relay'] + out['overall']['gained_exposure'] + out['overall']['lost_exposure'] - total,
        'relay_first_total': out['overall']['relay_first_cue'] + out['overall']['relay_first_relay'] + out['overall']['gained_exposure'] + out['overall']['lost_exposure'] - total,
        'symmetric_total': out['overall']['symmetric_cue'] + out['overall']['symmetric_relay'] + out['overall']['gained_exposure'] + out['overall']['lost_exposure'] - total}
    out['communities'] = {}
    for name, mask in comm.items():
        Nc = int(mask.sum())
        e = {'nonseeds': Nc,
             'exposure_fraction_D0': float(EL[mask].mean()), 'exposure_fraction_D1': float(EH[mask].mean()),
             'common_exposure_fraction': float((common & mask).sum() / Nc),
             'gained_exposure_fraction': float((gained & mask).sum() / Nc), 'lost_exposure_fraction': float((lost & mask).sum() / Nc),
             'neither_exposed_fraction': float((neither & mask).sum() / Nc),
             'prior_mean_belief': float(prior[mask].mean()), 'D0_mean_belief': float(bL[mask].mean()), 'D1_mean_belief': float(bH[mask].mean()),
             'delta_B_community': float(diff[mask].mean()),
             'contribution_to_overall_delta_B': float(diff[mask].sum() / N),
             'terms_per_community_nonseed': {k: float(v[mask].sum() / Nc) for k, v in terms.items()},
             'terms_contribution_to_overall': {k: float(v[mask].sum() / N) for k, v in terms.items()}}
        out['communities'][name] = e
    out['community_contribution_sum_error'] = float(sum(out['communities'][k]['contribution_to_overall_delta_B'] for k in 'AB') - total)
    out['overall_levels'] = {'prior_mean_belief': float(prior[ns].mean()), 'D0_mean_belief': float(bL[ns].mean()), 'D1_mean_belief': float(bH[ns].mean()),
                             'exposure_fraction_D0': float(EL[ns].mean()), 'exposure_fraction_D1': float(EH[ns].mean()),
                             'common_exposure_fraction': float(common.sum() / N), 'gained_exposure_fraction': float(gained.sum() / N),
                             'lost_exposure_fraction': float(lost.sum() / N)}
    # replay-derived metrics (recomputed from arrays) for reconciliation
    out['recomputed_metrics'] = {
        'D0': {'mean_belief': float(bL[ns].mean()), 'exposure_rate': float(EL[ns].mean()), 'share_rate': float(rL['shared'][ns].mean())},
        'D1': {'mean_belief': float(bH[ns].mean()), 'exposure_rate': float(EH[ns].mean()), 'share_rate': float(rH['shared'][ns].mean())}}
    return out


def flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(flatten(v, key + '.'))
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


def aggregate(pairs):
    """Mean over 30 blocks (each block = mean of its two draws) and block SE of every scalar."""
    keys = [k for k in flatten(pairs[0][2]) if not k.startswith('checks.') and not k.startswith('recomputed_metrics')
            and not k.startswith('overall_sum_checks') and k != 'community_contribution_sum_error']
    agg = {}
    flats = {(g, d): flatten(p) for g, d, p in pairs}
    for k in keys:
        blk = np.array([np.mean([flats[(g, d)][k] for d in range(NDRAWS)]) for g in range(NBLOCKS)])
        agg[k] = {'mean': float(blk.mean()), 'block_se': float(blk.std(ddof=1) / np.sqrt(NBLOCKS))}
    return agg


def main():
    t0 = time.time()
    plan = load_json(EXECUTION_PLAN)
    reg = load_json(ANALYSIS_RESULTS)
    frozen = reg['provenance']['simulation_source_hashes']
    src_hash = {n: sha256_file(STUDY / n) for n in ('design.py', 'model.py', 'networks.py', 'population.py', 'runner.py')}
    assert all(src_hash[n] == frozen[n] for n in src_hash), 'frozen study sources changed'
    code = [Path(__file__), PB / 'analysis_common.py', *[STUDY / n for n in src_hash]]
    prov = provenance([ANALYSIS_RESULTS, EXECUTION_PLAN, MAIN_RESULTS], code)
    prov['frozen_source_hashes_match_analysis_results_provenance'] = True
    ids = {(s['module'], s['mu'], s['q'], s['beta_N'], s['threat'], s['mode']): s['id'] for s in plan['scenarios'] if s['module'] == 'M1'}
    rows = load_rows(modules={'M1'})
    design = study_design.Design()
    factory = study_runner.DataFactory('main')
    stored = {(c['condition']['mu'], c['metric']): c for c in reg['contrasts'] if c['family'] == 'primary' and c['kind'] == 'endpoint_threat_effect'
              and c['condition']['q'] == Q and c['condition']['beta_N'] == BETA and c['condition']['mode'] == 'both'}
    result = {'provenance': prov, 'definitions': {
        'replay': 'Original M1 sample, DataFactory("main"), execute(..., keep_nodes=True); pairs (D=0, neither) vs (D=1, both); q=0.8, beta_N=2.5.',
        'nonseed_terms': 'Nonseeds partition into common (exposed in both), gained (exposed only at D=1), lost (exposed only at D=0), neither. '
                         'Unexposed beliefs equal priors. Delta B = (1/N_nonseed) sum_i (b_H,i - b_L,i) = common + gained + lost.',
        'common_split': 'b = sigma(x + beta_N f); x_L, x_H = base logit scores at D=0/D=1, f_L, f_H = final relay fractions. '
                        'Cue-first: cue = s(xH+bfL)-s(xL+bfL), relay = s(xH+bfH)-s(xH+bfL). Relay-first: relay = s(xL+bfH)-s(xL+bfL), cue = s(xH+bfH)-s(xL+bfH). '
                        'Symmetric = average of the two orderings.',
        'normalisation': 'overall.* terms are sums over nonseeds divided by total nonseeds (sum to Delta B); terms_per_community_nonseed divide by that community\'s nonseeds; '
                         'terms_contribution_to_overall divide by total nonseeds. Community A = group0 (first n/2 labels), B = group1.',
        'aggregation': 'Mean over 30 graph-label blocks of the two-draw block mean; block SE = SD(ddof=1)/sqrt(30). Descriptive; no bands.',
        'scope': 'Model-internal accounting identity at the anchors; not an empirical or causal-mechanism claim.'}, 'anchors': []}
    maxima = {k: 0.0 for k in ('recon_' + m for m in RECON_METRICS)}
    chk = {k: 0.0 for k in ('belief_reconstruction_max_abs_error', 'unexposed_belief_equals_prior_max_abs_error',
                            'cue_plus_relay_vs_agent_diff_cue_first', 'cue_plus_relay_vs_agent_diff_relay_first',
                            'cue_plus_relay_vs_agent_diff_symmetric')}
    sumchk = {'cue_first_total': 0.0, 'relay_first_total': 0.0, 'symmetric_total': 0.0, 'community_contribution_sum_error': 0.0}
    recomputed_err = 0.0
    n_exec = 0
    for mu in ANCHORS:
        sL = find_scenario(design, mu, 0.0, 'neither')
        sH = find_scenario(design, mu, 1.0, 'both')
        assert sL.id == ids[('M1', mu, Q, BETA, 0.0, 'neither')] and sH.id == ids[('M1', mu, Q, BETA, 1.0, 'both')]
        pairs = []
        for g in range(NBLOCKS):
            for d in range(NDRAWS):
                rL = study_runner.execute(sL, factory, g, d, keep_nodes=True)
                rH = study_runner.execute(sH, factory, g, d, keep_nodes=True)
                n_exec += 2
                for s, r in ((sL, rL), (sH, rH)):
                    for m in RECON_METRICS:
                        maxima['recon_' + m] = max(maxima['recon_' + m], abs(r[m] - rows[(s.id, g, d)][m]))
                pop = factory.population(sL, g, d)
                assert pop is factory.population(sH, g, d)
                p = decompose_pair(pop, sL, sH, rL, rH)
                for k in chk:
                    chk[k] = max(chk[k], p['checks'][k])
                for k in ('cue_first_total', 'relay_first_total', 'symmetric_total'):
                    sumchk[k] = max(sumchk[k], abs(p['overall_sum_checks'][k]))
                sumchk['community_contribution_sum_error'] = max(sumchk['community_contribution_sum_error'], abs(p['community_contribution_sum_error']))
                for lab, s in (('D0', sL), ('D1', sH)):
                    for m in ('mean_belief', 'exposure_rate', 'share_rate'):
                        recomputed_err = max(recomputed_err, abs(p['recomputed_metrics'][lab][m] - rows[(s.id, g, d)][m]))
                # replayed total vs stored mean_belief difference
                stored_diff = rows[(sH.id, g, d)]['mean_belief'] - rows[(sL.id, g, d)]['mean_belief']
                p['stored_delta_B_error'] = abs(p['delta_B_total'] - stored_diff)
                pairs.append((g, d, p))
        agg = aggregate(pairs)
        stored_B = stored[(mu, 'mean_belief')]
        ent = {'anchor': {'mu': mu, 'q': Q, 'beta_N': BETA, 'D0': 'neither', 'D1': 'both'},
               'scenario_ids': {'D0': sL.id, 'D1': sH.id}, 'pairs': len(pairs),
               'stored_primary_delta_B_estimate': stored_B['estimate'],
               'replay_delta_B_mean': agg['delta_B_total']['mean'],
               'replay_minus_stored_delta_B': agg['delta_B_total']['mean'] - stored_B['estimate'],
               'max_pair_stored_delta_B_error': max(p['stored_delta_B_error'] for _, _, p in pairs),
               'aggregate': agg,
               'pair_records': [{'graph_id': g, 'draw': d, 'counts': p['counts'], 'delta_B_total': p['delta_B_total'],
                                 'overall': p['overall'], 'communities': {k: {kk: vv for kk, vv in c.items() if not isinstance(vv, dict)}
                                                                          for k, c in p['communities'].items()}} for g, d, p in pairs]}
        assert abs(ent['replay_minus_stored_delta_B']) < RECON_TOL
        result['anchors'].append(ent)
    result['reconciliation'] = {'executions_replayed': n_exec, 'pairs': n_exec // 2,
                                'max_abs_error_vs_results_jsonl': {k: v for k, v in maxima.items()},
                                'max_abs_error_recomputed_from_arrays_vs_results_jsonl': recomputed_err,
                                'tolerance': RECON_TOL}
    result['exactness_checks'] = {**chk, **{'overall_sum_' + k: v for k, v in sumchk.items()}, 'agent_tolerance': AGENT_TOL}
    assert n_exec == 360
    assert max(maxima.values()) < RECON_TOL and recomputed_err < RECON_TOL
    assert chk['cue_plus_relay_vs_agent_diff_cue_first'] < AGENT_TOL and chk['cue_plus_relay_vs_agent_diff_relay_first'] < AGENT_TOL
    assert chk['cue_plus_relay_vs_agent_diff_symmetric'] < AGENT_TOL
    write_json(RESULTS_DIR / 'combined_pathway_replay.json', result)
    print(f'done in {time.time() - t0:.1f}s; executions {n_exec}')
    print(result['reconciliation'])
    print(result['exactness_checks'])
    for e in result['anchors']:
        a = e['aggregate']
        print(e['anchor']['mu'], 'dB', round(e['replay_delta_B_mean'], 6),
              {k: round(a['overall.' + k]['mean'], 6) for k in ('symmetric_cue', 'symmetric_relay', 'gained_exposure', 'lost_exposure',
                                                              'cue_first_cue', 'cue_first_relay', 'relay_first_cue', 'relay_first_relay')})


if __name__ == '__main__':
    main()
