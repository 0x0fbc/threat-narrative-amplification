"""Joint coefficient sensitivity module:
  Part 1 (Inferential): 30-block nested factorial over (beta_N, alpha_N, alpha_D) at
      (mu, q) in {0.02, 0.50} x {0.2, 0.8}, modes in {direct, both}, on the exact 30 M1 blocks
      (768 contrasts; 5,000-resample studentized simultaneous 95% bands + nominal Bonferroni-t).
      Verifies exact <= 1e-15 replay agreement on all nested M1, M2, and M4 cells.
  Part 2 (Descriptive screen): Stratified Latin Hypercube Sampling over the full active coefficient
      vector (2 independent replicates x 128 vectors in the main 10D box at e=0, chi=0, plus a
      64-vector 13D companion screen varying e in [-1, 1] with beta_E active and non-canceling
      skepticism chi in [0, 0.8]), evaluated at (mu, q) in {(0.15, 0.8), (0.15, 0.2)} on 10 paired
      M1 graph blocks x 2 draws.

All runs stay strictly read-only with respect to work/. Supports multiprocessing up to --workers
(capped at 8 for desktop E-core compliance).
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
from fractions import Fraction
import json
import math
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'band_calibration'))
import analysis_common as ac
import bands

sys.path.insert(0, str(ac.STUDY))
import model
import runner
import design as design_mod

REV_SPEC = HERE / 'revision_specification.json'
OUT_FACT_JSON = ac.RESULTS_DIR / 'revision_joint_factorial_30blk.json'
OUT_FACT_CSV = ac.RESULTS_DIR / 'revision_joint_factorial_384_contexts.csv'
OUT_LHS_JSON = ac.RESULTS_DIR / 'revision_joint_lhs_screen.json'
OUT_LHS_CSV = ac.RESULTS_DIR / 'revision_joint_lhs_draws.csv'


def rev_provenance(inputs, code, scope):
    return {
        'specification': ac.rel(REV_SPEC),
        'specification_sha256': ac.sha256_file(REV_SPEC),
        'input_sha256': {ac.rel(p): ac.sha256_file(p) for p in inputs},
        'code_sha256': {ac.rel(p): ac.sha256_file(p) for p in code},
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scope': scope,
    }


def _eval_factorial_block(args):
    """Evaluate all 64 baselines + 384 active scenarios on one graph_id (2 draws) -> block-mean dict."""
    gid, mu_list, q_list, beta_list, alpha_n_list, alpha_d_list, modes = args
    factory = runner.DataFactory('main')
    # Cache graphs for the requested mu values and populations for draws 0, 1
    graphs = {}
    pops = {}
    for mu in mu_list:
        s_tmp = design_mod.Scenario('tmp', 'M1', mu, 0.2, 0.0, 0.0, 'neither')
        graphs[mu] = factory.graph(s_tmp, gid)
    for draw in (0, 1):
        s_tmp = design_mod.Scenario('tmp', 'M1', 0.02, 0.2, 0.0, 0.0, 'neither')
        pops[draw] = factory.population(s_tmp, gid, draw)

    # 1. Baselines (D=0, mode='neither'): depend only on (mu, q, beta_N, alpha_N)
    base_metrics = {}
    for mu in mu_list:
        G = graphs[mu]
        for q in q_list:
            for beta_N in beta_list:
                for alpha_N in alpha_n_list:
                    p = model.Parameters(norm_weight=beta_N, expressive_norm=alpha_N)
                    r0 = model.simulate(G, pops[0], threat=0.0, credibility=q, evidence=0.0, mode='neither', p=p)
                    r1 = model.simulate(G, pops[1], threat=0.0, credibility=q, evidence=0.0, mode='neither', p=p)
                    base_metrics[(mu, q, beta_N, alpha_N)] = (
                        (r0['share_rate'], r0['mean_belief'], r0['exposure_rate']),
                        (r1['share_rate'], r1['mean_belief'], r1['exposure_rate']),
                    )

    # 2. Active scenarios (D=1): depend on (mu, q, beta_N, alpha_N, alpha_D, mode)
    # Return block-averaged differences (Delta R, Delta B) plus raw baseline & draw-level metrics for nested replay check
    diffs = {}
    raw_nested = {}
    for mu in mu_list:
        G = graphs[mu]
        for q in q_list:
            for beta_N in beta_list:
                for alpha_N in alpha_n_list:
                    b0, b1 = base_metrics[(mu, q, beta_N, alpha_N)]
                    if (alpha_N == 1.5) or (beta_N == 1.0 and alpha_N == 3.0 and gid < 20):
                        raw_nested[('base', mu, q, beta_N, alpha_N, 0.0, 'neither')] = (b0[:2], b1[:2])
                    for alpha_D in alpha_d_list:
                        p = model.Parameters(norm_weight=beta_N, expressive_norm=alpha_N, direct_threat=alpha_D)
                        for mode in modes:
                            a0 = model.simulate(G, pops[0], threat=1.0, credibility=q, evidence=0.0, mode=mode, p=p)
                            a1 = model.simulate(G, pops[1], threat=1.0, credibility=q, evidence=0.0, mode=mode, p=p)
                            dR = 0.5 * ((a0['share_rate'] - b0[0]) + (a1['share_rate'] - b1[0]))
                            dB = 0.5 * ((a0['mean_belief'] - b0[1]) + (a1['mean_belief'] - b1[1]))
                            diffs[(mu, q, beta_N, alpha_N, alpha_D, mode)] = (dR, dB)
                            if (alpha_N == 1.5) or (beta_N == 1.0 and alpha_N == 3.0 and alpha_D == 1.0 and gid < 20):
                                raw_nested[('act', mu, q, beta_N, alpha_N, alpha_D, mode)] = (
                                    (a0['share_rate'], a0['mean_belief']),
                                    (a1['share_rate'], a1['mean_belief']),
                                )
    base_R_mean = {k: 0.5 * (v[0][0] + v[1][0]) for k, v in base_metrics.items()}
    base_B_mean = {k: 0.5 * (v[0][1] + v[1][1]) for k, v in base_metrics.items()}
    return gid, diffs, base_R_mean, base_B_mean, raw_nested


def _eval_lhs_batch(args):
    """Evaluate a batch of LHS parameter vectors across anchors, 10 blocks x 2 draws, D=0 + direct + both."""
    batch_items, anchors, n_blocks = args
    factory = runner.DataFactory('main')
    graphs = {}
    pops = {}
    for mu, _ in anchors:
        if mu not in graphs:
            s_tmp = design_mod.Scenario('tmp', 'M1', mu, 0.2, 0.0, 0.0, 'neither')
            graphs[mu] = [factory.graph(s_tmp, gid) for gid in range(n_blocks)]
    for gid in range(n_blocks):
        s_tmp = design_mod.Scenario('tmp', 'M1', 0.15, 0.2, 0.0, 0.0, 'neither')
        pops[(gid, 0)] = factory.population(s_tmp, gid, 0)
        pops[(gid, 1)] = factory.population(s_tmp, gid, 1)

    results = []
    for draw_meta, p_dict, evidence in batch_items:
        p = model.Parameters(**p_dict)
        rec = {**draw_meta, 'evidence': evidence, 'params': p_dict, 'anchors': {}}
        for mu, q in anchors:
            bR_vals, bB_vals = [], []
            dR_dir, dB_dir = [], []
            dR_both, dB_both = [], []
            b_cnt_sum = 0
            d_cnt_diff = 0
            h_cnt_diff = 0
            n0_total = 0
            for gid in range(n_blocks):
                G = graphs[mu][gid]
                n0_0 = len(pops[(gid, 0)].prior) - len(pops[(gid, 0)].seeds)
                n0_1 = len(pops[(gid, 1)].prior) - len(pops[(gid, 1)].seeds)
                b0 = model.simulate(G, pops[(gid, 0)], threat=0.0, credibility=q, evidence=evidence, mode='neither', p=p)
                b1 = model.simulate(G, pops[(gid, 1)], threat=0.0, credibility=q, evidence=evidence, mode='neither', p=p)
                d0 = model.simulate(G, pops[(gid, 0)], threat=1.0, credibility=q, evidence=evidence, mode='direct', p=p)
                d1 = model.simulate(G, pops[(gid, 1)], threat=1.0, credibility=q, evidence=evidence, mode='direct', p=p)
                h0 = model.simulate(G, pops[(gid, 0)], threat=1.0, credibility=q, evidence=evidence, mode='both', p=p)
                h1 = model.simulate(G, pops[(gid, 1)], threat=1.0, credibility=q, evidence=evidence, mode='both', p=p)
                # Exact integer nonseed amplifier counts (avoids floating-point drift at exact 0.02 boundary!)
                bc0, bc1 = int(round(b0['share_rate'] * n0_0)), int(round(b1['share_rate'] * n0_1))
                dc0, dc1 = int(round(d0['share_rate'] * n0_0)), int(round(d1['share_rate'] * n0_1))
                hc0, hc1 = int(round(h0['share_rate'] * n0_0)), int(round(h1['share_rate'] * n0_1))
                b_cnt_sum += bc0 + bc1
                d_cnt_diff += (dc0 - bc0) + (dc1 - bc1)
                h_cnt_diff += (hc0 - bc0) + (hc1 - bc1)
                n0_total += n0_0 + n0_1
                bR_vals.append(0.5 * (b0['share_rate'] + b1['share_rate']))
                bB_vals.append(0.5 * (b0['mean_belief'] + b1['mean_belief']))
                dR_dir.append(0.5 * ((d0['share_rate'] - b0['share_rate']) + (d1['share_rate'] - b1['share_rate'])))
                dB_dir.append(0.5 * ((d0['mean_belief'] - b0['mean_belief']) + (d1['mean_belief'] - b1['mean_belief'])))
                dR_both.append(0.5 * ((h0['share_rate'] - b0['share_rate']) + (h1['share_rate'] - b1['share_rate'])))
                dB_both.append(0.5 * ((h0['mean_belief'] - b0['mean_belief']) + (h1['mean_belief'] - b1['mean_belief'])))
            akey = f'mu={mu:g}|q={q:g}'
            rec['anchors'][akey] = {
                'n0_total': int(n0_total),
                'baseline_amp_count': int(b_cnt_sum),
                'direct_amp_diff_count': int(d_cnt_diff),
                'both_amp_diff_count': int(h_cnt_diff),
                'baseline_R': float(b_cnt_sum / n0_total),
                'baseline_B': float(np.mean(bB_vals)),
                'direct_dR': float(d_cnt_diff / n0_total),
                'direct_dB': float(np.mean(dB_dir)),
                'both_dR': float(h_cnt_diff / n0_total),
                'both_dB': float(np.mean(dB_both)),
            }
        results.append(rec)
    return results


def sample_lhs(n_samples, spec_box, seed):
    """Stratified Latin Hypercube Sampling over declared log_uniform and uniform fields."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    log_u = spec_box.get('log_uniform', {})
    lin_u = spec_box.get('uniform', {})
    fixed = spec_box.get('fixed', {})
    cols = []
    names = []
    for k, (lo, hi) in log_u.items():
        perm = rng.permutation(n_samples)
        u = (perm + rng.random(n_samples)) / n_samples
        vals = np.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        cols.append(vals)
        names.append(k)
    for k, (lo, hi) in lin_u.items():
        perm = rng.permutation(n_samples)
        u = (perm + rng.random(n_samples)) / n_samples
        vals = lo + u * (hi - lo)
        cols.append(vals)
        names.append(k)
    draws = []
    for i in range(n_samples):
        row = dict(fixed)
        for j, nm in enumerate(names):
            row[nm] = float(cols[j][i])
        evidence = float(row.pop('evidence', 0.0))
        # Ensure all 12 Parameters fields exist
        p_dict = {
            'evidence_weight': float(row.get('evidence_weight', 1.0)),
            'credibility_weight': float(row.get('credibility_weight', 1.0)),
            'identity_weight': float(row.get('identity_weight', 0.8)),
            'norm_weight': float(row.get('norm_weight', 2.5)),
            'attenuation': float(row.get('attenuation', 1.0)),
            'identity_threat': float(row.get('identity_threat', 1.0)),
            'share_intercept': float(row.get('share_intercept', -1.8)),
            'belief_share': float(row.get('belief_share', 1.0)),
            'direct_threat': float(row.get('direct_threat', 1.0)),
            'expressive_identity': float(row.get('expressive_identity', 0.4)),
            'expressive_norm': float(row.get('expressive_norm', 1.5)),
            'skepticism': float(row.get('skepticism', 0.0)),
        }
        draws.append((p_dict, evidence))
    return draws


def spearman_corr(x, y):
    """Pure-NumPy Spearman rank correlation (average ties)."""
    def rankdata(a):
        a = np.asarray(a, dtype=float)
        order = np.argsort(a, kind='mergesort')
        ranks = np.empty_like(a)
        s = a[order]
        i = 0
        n = len(s)
        while i < n:
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            ranks[order[i:j + 1]] = avg
            i = j + 1
        return ranks

    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def verify_nested_replay(raw_by_gid):
    """Assert exact <= 1e-15 agreement with archived work/study_v2/main/results.jsonl for nested M1/M2/M4 cells."""
    _, scen_table = ac.scenario_table()
    # Build expected map of (scenario_id, gid, draw) -> our key
    target_sids = {}
    for mu in (0.02, 0.5):
        for q in (0.2, 0.8):
            for beta_N in (0.0, 0.5, 1.0, 2.5):
                # M1 baseline (alpha_N=1.5)
                s = scen_table[('M1', mu, q, beta_N, 0.0, 'neither', 'default')]
                target_sids[s['id']] = ('base', mu, q, beta_N, 1.5, 0.0, 'neither', 30)
                for mode in ('direct', 'both'):
                    # M1 active (alpha_N=1.5, alpha_D=1.0)
                    s = scen_table[('M1', mu, q, beta_N, 1.0, mode, 'default')]
                    target_sids[s['id']] = ('act', mu, q, beta_N, 1.5, 1.0, mode, 30)
                    # M2 active (alpha_N=1.5, alpha_D in {0.5, 2.0})
                    for alpha_D, st in ((0.5, 'alphaD_0.5'), (2.0, 'alphaD_2')):
                        s = scen_table[('M2', mu, q, beta_N, 1.0, mode, st)]
                        target_sids[s['id']] = ('act', mu, q, beta_N, 1.5, alpha_D, mode, 30)
            # M4 at beta_N=1.0, alpha_N=3.0 (w=4, blocks 0..19)
            s = scen_table[('M4', mu, q, 1.0, 0.0, 'neither', 'w4_beta_1')]
            target_sids[s['id']] = ('base', mu, q, 1.0, 3.0, 0.0, 'neither', 20)
            for mode in ('direct', 'both'):
                s = scen_table[('M4', mu, q, 1.0, 1.0, mode, 'w4_beta_1')]
                target_sids[s['id']] = ('act', mu, q, 1.0, 3.0, 1.0, mode, 20)

    max_R_diff = 0.0
    max_B_diff = 0.0
    checked = 0
    with open(ac.MAIN_RESULTS, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            sid = r['scenario_id']
            if sid not in target_sids:
                continue
            kind, mu, q, beta_N, alpha_N, alpha_D, mode, max_g = target_sids[sid]
            gid = int(r['graph_id'])
            draw = int(r['draw'])
            if gid >= max_g:
                continue
            our_R, our_B = raw_by_gid[gid][(kind, mu, q, beta_N, alpha_N, alpha_D, mode)][draw]
            max_R_diff = max(max_R_diff, abs(our_R - float(r['metrics']['share_rate'])))
            max_B_diff = max(max_B_diff, abs(our_B - float(r['metrics']['mean_belief'])))
            checked += 1

    # Expected: 16 M1 base*60 + 32 M1 act*60 + 64 M2 act*60 + 4 M4 base*40 + 8 M4 act*40 = 6720 + 480 = 7200 runs
    assert checked == 7200, checked
    assert max_R_diff <= 1e-15 and max_B_diff <= 1e-15, (max_R_diff, max_B_diff)
    return {
        'nested_runs_checked': checked,
        'nested_scenarios_checked': len(target_sids),
        'max_abs_share_rate_diff': max_R_diff,
        'max_abs_mean_belief_diff': max_B_diff,
    }


def run_part1(spec, workers):
    t0 = time.perf_counter()
    p1 = spec['workstreams']['B_joint_coefficient_sensitivity']['part1_factorial']
    mu_list = tuple(p1['mu_anchors'])
    q_list = tuple(p1['q_anchors'])
    beta_list = tuple(p1['beta_N'])
    alpha_n_list = tuple(p1['alpha_N'])
    alpha_d_list = tuple(p1['alpha_D'])
    modes = tuple(p1['modes'])
    n_blocks = int(p1['blocks'])
    ib_lo, ib_hi = p1['interior_baseline_bounds']

    tasks = [(gid, mu_list, q_list, beta_list, alpha_n_list, alpha_d_list, modes) for gid in range(n_blocks)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        block_outs = list(ex.map(_eval_factorial_block, tasks))
    block_outs.sort(key=lambda x: x[0])

    # Verify nested M1/M2/M4 exact replay
    raw_by_gid = {gid: raw for gid, _, _, _, raw in block_outs}
    replay_check = verify_nested_replay(raw_by_gid)

    # Assemble 30 x 768 block matrix
    ctx_keys = []
    for mode in modes:
        for alpha_D in alpha_d_list:
            for beta_N in beta_list:
                for alpha_N in alpha_n_list:
                    for q in q_list:
                        for mu in mu_list:
                            ctx_keys.append((mu, q, beta_N, alpha_N, alpha_D, mode))
    assert len(ctx_keys) == 384
    X = np.empty((n_blocks, 768), dtype=float)
    for gid, diffs, _, _, _ in block_outs:
        for j, k in enumerate(ctx_keys):
            dR, dB = diffs[k]
            X[gid, 2 * j] = dR
            X[gid, 2 * j + 1] = dB

    # Compute baseline R0 summary per (mu, q, beta_N, alpha_N)
    base_R0 = {}
    base_B0 = {}
    for mu in mu_list:
        for q in q_list:
            for beta_N in beta_list:
                for alpha_N in alpha_n_list:
                    k = (mu, q, beta_N, alpha_N)
                    base_R0[k] = float(np.mean([br[k] for _, _, br, _, _ in block_outs]))
                    base_B0[k] = float(np.mean([bb[k] for _, _, _, bb, _ in block_outs]))

    # Simultaneous bands: 5,000-resample studentized + fixed-SE + nominal Bonferroni-t
    res = bands.max_deviation_bands(X, seed=p1['bootstrap_seed'],
                                    replicates=int(p1['bootstrap_replicates']), coverage=0.95)
    assert res['studentized']['finite'] and res['fixed_SE']['finite']
    bonf_mult = float(ac.bonferroni_t(0.05, 768, n_blocks - 1))
    est = res['estimate']
    se = res['standard_error']
    bonf_lo = est - bonf_mult * se
    bonf_hi = est + bonf_mult * se

    # Check exact probability of infinite studentized max using extract_saved_summaries helper
    sys.path.insert(0, str(HERE))
    import extract_saved_summaries as ess
    p_inf = ess.infinite_studentized_probability(X, res['valid'], est)

    # Build context rows and summaries
    contexts = []
    for j, (mu, q, beta_N, alpha_N, alpha_D, mode) in enumerate(ctx_keys):
        w = beta_N + alpha_N  # alpha_B = 1.0 in factorial
        r0 = base_R0[(mu, q, beta_N, alpha_N)]
        b0 = base_B0[(mu, q, beta_N, alpha_N)]
        interior = (ib_lo <= r0 <= ib_hi)
        iR, iB = 2 * j, 2 * j + 1
        rec = {
            'context_index': j,
            'mode': mode, 'mu': mu, 'q': q,
            'beta_N': beta_N, 'alpha_N': alpha_N, 'w': w, 'alpha_D': alpha_D,
            'baseline_R': r0, 'baseline_B': b0, 'baseline_interior': interior,
            'R_estimate': float(est[iR]), 'R_se': float(se[iR]),
            'B_estimate': float(est[iB]), 'B_se': float(se[iB]),
            'bands': {
                'studentized': {
                    'R': [float(res['studentized']['lower'][iR]), float(res['studentized']['upper'][iR])],
                    'B': [float(res['studentized']['lower'][iB]), float(res['studentized']['upper'][iB])],
                },
                'bonferroni_t': {
                    'R': [float(bonf_lo[iR]), float(bonf_hi[iR])],
                    'B': [float(bonf_lo[iB]), float(bonf_hi[iB])],
                },
                'fixed_SE': {
                    'R': [float(res['fixed_SE']['lower'][iR]), float(res['fixed_SE']['upper'][iR])],
                    'B': [float(res['fixed_SE']['lower'][iB]), float(res['fixed_SE']['upper'][iB])],
                },
            },
        }
        contexts.append(rec)

    def summarize_ctx(sub, method, m=0.02):
        n = len(sub)
        diss = [c for c in sub if c['bands'][method]['R'][0] > m and c['bands'][method]['B'][1] < m]
        dec = [c for c in sub if c['bands'][method]['R'][0] > m and c['bands'][method]['B'][1] < 0.0]
        eq_j = [c for c in sub if c['bands'][method]['R'][0] > m and c['bands'][method]['B'][0] >= -m and c['bands'][method]['B'][1] <= m]
        both_r = [c for c in sub if c['bands'][method]['R'][0] > m and c['bands'][method]['B'][0] > m]
        ro = [c for c in sub if c['bands'][method]['R'][1] <= m]
        unres = n - len(diss) - len(both_r) - len(ro)
        def rng_pp(items, key):
            if not items:
                return None
            es = [c[f'{key}_estimate'] * 100.0 for c in items]
            ls = [c['bands'][method][key][0] * 100.0 for c in items]
            hs = [c['bands'][method][key][1] * 100.0 for c in items]
            return {'median_pp': float(np.median(es)), 'est_range_pp': [float(min(es)), float(max(es))],
                    'band_envelope_pp': [float(min(ls)), float(max(hs))]}
        return {
            'tested': n,
            'interior_baseline_count': int(sum(1 for c in sub if c['baseline_interior'])),
            'dissociation': len(diss),
            'amp_and_belief_decrease': len(dec),
            'approx_equiv_joint': len(eq_j),
            'both_materially_rise': len(both_r),
            'amp_ruled_out': len(ro),
            'unresolved': unres,
            'dissociation_R': rng_pp(diss, 'R'),
            'dissociation_B': rng_pp(diss, 'B'),
            'decrease_R': rng_pp(dec, 'R'),
            'decrease_B': rng_pp(dec, 'B'),
        }

    # Verify Proposition 4 exact equality across iso-w cells with same (mu, q, alpha_D, mode, w)
    iso_w_groups = {}
    for c in contexts:
        iso_w_groups.setdefault((c['mu'], c['q'], c['alpha_D'], c['mode'], c['w']), []).append(c)
    max_iso_w_dR_diff = 0.0
    iso_w_pairs_checked = 0
    for grp in iso_w_groups.values():
        if len(grp) > 1:
            r_ref = grp[0]['R_estimate']
            for g in grp[1:]:
                max_iso_w_dR_diff = max(max_iso_w_dR_diff, abs(g['R_estimate'] - r_ref))
                iso_w_pairs_checked += 1
    assert max_iso_w_dR_diff <= 1e-15, max_iso_w_dR_diff

    summary_by_method = {}
    for method in ('studentized', 'bonferroni_t', 'fixed_SE'):
        sm = {'overall': summarize_ctx(contexts, method, 0.02), 'by_mode': {}, 'by_beta_alphaN': {}, 'by_alphaD': {}, 'by_w_beta': {}}
        for mode in modes:
            sub_m = [c for c in contexts if c['mode'] == mode]
            sm['by_mode'][mode] = summarize_ctx(sub_m, method, 0.02)
            sm['by_alphaD'][mode] = {f'{ad:g}': summarize_ctx([c for c in sub_m if c['alpha_D'] == ad], method, 0.02) for ad in alpha_d_list}
            sm['by_beta_alphaN'][mode] = {
                f'beta={b:g}|alphaN={an:g}': summarize_ctx([c for c in sub_m if c['beta_N'] == b and c['alpha_N'] == an], method, 0.02)
                for b in beta_list for an in alpha_n_list
            }
            w_vals = sorted({c['w'] for c in sub_m})
            sm['by_w_beta'][mode] = {
                f'w={w:g}|beta={b:g}': summarize_ctx([c for c in sub_m if c['w'] == w and c['beta_N'] == b], method, 0.02)
                for w in w_vals for b in beta_list if any(c['w'] == w and c['beta_N'] == b for c in sub_m)
            }
        summary_by_method[method] = sm

    # Baseline saturation / extinction summary across the 64 baseline cells
    bR_all = list(base_R0.values())
    baseline_diag = {
        'n_baseline_cells': len(bR_all),
        'interior_count': int(sum(1 for v in bR_all if ib_lo <= v <= ib_hi)),
        'extinct_lt_0.05_count': int(sum(1 for v in bR_all if v < ib_lo)),
        'saturated_gt_0.95_count': int(sum(1 for v in bR_all if v > ib_hi)),
        'baseline_R_min_med_max': [float(min(bR_all)), float(np.median(bR_all)), float(max(bR_all))],
        'by_w': {
            f'{w:g}': {
                'n': sum(1 for (_, _, b, an) in base_R0 if b + an == w),
                'R_min_max': [float(min(v for (_, _, b, an), v in base_R0.items() if b + an == w)),
                              float(max(v for (_, _, b, an), v in base_R0.items() if b + an == w))],
            }
            for w in sorted({b + an for b in beta_list for an in alpha_n_list})
        },
    }

    elapsed = time.perf_counter() - t0
    inputs = [ac.MAIN_RESULTS, ac.EXECUTION_PLAN]
    code = [Path(__file__).resolve(), HERE / 'analysis_common.py', HERE / 'band_calibration' / 'bands.py']
    payload = {
        'provenance': rev_provenance(inputs, code, 'inferential 30-block nested factorial (768 contrasts)'),
        'elapsed_seconds': elapsed,
        'physical_executions': (len(mu_list) * len(q_list) * len(beta_list) * len(alpha_n_list)
                                + len(ctx_keys)) * n_blocks * 2,
        'replay_verification_vs_archived_M1_M2_M4': replay_check,
        'iso_w_invariance_check': {'pairs_checked': iso_w_pairs_checked, 'max_abs_dR_diff': max_iso_w_dR_diff},
        'critical_values': {
            'studentized': float(res['studentized']['critical']),
            'bonferroni_t': bonf_mult,
            'fixed_SE': float(res['fixed_SE']['critical']),
            'exact_prob_studentized_max_infinite': p_inf,
        },
        'baseline_diagnostics': baseline_diag,
        'summary_m0.02': summary_by_method,
    }
    ac.write_json(OUT_FACT_JSON, payload)

    # Write flat CSV of all 384 contexts
    csv_rows = []
    for c in contexts:
        row = {
            'context_index': c['context_index'], 'mode': c['mode'], 'mu': c['mu'], 'q': c['q'],
            'beta_N': c['beta_N'], 'alpha_N': c['alpha_N'], 'w': c['w'], 'alpha_D': c['alpha_D'],
            'baseline_R': f"{c['baseline_R']:.12f}", 'baseline_B': f"{c['baseline_B']:.12f}",
            'baseline_interior': int(c['baseline_interior']),
            'R_estimate': f"{c['R_estimate']:.12f}", 'R_se': f"{c['R_se']:.12f}",
            'B_estimate': f"{c['B_estimate']:.12f}", 'B_se': f"{c['B_se']:.12f}",
        }
        for method, tag in (('studentized', 'stud'), ('bonferroni_t', 'bonf'), ('fixed_SE', 'fixed')):
            r_lo, r_hi = c['bands'][method]['R']
            b_lo, b_hi = c['bands'][method]['B']
            row[f'R_lo_{tag}'] = f'{r_lo:.12f}'
            row[f'R_hi_{tag}'] = f'{r_hi:.12f}'
            row[f'B_lo_{tag}'] = f'{b_lo:.12f}'
            row[f'B_hi_{tag}'] = f'{b_hi:.12f}'
            row[f'dissoc_{tag}_m0p02'] = int(r_lo > 0.02 and b_hi < 0.02)
            row[f'bdec_joint_{tag}_m0p02'] = int(r_lo > 0.02 and b_hi < 0.0)
        csv_rows.append(row)
    with open(OUT_FACT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f'Part 1 done in {elapsed:.1f}s: stud crit={res["studentized"]["critical"]:.5f}, '
          f'overall stud diss={summary_by_method["studentized"]["overall"]["dissociation"]}/384 '
          f'(dec={summary_by_method["studentized"]["overall"]["amp_and_belief_decrease"]}), '
          f'direct={summary_by_method["studentized"]["by_mode"]["direct"]["dissociation"]}/192, '
          f'both={summary_by_method["studentized"]["by_mode"]["both"]["dissociation"]}/192, '
          f'replay max_diff=({replay_check["max_abs_share_rate_diff"]}, {replay_check["max_abs_mean_belief_diff"]})')
    return payload


def summarize_lhs_records(records, anchors, ib_lo, ib_hi, m=0.02, param_names=()):
    from fractions import Fraction
    m_frac = Fraction(str(m))
    ib_lo_frac = Fraction(str(ib_lo))
    ib_hi_frac = Fraction(str(ib_hi))
    out = {}
    for mu, q in anchors:
        akey = f'mu={mu:g}|q={q:g}'
        bR = np.array([r['anchors'][akey]['baseline_R'] for r in records], dtype=float)
        # Exact rational comparisons for baseline interiority and amplification threshold m
        interior_mask = np.array([
            ib_lo_frac <= Fraction(r['anchors'][akey]['baseline_amp_count'], r['anchors'][akey]['n0_total']) <= ib_hi_frac
            for r in records
        ], dtype=bool)
        extinct_mask = np.array([
            Fraction(r['anchors'][akey]['baseline_amp_count'], r['anchors'][akey]['n0_total']) < ib_lo_frac
            for r in records
        ], dtype=bool)
        sat_mask = np.array([
            Fraction(r['anchors'][akey]['baseline_amp_count'], r['anchors'][akey]['n0_total']) > ib_hi_frac
            for r in records
        ], dtype=bool)

        def mode_summary(mode, mask):
            sub = [r for r, ok in zip(records, mask) if ok]
            n = len(sub)
            if n == 0:
                return {'n': 0}
            dR_exact_gt = np.array([
                Fraction(r['anchors'][akey][f'{mode}_amp_diff_count'], r['anchors'][akey]['n0_total']) > m_frac
                for r in sub
            ], dtype=bool)
            dR_exact_tie = np.array([
                Fraction(r['anchors'][akey][f'{mode}_amp_diff_count'], r['anchors'][akey]['n0_total']) == m_frac
                for r in sub
            ], dtype=bool)
            dR = np.array([r['anchors'][akey][f'{mode}_dR'] * 100.0 for r in sub], dtype=float)
            dB = np.array([r['anchors'][akey][f'{mode}_dB'] * 100.0 for r in sub], dtype=float)
            m_pp = m * 100.0
            diss = dR_exact_gt & (dB < m_pp)
            dec = dR_exact_gt & (dB < 0.0)
            standalone_neg_B = dB < 0.0
            both_r = dR_exact_gt & (dB >= m_pp)
            no_amp = ~dR_exact_gt
            assert int(diss.sum() + both_r.sum() + no_amp.sum()) == n
            res = {
                'n': n,
                'exact_dR_margin_ties': int(dR_exact_tie.sum()),
                'point_dissociation_count': int(diss.sum()),
                'point_dissociation_fraction': float(diss.mean()),
                'point_amp_and_belief_decrease_count': int(dec.sum()),
                'point_amp_and_belief_decrease_fraction': float(dec.mean()),
                'point_standalone_belief_decrease_count': int(standalone_neg_B.sum()),
                'point_standalone_belief_decrease_fraction': float(standalone_neg_B.mean()),
                'point_both_rise_count': int(both_r.sum()),
                'point_both_rise_fraction': float(both_r.mean()),
                'point_amp_le_margin_count': int(no_amp.sum()),
                'point_amp_le_margin_fraction': float(no_amp.mean()),
                'dR_pp_quantiles_05_25_50_75_95': [float(v) for v in np.quantile(dR, [0.05, 0.25, 0.50, 0.75, 0.95])],
                'dR_pp_min_max': [float(dR.min()), float(dR.max())],
                'dB_pp_quantiles_05_25_50_75_95': [float(v) for v in np.quantile(dB, [0.05, 0.25, 0.50, 0.75, 0.95])],
                'dB_pp_min_max': [float(dB.min()), float(dB.max())],
            }
            if param_names and n >= 10:
                sp = {}
                for pn in param_names:
                    pv = np.array([r['evidence'] if pn == 'evidence' else r['params'][pn] for r in sub], dtype=float)
                    sp[pn] = {'spearman_dR': spearman_corr(pv, dR), 'spearman_dB': spearman_corr(pv, dB)}
                res['marginal_spearman_continuous'] = sp
            return res

        all_mask = np.ones(len(records), dtype=bool)
        out[akey] = {
            'n_total': len(records),
            'baseline_interior_count': int(interior_mask.sum()),
            'baseline_interior_fraction': float(interior_mask.mean()),
            'baseline_extinct_lt_0.05_count': int(extinct_mask.sum()),
            'baseline_saturated_gt_0.95_count': int(sat_mask.sum()),
            'baseline_R_quantiles_05_50_95': [float(v) for v in np.quantile(bR, [0.05, 0.50, 0.95])],
            'unconditional': {
                'direct': mode_summary('direct', all_mask),
                'both': mode_summary('both', all_mask),
            },
            'interior_baseline_only': {
                'direct': mode_summary('direct', interior_mask),
                'both': mode_summary('both', interior_mask),
            },
        }
    return out


def run_part2(spec, workers):
    t0 = time.perf_counter()
    p2 = spec['workstreams']['B_joint_coefficient_sensitivity']['part2_lhs_screen']
    anchors = [tuple(x) for x in p2['mu_q_anchors']]
    n_blocks = int(p2['blocks'])
    ib_lo, ib_hi = p2['interior_baseline_bounds']
    m = float(p2['margin'])

    # Sample main 10D box (2 independent replicates of 128) + companion 13D box (1 replicate of 64)
    all_jobs = []
    main_box = p2['main_10d_box']
    for rep_idx, seed in enumerate(main_box['seeds']):
        draws = sample_lhs(int(main_box['samples_per_replicate']), main_box, seed)
        for draw_idx, (p_dict, ev) in enumerate(draws):
            all_jobs.append(({'box': 'main_10d', 'replicate': rep_idx + 1, 'draw_index': draw_idx}, p_dict, ev))

    comp_box = p2['companion_13d_e_chi_box']
    for rep_idx, seed in enumerate(comp_box['seeds']):
        draws = sample_lhs(int(comp_box['samples_per_replicate']), comp_box, seed)
        for draw_idx, (p_dict, ev) in enumerate(draws):
            all_jobs.append(({'box': 'companion_13d_e_chi', 'replicate': rep_idx + 1, 'draw_index': draw_idx}, p_dict, ev))

    # Split into balanced chunks across workers
    chunk_size = max(1, (len(all_jobs) + workers - 1) // workers)
    batches = [(all_jobs[i:i + chunk_size], anchors, n_blocks) for i in range(0, len(all_jobs), chunk_size)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        batch_outs = list(ex.map(_eval_lhs_batch, batches))
    records = [r for b in batch_outs for r in b]

    main_recs = [r for r in records if r['box'] == 'main_10d']
    main_rep1 = [r for r in main_recs if r['replicate'] == 1]
    main_rep2 = [r for r in main_recs if r['replicate'] == 2]
    comp_recs = [r for r in records if r['box'] == 'companion_13d_e_chi']
    comp_partial = [r for r in comp_recs if r['params']['belief_share'] * r['params']['skepticism'] <= r['params']['direct_threat']]
    comp_over = [r for r in comp_recs if r['params']['belief_share'] * r['params']['skepticism'] > r['params']['direct_threat']]

    pnames_10d = list(main_box['log_uniform'].keys()) + list(main_box['uniform'].keys())
    pnames_13d = list(comp_box['log_uniform'].keys()) + list(comp_box['uniform'].keys())

    elapsed = time.perf_counter() - t0
    inputs = [ac.EXECUTION_PLAN]
    code = [Path(__file__).resolve(), HERE / 'analysis_common.py']
    payload = {
        'provenance': rev_provenance(inputs, code, 'explicitly descriptive point-estimate LHS parameter-space screen (not simultaneous inference)'),
        'elapsed_seconds': elapsed,
        'physical_executions': len(records) * len(anchors) * 3 * n_blocks * 2,
        'scope_warning': (
            'All classifications in this LHS screen are descriptive 10-block point-estimate screens '
            '(not simultaneous confidence-band classifications). Volume fractions are conditional on the '
            'declared sampling box and fixed distributional/network inputs (N=1000, k=12, Beta(2,4) prior, '
            'Beta(2,2) sensitivity, Uniform(0,1) threshold, g_i=0.5). Exact rational nonseed amplifier '
            'counts are used for strict >0.02 and [0.05,0.95] boundary checks.'
        ),
        'main_10d_box': {
            'pooled_256': summarize_lhs_records(main_recs, anchors, ib_lo, ib_hi, m, pnames_10d),
            'replicate_1_128': summarize_lhs_records(main_rep1, anchors, ib_lo, ib_hi, m, pnames_10d),
            'replicate_2_128': summarize_lhs_records(main_rep2, anchors, ib_lo, ib_hi, m, pnames_10d),
        },
        'companion_13d_e_chi_box': {
            'varied_dimensions': len(pnames_13d),
            'n_partial_cancellation_alphaB_chi_le_alphaD': len(comp_partial),
            'n_over_cancellation_alphaB_chi_gt_alphaD': len(comp_over),
            'sample_64': summarize_lhs_records(comp_recs, anchors, ib_lo, ib_hi, m, pnames_13d),
            'partial_cancellation_subset': summarize_lhs_records(comp_partial, anchors, ib_lo, ib_hi, m),
            'over_cancellation_subset': summarize_lhs_records(comp_over, anchors, ib_lo, ib_hi, m),
        },
    }
    ac.write_json(OUT_LHS_JSON, payload)

    # Write flat CSV of all 320 draws x 2 anchors = 640 rows
    csv_rows = []
    for r in records:
        for mu, q in anchors:
            akey = f'mu={mu:g}|q={q:g}'
            a = r['anchors'][akey]
            row = {
                'box': r['box'], 'replicate': r['replicate'], 'draw_index': r['draw_index'],
                'mu': mu, 'q': q, 'evidence': f"{r['evidence']:.12f}",
                **{k: f'{v:.12f}' for k, v in r['params'].items()},
                'w': f"{r['params']['belief_share'] * r['params']['norm_weight'] + r['params']['expressive_norm']:.12f}",
                'n0_total': a['n0_total'],
                'baseline_amp_count': a['baseline_amp_count'],
                'direct_amp_diff_count': a['direct_amp_diff_count'],
                'both_amp_diff_count': a['both_amp_diff_count'],
                'baseline_R': f"{a['baseline_R']:.12f}", 'baseline_B': f"{a['baseline_B']:.12f}",
                'baseline_interior': int(
                    Fraction(str(ib_lo)) <= Fraction(a['baseline_amp_count'], a['n0_total']) <= Fraction(str(ib_hi))
                ),
                'direct_dR': f"{a['direct_dR']:.12f}", 'direct_dB': f"{a['direct_dB']:.12f}",
                'both_dR': f"{a['both_dR']:.12f}", 'both_dB': f"{a['both_dB']:.12f}",
            }
            csv_rows.append(row)
    with open(OUT_LHS_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f'Part 2 done in {elapsed:.1f}s ({len(records)} draws, {payload["physical_executions"]} runs):')
    for akey, v in payload['main_10d_box']['pooled_256'].items():
        u = v['unconditional']
        i = v['interior_baseline_only']
        print(f"  main_10d {akey}: interior={v['baseline_interior_count']}/{v['n_total']} | "
              f"uncond both diss={u['both']['point_dissociation_count']}/256 ({u['both']['point_dissociation_fraction']:.4f}, dec={u['both']['point_amp_and_belief_decrease_count']}/256, ties={u['both']['exact_dR_margin_ties']}), "
              f"direct diss={u['direct']['point_dissociation_count']}/256 | "
              f"interior both diss={i['both']['point_dissociation_count']}/{i['both']['n']} ({i['both']['point_dissociation_fraction']:.4f})")
    for akey, v in payload['companion_13d_e_chi_box']['sample_64'].items():
        u = v['unconditional']
        i = v['interior_baseline_only']
        print(f"  comp_13d {akey}: interior={v['baseline_interior_count']}/{v['n_total']} | "
              f"uncond both diss={u['both']['point_dissociation_count']}/64 ({u['both']['point_dissociation_fraction']:.4f}, dec={u['both']['point_amp_and_belief_decrease_count']}/64) | "
              f"interior both diss={i['both']['point_dissociation_count']}/{i['both']['n']}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--part', choices=('all', '1', '2'), default='all')
    args = parser.parse_args()
    workers = max(1, min(8, args.workers))
    spec = ac.load_json(REV_SPEC)
    if args.part in ('all', '1'):
        run_part1(spec, workers)
    if args.part in ('all', '2'):
        run_part2(spec, workers)


if __name__ == '__main__':
    main()
