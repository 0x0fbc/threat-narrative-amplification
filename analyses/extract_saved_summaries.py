"""Read-only extraction of saved primary, margin, control, and anchor summaries.

Writes four JSON files under analyses/results/. Reads only archived analysis.json,
analysis_results.json, the contrast registry, the counts CSVs, and results.jsonl. Nothing is
re-bootstrapped: every band below is stored (fixed-SE, studentized) or, where stated,
a deterministic closed-form Bonferroni-t band built from stored estimates and standard errors.

Run (inside replication/):
  .venv-core/bin/python -B analyses/extract_saved_summaries.py
"""
import sys
sys.dont_write_bytecode = True
import csv, itertools, math, time
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from analysis_common import *

M = 0.02
ALPHA = 0.05


# =========================================================================== primary tallies
def tally(cases, m):
    """Counts at margin m from stored bands (stored-rule strictness; see definitions)."""
    t = Counter()
    for c in cases:
        f = case_flags(c, m)
        t['cases'] += 1
        if not f['estimable']:
            t['not_estimable'] += 1
            continue
        t['dissociation'] += f['dissociation']
        t['belief_decrease'] += f['belief_decrease']
        t['amp_and_belief_decrease'] += f['amp_and_belief_decrease']
        t['approx_unchanged'] += f['approx_unchanged']
        t['approx_unchanged_and_amp'] += f['approx_unchanged_and_amp']
        t['both_materially_rise'] += f['both_materially_rise']
        t['amp_ruled_out'] += f['amp_ruled_out']
        R, B = c['R'], c['B']
        if f['dissociation'] or f['both_materially_rise'] or f['amp_ruled_out']:
            pass
        elif f['material_amplification']:
            t['unresolved_amp_material_belief_straddles'] += 1
        else:
            t['unresolved_amp_not_material_not_ruled_out'] += 1
    t['unresolved'] = t['unresolved_amp_material_belief_straddles'] + t['unresolved_amp_not_material_not_ruled_out']
    est = t['cases'] - t['not_estimable']
    assert t['dissociation'] + t['both_materially_rise'] + t['amp_ruled_out'] + t['unresolved'] == est
    keys = ('cases', 'not_estimable', 'dissociation', 'belief_decrease', 'amp_and_belief_decrease',
            'approx_unchanged', 'approx_unchanged_and_amp', 'both_materially_rise', 'amp_ruled_out',
            'unresolved', 'unresolved_amp_material_belief_straddles', 'unresolved_amp_not_material_not_ruled_out')
    return {k: int(t[k]) for k in keys}


def scope_filter(cases, scope):
    if scope == 'all':
        return list(cases)
    return [c for c in cases if (c['mu'] > 0 if scope == 'positive_mixing' else c['mu'] == 0)]


def halfwidth_summary(analysis, method):
    est = analysis['methods'][method]['estimates']
    prim = [e for e in est if e['family'] == 'primary' and e['metric'] in LABEL]
    out = {'critical': analysis['methods'][method]['critical']}
    for kind_label, sel in (('endpoint_cases_324', lambda e: e['kind'] == 'endpoint_threat_effect'),
                            ('all_primary_396', lambda e: True)):
        for metric, lab in LABEL.items():
            hw = [(e['upper'] - e['lower']) / 2 for e in prim if sel(e) and e['metric'] == metric and e['upper'] is not None]
            out[f'{kind_label}_{lab}'] = {'n': len(hw), 'max_halfwidth': max(hw), 'min_halfwidth': min(hw),
                                          'n_halfwidth_gt_0.02': int(sum(h > 0.02 for h in hw))}
    for mode in MODES:
        for metric, lab in LABEL.items():
            hw = [(e['upper'] - e['lower']) / 2 for e in prim if e['condition']['mode'] == mode
                  and e['kind'] == 'endpoint_threat_effect' and e['metric'] == metric]
            out[f'endpoint_{lab}_mode_{mode}_max_halfwidth'] = max(hw)
    return out


def read_csv_counts():
    out = {}
    for name, keys in (('counts_by_mode.csv', ('dataset', 'method', 'margin', 'scope', 'mode')),
                       ('counts_by_beta_mode.csv', ('dataset', 'method', 'margin', 'scope', 'beta_N', 'mode'))):
        with open(STATS / name, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                k = (name,) + tuple(r[x] if x not in ('margin', 'beta_N') else float(r[x]) for x in keys)
                out[k] = (int(r['cases']), int(r['dissociation']), int(r['amplification_and_belief_decrease']))
    return out


def build_primary(analyses):
    csvc = read_csv_counts()
    mism = []
    n_cmp = 0
    counts = {}
    cases_by = {}
    for ds, a in analyses.items():
        counts[ds] = {}
        for method in ('fixed_SE', 'studentized'):
            cases = load_primary_cases(a, method)
            cases_by[(ds, method)] = cases
            counts[ds][method] = {'critical': a['methods'][method]['critical'], 'by_margin': {}}
            for m in MARGINS:
                bym = {}
                for scope in ('all', 'positive_mixing', 'zero_mixing'):
                    sc = scope_filter(cases, scope)
                    entry = {'total': tally(sc, m), 'by_mode': {}, 'by_beta_mode': {}}
                    for mode in MODES:
                        sub = [c for c in sc if c['mode'] == mode]
                        entry['by_mode'][mode] = tally(sub, m)
                        k = ('counts_by_mode.csv', ds, method, m, scope, mode)
                        t = entry['by_mode'][mode]
                        n_cmp += 1
                        if csvc[k] != (t['cases'], t['dissociation'], t['amp_and_belief_decrease']):
                            mism.append((k, csvc[k], t))
                        for beta in BETAS:
                            sub2 = [c for c in sub if c['beta_N'] == beta]
                            t2 = tally(sub2, m)
                            entry['by_beta_mode'][f'beta_N={beta:g}|{mode}'] = t2
                            k2 = ('counts_by_beta_mode.csv', ds, method, m, scope, beta, mode)
                            n_cmp += 1
                            if csvc[k2] != (t2['cases'], t2['dissociation'], t2['amp_and_belief_decrease']):
                                mism.append((k2, csvc[k2], t2))
                    bym[scope] = entry
                counts[ds][method]['by_margin'][f'{m:g}'] = bym
            counts[ds][method]['halfwidths'] = halfwidth_summary(a, method)
    return counts, cases_by, {'n_cells_compared': n_cmp, 'n_mismatches': len(mism), 'mismatches': [str(x) for x in mism[:10]]}


# =========================================================================== bands lookups
def est_index(analysis, method):
    """{(kind, metric, sj(condition)): estimate dict}"""
    return {(e['kind'], e['metric'], sj(e['condition'])): e for e in analysis['methods'][method]['estimates']}


def band(e):
    return {'est': e['estimate'], 'se': e['standard_error'], 'lo': e['lower'], 'up': e['upper'],
            'halfwidth': None if e['lower'] is None else (e['upper'] - e['lower']) / 2}


def excl0(b):
    return None if b['lo'] is None else bool(b['lo'] > 0 or b['up'] < 0)


def build_table3_and_interactions(analyses):
    out = {}
    inter_summary = {}
    for ds, a in analyses.items():
        out[ds] = {}
        inter_summary[ds] = {}
        for method in ('fixed_SE', 'studentized'):
            idx = est_index(a, method)
            t3 = {}
            for mu in (0.02, 0.15, 0.5):
                cond = {'mu': mu, 'q': 0.8, 'beta_N': 2.5, 'mode': 'both', 'D_high': 1.0, 'D_low': 0.0}
                t3[f'mu={mu:g}'] = {lab: band(idx[('endpoint_threat_effect', met, sj(cond))]) for met, lab in LABEL.items()}
            ints = {}
            for lo_mu, hi_mu in ((0.02, 0.15), (0.15, 0.5)):
                cond = {'mu_low': lo_mu, 'mu_high': hi_mu, 'q': 0.8, 'beta_N': 2.5, 'mode': 'both', 'D_high': 1.0, 'D_low': 0.0}
                for met, lab in LABEL.items():
                    b = band(idx[('difference_in_threat_effect_by_mixing', met, sj(cond))])
                    b['band_excludes_zero'] = excl0(b)
                    ints[f'{lo_mu:g}->{hi_mu:g}|{lab}'] = b
            out[ds][method] = {'critical': a['methods'][method]['critical'], 'table3_endpoints': t3, 'mixing_interactions': ints}
            # 48 reweighting mixing interactions
            rows = []
            for e in a['methods'][method]['estimates']:
                if e['kind'] == 'difference_in_threat_effect_by_mixing' and e['condition']['mode'] == 'reweight':
                    c = e['condition']
                    b = band(e)
                    b['band_excludes_zero'] = excl0(b)
                    rows.append({'beta_N': c['beta_N'], 'q': c['q'], 'interval': f"{c['mu_low']:g}->{c['mu_high']:g}",
                                 'metric': LABEL[e['metric']], **b})
            assert len(rows) == 48
            rows.sort(key=lambda r: (r['metric'], r['interval'], r['beta_N'], r['q']))
            s = {'n': len(rows)}
            for lab in ('R', 'B'):
                sub = [r for r in rows if r['metric'] == lab]
                s[lab] = {'n': len(sub), 'estimate_positive': sum(r['est'] > 0 for r in sub),
                          'estimate_negative': sum(r['est'] < 0 for r in sub), 'estimate_zero': sum(r['est'] == 0 for r in sub),
                          'bands_excluding_zero': sum(bool(r['band_excludes_zero']) for r in sub),
                          'bands_excluding_zero_positive': sum(r['lo'] > 0 for r in sub),
                          'bands_excluding_zero_negative': sum(r['up'] < 0 for r in sub),
                          'est_min': min(r['est'] for r in sub), 'est_max': max(r['est'] for r in sub)}
            s['by_interval_metric'] = {}
            for iv in ('0.02->0.15', '0.15->0.5'):
                for lab in ('R', 'B'):
                    sub = [r for r in rows if r['metric'] == lab and r['interval'] == iv]
                    s['by_interval_metric'][f'{iv}|{lab}'] = {
                        'n': len(sub), 'estimate_positive': sum(r['est'] > 0 for r in sub),
                        'estimate_negative': sum(r['est'] < 0 for r in sub),
                        'bands_excluding_zero': sum(bool(r['band_excludes_zero']) for r in sub)}
            s['rows'] = rows
            inter_summary[ds][method] = s
    return out, inter_summary


def build_original_cell_facts(cases_by, analyses):
    """Direct-path decrease cells and belief-sign tallies among original dissociation cells."""
    facts = {}
    fx, st = cases_by[('original', 'fixed_SE')], cases_by[('original', 'studentized')]
    st_by = {sj({k: c[k] for k in ('mu', 'q', 'beta_N', 'mode')}): c for c in st}

    def cell(c, c2):
        return {'mu': c['mu'], 'q': c['q'], 'beta_N': c['beta_N'], 'mode': c['mode'],
                'fixed_SE': {'R': {k: c['R'][k] for k in ('est', 'se', 'lo', 'up')}, 'B': {k: c['B'][k] for k in ('est', 'se', 'lo', 'up')}},
                'studentized': {'R': {k: c2['R'][k] for k in ('est', 'se', 'lo', 'up')}, 'B': {k: c2['B'][k] for k in ('est', 'se', 'lo', 'up')}},
                'R_ids_B_ids': [c['R']['id'], c['B']['id']],
                'studentized_flags_at_0.02': case_flags(c2, M)}
    direct = [c for c in fx if c['mode'] == 'direct' and case_flags(c, M)['amp_and_belief_decrease']]
    facts['original_fixed_SE_direct_path_amp_and_belief_decrease_cells_m0.02'] = [
        cell(c, st_by[sj({k: c[k] for k in ('mu', 'q', 'beta_N', 'mode')})]) for c in direct]
    sign = {}
    for method, cases in (('fixed_SE', fx), ('studentized', st)):
        for m in MARGINS:
            diss = [c for c in cases if case_flags(c, m).get('dissociation')]
            dec = [c for c in cases if case_flags(c, m).get('amp_and_belief_decrease')]
            allc = cases
            e = {'n_dissociation': len(diss),
                 'belief_band_strictly_positive': sum(c['B']['lo'] > 0 for c in diss),
                 'belief_band_strictly_negative': sum(c['B']['up'] < 0 for c in diss),
                 'belief_band_includes_zero': sum(c['B']['lo'] <= 0 <= c['B']['up'] for c in diss),
                 'point_estimate_positive': sum(c['B']['est'] > 0 for c in diss),
                 'point_estimate_negative': sum(c['B']['est'] < 0 for c in diss),
                 'point_estimate_zero': sum(c['B']['est'] == 0 for c in diss),
                 'n_supported_decline_with_material_amp': len(dec),
                 'supported_decline_with_amp_that_are_also_approx_equivalent': sum(case_flags(c, m)['approx_unchanged'] for c in dec),
                 'supported_decline_with_amp_not_approx_equivalent': sum(not case_flags(c, m)['approx_unchanged'] for c in dec),
                 'n_supported_decline_standalone': sum(case_flags(c, m)['belief_decrease'] for c in allc),
                 'supported_decline_standalone_also_approx_equivalent': sum(case_flags(c, m)['belief_decrease'] and case_flags(c, m)['approx_unchanged'] for c in allc),
                 'dissociation_cells_also_approx_equivalent': sum(case_flags(c, m)['approx_unchanged'] for c in diss),
                 'dissociation_cells_approx_equivalent_and_supported_decline': sum(case_flags(c, m)['approx_unchanged'] and c['B']['up'] < 0 for c in diss)}
            sign[f'{method}|margin={m:g}'] = e
    facts['original_dissociation_belief_sign_tallies'] = sign
    return facts


# =========================================================================== independent margins
def independent_margins(cases_by):
    out = {'definitions': {
        'joint_dissociation': 'R_lower > delta_R and B_upper < delta_B',
        'joint_and_approx_equivalence': 'R_lower > delta_R and B_lower > -delta_B and B_upper < delta_B (strict)',
        'joint_and_belief_decrease': 'R_lower > delta_R and B_upper < 0',
        'standalone_approx_equivalence_strict': 'B_lower > -delta_B and B_upper < delta_B',
        'standalone_material_amplification': 'R_lower > delta_R',
        'note': 'Strict inequalities as specified for the independent grid; diagonal cells are cross-checked '
                'against the stored (non-strict approx-equivalence) counts and any tie would appear as a diagonal difference.'}, 'datasets': {}}
    diag_mismatch = []
    for (ds, method), cases in cases_by.items():
        d = out['datasets'].setdefault(ds, {})
        grid = {}
        for dR, dB in itertools.product(MARGINS, MARGINS):
            ent = {}
            for scope in ('all', 'positive_mixing', 'zero_mixing'):
                sc = scope_filter(cases, scope)
                block = {'total': None, 'by_mode': {}}
                for lab, subset in [('total', sc)] + [(m, [c for c in sc if c['mode'] == m]) for m in MODES]:
                    r = {'cases': len(subset)}
                    r['material_amplification'] = sum(c['R']['lo'] > dR for c in subset)
                    r['approx_equivalence_standalone'] = sum(c['B']['lo'] > -dB and c['B']['up'] < dB for c in subset)
                    r['joint_dissociation'] = sum(c['R']['lo'] > dR and c['B']['up'] < dB for c in subset)
                    r['joint_and_approx_equivalence'] = sum(c['R']['lo'] > dR and c['B']['lo'] > -dB and c['B']['up'] < dB for c in subset)
                    r['joint_and_belief_decrease'] = sum(c['R']['lo'] > dR and c['B']['up'] < 0 for c in subset)
                    if lab == 'total':
                        block['total'] = r
                    else:
                        block['by_mode'][lab] = r
                ent[scope] = block
            grid[f'deltaR={dR:g}|deltaB={dB:g}'] = ent
            if dR == dB:
                t = tally(cases, dR)
                if (ent['all']['total']['joint_dissociation'] != t['dissociation']
                        or ent['all']['total']['approx_equivalence_standalone'] != t['approx_unchanged']
                        or ent['all']['total']['joint_and_approx_equivalence'] != t['approx_unchanged_and_amp']):
                    diag_mismatch.append((ds, method, dR))
        d[method] = grid
    out['diagonal_vs_stored_tally_mismatches'] = [list(x) for x in diag_mismatch]
    return out


# =========================================================================== controls
def default_scenario_fields():
    return {'evidence': 0.0, 'prior_shape': [2.0, 4.0], 'identity_strength': 0.5, 'n': 1000, 'degree': 12.0, 'coefficients': {}}


def ctx_cond(c):
    return c['condition']


def mode_of(cond):
    return cond.get('mode', cond.get('main_mode'))


def build_family_contexts(registry, family, main_kind):
    """Pair R/B contrasts of one kind into contexts; attach the matching control-minus-main pair."""
    byk = defaultdict(dict)
    for c in registry:
        if c['family'] == family:
            byk[(c['kind'], sj(c['condition']))][LABEL[c['metric']]] = c
    ctxs = []
    for (kind, key), pair in byk.items():
        if kind != main_kind:
            continue
        cm = byk.get(('control_minus_main_threat_effect', key))
        ctxs.append({'cond': pair['R']['condition'], 'R': pair['R'], 'B': pair['B'],
                     'cm': cm, 'graph_count': pair['R']['graph_count']})
    return ctxs


def apply_band(c, tcrit):
    if c['status'] != 'estimated' or c['structurally_zero']:
        return c['lower'], c['upper']
    return c['estimate'] - tcrit * c['standard_error'], c['estimate'] + tcrit * c['standard_error']


def flags_for(Rlo, Bup, m):
    return {'dissociation': bool(Rlo > m and Bup < m), 'decrease': bool(Rlo > m and Bup < 0)}


def record(ctx, tcrit, m1_index, m1_cases_idx):
    cond = ctx['cond']
    R, B = ctx['R'], ctx['B']
    rec = {'mu': cond['mu'], 'q': cond['q'], 'beta_N': cond['beta_N'], 'mode': mode_of(cond),
           'setting': cond.get('setting'), 'h': cond.get('h'), 'graph_kind': cond.get('graph_kind'),
           'cached_reference': cond.get('cached_reference'),
           'R_est': R['estimate'], 'B_est': B['estimate'], 'R_se': R['standard_error'], 'B_se': B['standard_error'],
           'R_fixed': (R['lower'], R['upper']), 'B_fixed': (B['lower'], B['upper']),
           'structural_zero': bool(R['structurally_zero'])}
    rb, bb = apply_band(R, tcrit), apply_band(B, tcrit)
    rec['R_bonf'], rec['B_bonf'] = rb, bb
    for m in MARGINS:
        rec[f'fixed_{m:g}'] = flags_for(R['lower'], B['upper'], m)
        rec[f'bonf_{m:g}'] = flags_for(rb[0], bb[1], m)
    # matched M1 reference (primary bands, 30 blocks)
    ref = m1_cases_idx.get(sj({'mu': cond['mu'], 'q': cond['q'], 'beta_N': cond['beta_N'], 'mode': mode_of(cond)}))
    rec['m1'] = None
    if ref is not None:
        rec['m1'] = {'R_est': ref['R']['est'], 'B_est': ref['B']['est'], 'R_lo': ref['R']['lo'], 'B_up': ref['B']['up']}
        for m in MARGINS:
            rec['m1'][f'{m:g}'] = flags_for(ref['R']['lo'], ref['B']['up'], m)
        rec['d_R'] = R['estimate'] - ref['R']['est']
        rec['d_B'] = B['estimate'] - ref['B']['est']
        rec['R_ratio_to_m1'] = None if ref['R']['est'] == 0 else R['estimate'] / ref['R']['est']
    cm = ctx['cm']
    rec['cm'] = None
    if cm is not None:
        cr, cb = cm['R'], cm['B']
        rb2, bb2 = apply_band(cr, tcrit), apply_band(cb, tcrit)
        rec['cm'] = {'R_est': cr['estimate'], 'B_est': cb['estimate'], 'R_se': cr['standard_error'], 'B_se': cb['standard_error'],
                     'R_fixed': (cr['lower'], cr['upper']), 'B_fixed': (cb['lower'], cb['upper']),
                     'R_bonf': rb2, 'B_bonf': bb2, 'structural_zero': bool(cr['structurally_zero'])}
    return rec


def mm(vals):
    vals = [v for v in vals if v is not None]
    return {'min': min(vals), 'max': max(vals), 'mean': sum(vals) / len(vals)} if vals else None


def excl(lo, up):
    return bool(lo > 0 or up < 0)


def aggregate(recs):
    a = {'contexts': len(recs), 'structural_zero_contexts': sum(r['structural_zero'] for r in recs)}
    for m in MARGINS:
        for band_name in ('fixed', 'bonf'):
            a[f'{band_name}_{m:g}'] = {'qualifying': sum(r[f'{band_name}_{m:g}']['dissociation'] for r in recs),
                                       'amp_and_belief_decrease': sum(r[f'{band_name}_{m:g}']['decrease'] for r in recs)}
        ref = [r for r in recs if r['m1'] is not None]
        a[f'matched_m1_{m:g}'] = {'cells_with_reference': len(ref),
                                  'qualifying': sum(r['m1'][f'{m:g}']['dissociation'] for r in ref),
                                  'amp_and_belief_decrease': sum(r['m1'][f'{m:g}']['decrease'] for r in ref),
                                  'both_qualify': sum(r['m1'][f'{m:g}']['dissociation'] and r[f'fixed_{m:g}']['dissociation'] for r in ref),
                                  'control_only': sum((not r['m1'][f'{m:g}']['dissociation']) and r[f'fixed_{m:g}']['dissociation'] for r in ref),
                                  'm1_only': sum(r['m1'][f'{m:g}']['dissociation'] and not r[f'fixed_{m:g}']['dissociation'] for r in ref),
                                  'neither': sum((not r['m1'][f'{m:g}']['dissociation']) and not r[f'fixed_{m:g}']['dissociation'] for r in ref)}
    a['R_est_range'] = mm([r['R_est'] for r in recs])
    a['B_est_range'] = mm([r['B_est'] for r in recs])
    est = [r for r in recs if not r['structural_zero']]
    a['R_fixed_band_range'] = {'lower_min': min(r['R_fixed'][0] for r in est), 'upper_max': max(r['R_fixed'][1] for r in est)} if est else None
    a['B_fixed_band_range'] = {'lower_min': min(r['B_fixed'][0] for r in est), 'upper_max': max(r['B_fixed'][1] for r in est)} if est else None
    ref = [r for r in recs if r['m1'] is not None]
    a['matched_m1_point_difference_control_minus_m1'] = {'R': mm([r['d_R'] for r in ref]), 'B': mm([r['d_B'] for r in ref]),
                                                         'R_ratio_to_m1': mm([r['R_ratio_to_m1'] for r in ref])}
    cm = [r for r in recs if r['cm'] is not None]
    if cm:
        a['control_minus_main'] = {'contexts': len(cm),
                                   'R_est_range': mm([r['cm']['R_est'] for r in cm]), 'B_est_range': mm([r['cm']['B_est'] for r in cm]),
                                   'R_bands_excluding_zero_fixed': sum(excl(*r['cm']['R_fixed']) for r in cm),
                                   'B_bands_excluding_zero_fixed': sum(excl(*r['cm']['B_fixed']) for r in cm),
                                   'R_bands_excluding_zero_bonf': sum(excl(*r['cm']['R_bonf']) for r in cm),
                                   'B_bands_excluding_zero_bonf': sum(excl(*r['cm']['B_bonf']) for r in cm),
                                   'R_excluding_zero_positive_fixed': sum(r['cm']['R_fixed'][0] > 0 for r in cm),
                                   'R_excluding_zero_negative_fixed': sum(r['cm']['R_fixed'][1] < 0 for r in cm),
                                   'B_excluding_zero_positive_fixed': sum(r['cm']['B_fixed'][0] > 0 for r in cm),
                                   'B_excluding_zero_negative_fixed': sum(r['cm']['B_fixed'][1] < 0 for r in cm)}
    return a


def group_by(recs, keyfn):
    g = defaultdict(list)
    for r in recs:
        g[keyfn(r)].append(r)
    return {str(k): aggregate(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def compact(r):
    return {k: r[k] for k in ('mu', 'q', 'beta_N', 'mode', 'setting', 'h', 'R_est', 'B_est', 'R_fixed', 'B_fixed')}


def block_matrix_for_family(rows, registry, family):
    cs = [c for c in registry if c['family'] == family]
    X = np.zeros((cs[0]['graph_count'], len(cs)))
    for j, c in enumerate(cs):
        X[:, j] = contrast_block_vector(rows, c) if c['weights'] else 0.0
    return cs, X


def surjection_probability(n, k):
    """P(a with-replacement resample of n blocks has exactly a given set of k distinct indices)."""
    s = sum((-1) ** (k - j) * comb(k, j) * j ** n for j in range(k + 1))
    return Fraction(s, n ** n)


def infinite_studentized_probability(X, valid, mean, max_class=22, max_masks=4_000_000):
    """Exact P(resampled studentized max is +inf): a resample is constant within a tie class of some valid
    contrast whose constant value differs from the contrast mean (nonzero deviation / zero SE)."""
    n, p = X.shape
    classes = set()
    for j in np.flatnonzero(valid):
        col = X[:, j]
        groups = defaultdict(int)
        for i, v in enumerate(col):
            groups[float(v)] |= 1 << i
        for v, mask in groups.items():
            delta = abs(float(np.full(n, v).mean()) - float(mean[j]))
            if delta != 0:
                classes.add(mask)
    classes = sorted(classes, key=lambda x: -bin(x).count('1'))
    maximal = []
    for c in classes:
        if not any((c & big) == c for big in maximal):
            maximal.append(c)
    sizes = [bin(c).count('1') for c in maximal]
    if sizes and (max(sizes) > max_class or sum(1 << s for s in sizes) > max_masks):
        return {'computed': False, 'max_tie_class': max(sizes)}
    masks = set()
    for c in maximal:
        bits = [i for i in range(n) if c >> i & 1]
        for r in range(1, len(bits) + 1):
            for comb_ in itertools.combinations(bits, r):
                masks.add(sum(1 << i for i in comb_))
    pop = Counter(bin(mk).count('1') for mk in masks)
    total = sum(surjection_probability(n, k) * cnt for k, cnt in pop.items())
    return {'computed': True, 'probability': float(total), 'probability_exact_fraction': f'{total.numerator}/{total.denominator}',
            'n_blocks': n, 'maximal_tie_classes': len(maximal), 'largest_tie_class': max(sizes) if sizes else 0}


def build_controls(reg, plan_contrasts, rows, m1_cases_idx, m1_cases_all):
    fam_info = reg['families']
    scen_plan, scen_tab = scenario_table()
    by_setting = {}
    for s in scen_plan['scenarios']:
        if s['module'] in ('M11', 'M12', 'M2') and s['threat'] > 0:
            by_setting.setdefault((s['module'], s['setting']), s)
    out = {'definitions': {
        'context': 'One (R, B) endpoint pair at a control condition; qualifying = R_lower > m and B_upper < m for the control module\'s own '
                   'within-control (M5-M12) or endpoint/midpoint (M2, M3) contrast; amp_and_belief_decrease = R_lower > m and B_upper < 0.',
        'fixed_SE': 'Stored family-specific simultaneous fixed-SE bands in analysis_results.json.',
        'bonferroni_t': 'estimate +/- t_{1-alpha/(2 m_estimable), df = blocks-1} * stored SE; m_estimable = estimated (non-structural-zero) contrasts '
                        'in the family; structural zeros keep their stored exact-zero bands. Deterministic; no resampling.',
        'matched_m1_reference': 'M1 primary-family endpoint case with the same (mu, q, beta_N, mode) (M10: main_mode), classified with M1 primary fixed-SE bands '
                                '(30 blocks), joined to the control context by condition. Point differences = control within-control estimate minus the M1 '
                                'primary 30-block estimate; registered control-minus-main (first 20 blocks) is reported separately.',
        'caveat': 'Controls use n=10 or 20 graph blocks (M2/M3 30); finite-sample coverage for 10- and 20-block bands has not been assessed.'},
        'families': {}}
    # ---- Bonferroni-t table and block-matrix reconciliation
    tz = {}
    recon = {}
    for fam in ('M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11', 'M12'):
        info = fam_info[fam]
        cs, X = block_matrix_for_family(rows, reg['contrasts'], fam)
        est_stored = np.array([c['estimate'] for c in cs])
        se_stored = np.array([c['standard_error'] for c in cs])
        mean = X.mean(axis=0)
        se = X.std(axis=0, ddof=1) / np.sqrt(X.shape[0])
        se[np.all(X == X[:1], axis=0)] = 0
        recon[fam] = {'max_abs_estimate_error': float(np.max(np.abs(mean - est_stored))), 'max_abs_se_error': float(np.max(np.abs(se - se_stored))),
                      'contrasts': len(cs)}
        assert recon[fam]['max_abs_estimate_error'] < 1e-12 and recon[fam]['max_abs_se_error'] < 1e-12, (fam, recon[fam])
        m_est = sum(c['status'] == 'estimated' for c in cs)
        assert m_est == info['estimated_count']
        blocks = info['graph_count']
        t = bonferroni_t(ALPHA, m_est, blocks - 1)
        valid = se > 0
        inf = infinite_studentized_probability(X, valid, mean)
        tz[fam] = {'blocks': blocks, 'df': blocks - 1, 'm_estimable': m_est, 'contrasts_total': len(cs),
                   'alpha_per_contrast_two_sided': ALPHA / m_est, 'bonferroni_t_multiplier': t,
                   'fixed_SE_critical': info['critical_value'], 'bonferroni_t_over_fixed': t / info['critical_value'],
                   'exact_probability_resampled_studentized_max_is_infinite': inf,
                   'studentized_95pct_critical_infinite_if_probability_exceeds_0.05': (inf.get('probability', 0) > 0.05) if inf.get('computed') else None}
    out['bonferroni_t_table'] = tz
    # Primary family exact P(max=inf) (for Table S3 provenance; no Bonferroni-t applied to primary)
    pcs, pX = block_matrix_for_family(rows, reg['contrasts'], 'primary')
    pmean = pX.mean(axis=0)
    pse = pX.std(axis=0, ddof=1) / np.sqrt(pX.shape[0])
    pse[np.all(pX == pX[:1], axis=0)] = 0
    out['primary_family_infinite_studentized_probability'] = {
        'blocks': fam_info['primary']['graph_count'],
        'contrasts_total': len(pcs),
        'm_estimable': sum(c['status'] == 'estimated' for c in pcs),
        'fixed_SE_critical': fam_info['primary']['critical_value'],
        'exact_probability_resampled_studentized_max_is_infinite': infinite_studentized_probability(pX, pse > 0, pmean),
    }
    out['block_matrix_reconciliation_vs_stored'] = recon
    # ---- family summaries
    main_kind = {'M2': 'endpoint_threat_effect', 'M3': 'midpoint_threat_effect'}
    recs_by_fam = {}
    for fam in ('M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11', 'M12'):
        kind = main_kind.get(fam, 'within_control_threat_effect')
        ctxs = build_family_contexts(reg['contrasts'], fam, kind)
        # M2/M3 comparator is M1 D=1 at same mode/cell (same 30 blocks)
        recs = [record(c, tz[fam]['bonferroni_t_multiplier'], None, m1_cases_idx) for c in ctxs]
        recs_by_fam[fam] = recs
        f = {'contrast_kind': kind, 'blocks': tz[fam]['blocks'], 'overall': aggregate(recs),
             'by_mode': group_by(recs, lambda r: r['mode']),
             'by_beta_mode': group_by(recs, lambda r: f"beta_N={r['beta_N']:g}|{r['mode']}")}
        if fam in ('M2', 'M3', 'M11', 'M12'):
            f['by_setting'] = group_by(recs, lambda r: r['setting'])
            f['by_setting_mode'] = group_by(recs, lambda r: f"{r['setting']}|{r['mode']}")
        out['families'][fam] = f
    # ---- M2 / M3 parameter detail
    for fam, lab in (('M2', 'alpha_D'), ('M3', 'D')):
        recs = recs_by_fam[fam]
        out['families'][fam]['parameter_label'] = lab
        out['families'][fam]['parameter_values'] = {'M2': {'alphaD_0.5': 0.5, 'alphaD_2': 2.0}, 'M3': {'default': 0.5}}[fam]
        out['families'][fam]['by_mode_and_parameter'] = group_by(recs, lambda r: f"{r['setting']}|{r['mode']}")
    # ---- M5/M6/M8/M9 mode-by-beta table with matched M1 counts already inside by_beta_mode (matched_m1_*)
    # ---- M6 split by cached reference
    out['families']['M6']['by_cached_reference'] = group_by(recs_by_fam['M6'], lambda r: f"cached_reference={r['cached_reference']}")
    # ---- M7
    r7 = recs_by_fam['M7']
    m7 = {'mode_split': group_by(r7, lambda r: r['mode']),
          'qualifying_cells_fixed_0.02': [compact(r) for r in r7 if r['fixed_0.02']['dissociation']],
          'qualifying_cells_bonferroni_t_0.02': [compact(r) for r in r7 if r['bonf_0.02']['dissociation']],
          'components_by_mode': {mode: {'R_est_range': mm([r['R_est'] for r in r7 if r['mode'] == mode]),
                                        'B_est_range': mm([r['B_est'] for r in r7 if r['mode'] == mode])} for mode in ('reweight', 'both')},
          'all_36_contexts': [compact(r) for r in r7]}
    # row-level check: M7 both (skepticism chi=1) vs M1 reweight at high threat, blocks 0..19, draws 0..1
    diffs = {'share_rate': [], 'mean_belief': []}
    pairs = 0
    rr = {'share_rate': [], 'mean_belief': []}
    for (mod, mu, q, beta, thr, mode, setting), s in scen_tab.items():
        if mod == 'M7' and thr == 1.0 and mode == 'both':
            ref = scen_tab[('M1', mu, q, beta, 1.0, 'reweight', 'default')]
            for g in range(20):
                for d in range(2):
                    pairs += 1
                    for k in diffs:
                        diffs[k].append(rows[(s['id'], g, d)][k] - rows[(ref['id'], g, d)][k])
    # companion: M7 reweight vs M1 reweight, M7 both vs M1 both
    comp = {}
    for mode_m7, mode_m1 in (('reweight', 'reweight'), ('both', 'both')):
        dd = {'share_rate': [], 'mean_belief': []}
        for (mod, mu, q, beta, thr, mode, setting), s in scen_tab.items():
            if mod == 'M7' and thr == 1.0 and mode == mode_m7:
                ref = scen_tab[('M1', mu, q, beta, 1.0, mode_m1, 'default')]
                for g in range(20):
                    for d in range(2):
                        for k in dd:
                            dd[k].append(rows[(s['id'], g, d)][k] - rows[(ref['id'], g, d)][k])
        comp[f'M7_{mode_m7}_minus_M1_{mode_m1}'] = {'n_rows': len(dd['share_rate']),
                                                   'max_abs_share_rate_diff': float(max(abs(x) for x in dd['share_rate'])),
                                                   'mean_belief_diff_min': float(min(dd['mean_belief'])), 'mean_belief_diff_max': float(max(dd['mean_belief']))}
    m7['row_level_check_M7_both_vs_M1_reweight_high_threat'] = {
        'matched_pairs': pairs, 'cells': pairs // 40, 'blocks': 20, 'draws': 2,
        'max_abs_share_rate_diff': float(max(abs(x) for x in diffs['share_rate'])),
        'share_rate_diff_min': float(min(diffs['share_rate'])), 'share_rate_diff_max': float(max(diffs['share_rate'])),
        'mean_belief_diff_min': float(min(diffs['mean_belief'])), 'mean_belief_diff_max': float(max(diffs['mean_belief'])),
        'mean_belief_diff_mean': float(np.mean(diffs['mean_belief']))}
    m7['row_level_companion_checks'] = comp
    out['families']['M7']['special'] = m7
    # ---- M10
    r10 = recs_by_fam['M10']
    out['families']['M10']['special'] = {
        'breakdown': {'h=0 (main_mode direct; exact-zero alias, high = baseline)': aggregate([r for r in r10 if r['h'] == 0]),
                      'h=1 (main_mode both; physical belief-only-sharing reweight scenario)': aggregate([r for r in r10 if r['h'] == 1])},
        'by_h_and_beta': group_by(r10, lambda r: f"h={r['h']}|beta_N={r['beta_N']:g}"),
        'all_36_contexts': [compact(r) | {'cm_R_est': r['cm']['R_est'], 'cm_B_est': r['cm']['B_est'],
                                          'cm_R_fixed': r['cm']['R_fixed'], 'cm_B_fixed': r['cm']['B_fixed']} for r in r10]}
    # ---- M11 factor table
    dflt = default_scenario_fields()
    factors = []
    r11 = recs_by_fam['M11']
    settings = sorted({r['setting'] for r in r11}, key=lambda s: [r['setting'] for r in r11].index(s))
    for st in settings:
        s = by_setting.get(('M11', st)) or next(x for x in scen_plan['scenarios'] if x['module'] == 'M11' and x['setting'] == st)
        changed = {k: s[k] for k in dflt if s[k] != dflt[k]}
        sub = [r for r in r11 if r['setting'] == st]
        agg = aggregate(sub)
        factors.append({'setting': st, 'changed_parameters': changed, 'contexts': len(sub), 'by_mode': group_by(sub, lambda r: r['mode']), 'summary': agg,
                        'fixed_0.02_qualifying_of_contexts': f"{agg['fixed_0.02']['qualifying']}/{agg['contexts']}"})
    out['families']['M11']['factor_table'] = factors
    out['families']['M11']['note'] = ('n=10 blocks; the studentized bootstrap maximum is infinite with the exact probability stated in '
                                      'bonferroni_t_table.M11, so the studentized family critical value is not finite/available here.')
    # ---- M12
    r12 = recs_by_fam['M12']
    kap = {'kappa_zero': (0.0, 1.0), 'kappa_double': (2.0, 1.0), 'eta_zero': (1.0, 0.0), 'eta_double': (1.0, 2.0)}
    tab = []
    for st, (k_, e_) in kap.items():
        for mode in ('reweight', 'both'):
            sub = [r for r in r12 if r['setting'] == st and r['mode'] == mode]
            tab.append({'setting': st, 'kappa': k_, 'eta': e_, 'mode': mode, 'summary': aggregate(sub)})
    out['families']['M12']['kappa_eta_table'] = tab
    return out, recs_by_fam


# =========================================================================== anchors / estimands
def sbm(arr):
    return {'mean': float(np.mean(arr)), 'block_sd': float(np.std(arr, ddof=1)), 'block_se': float(np.std(arr, ddof=1) / np.sqrt(len(arr)))}


def level_summary(rows, sid, n_blocks=30):
    def bl(metric):
        return np.array([(rows[(sid, g, 0)][metric] + rows[(sid, g, 1)][metric]) / 2 for g in range(n_blocks)])

    def prior(metric_level, metric_change):
        return np.array([((rows[(sid, g, 0)][metric_level] - rows[(sid, g, 0)][metric_change])
                          + (rows[(sid, g, 1)][metric_level] - rows[(sid, g, 1)][metric_change])) / 2 for g in range(n_blocks)])
    out = {'R': sbm(bl('share_rate')), 'B': sbm(bl('mean_belief')), 'B_A': sbm(bl('group0_mean_belief')), 'B_B': sbm(bl('group1_mean_belief')),
           'C': sbm(bl('group1_share_rate')), 'U': sbm(bl('low_belief_rate')), 'exposure_rate': sbm(bl('exposure_rate')),
           'prior_mean_belief_overall': sbm(prior('mean_belief', 'mean_belief_change')),
           'prior_mean_belief_A': sbm(prior('group0_mean_belief', 'group0_belief_change')),
           'prior_mean_belief_B': sbm(prior('group1_mean_belief', 'group1_belief_change'))}
    fr = [rows[(sid, g, d)]['low_belief_fraction'] for g in range(n_blocks) for d in range(2)]
    cnt = sum(rows[(sid, g, d)]['low_belief_count'] for g in range(n_blocks) for d in range(2))
    end = sum(rows[(sid, g, d)]['endogenous_sharers'] for g in range(n_blocks) for d in range(2))
    nn = [x for x in fr if x is not None]
    out['low_belief_share_among_amplifiers'] = {
        'runs_total': len(fr), 'runs_with_no_endogenous_sharers': len(fr) - len(nn),
        'mean_of_run_fractions': float(np.mean(nn)) if nn else None,
        'pooled_low_belief_count_over_endogenous_sharers': (cnt / end) if end else None,
        'total_low_belief_count': cnt, 'total_endogenous_sharers': end,
        'note': 'U = low_belief_rate is the population-denominator quantity; this is the conditional share among endogenous amplifiers (nonseed sharers whose belief at sharing was < 0.5).'}
    return out


def build_anchors(rows, reg, cases_by, scen_tab, analyses):
    stored = {(c['family'], c['kind'], c['metric'], sj(c['condition'])): c for c in reg['contrasts']}
    out = {'definitions': {
        'prior_mean_belief': 'mean_belief - mean_belief_change over nonseed (eligible) agents; community A = group0, B = group1',
        'levels': 'Blocks are 30 graph labels x 2 behavioural draws; mean of block means with ddof=1 block SD/SE.',
        'contrast': 'D=1 (mode) minus D=0 (neither) paired by block; fixed-SE bands are the stored simultaneous bands (primary/supporting families); '
                    'exposure_rate and prior belief have no registered band.'}, 'anchors': []}
    anchors = [(0.02, 'both'), (0.15, 'both'), (0.5, 'both'), (0.0, 'direct'), (0.0, 'both')]
    for mu, mode in anchors:
        q, beta = 0.8, 2.5
        s0 = scen_tab[('M1', mu, q, beta, 0.0, 'neither', 'default')]
        s1 = scen_tab[('M1', mu, q, beta, 1.0, mode, 'default')]
        L0, L1 = level_summary(rows, s0['id']), level_summary(rows, s1['id'])
        # prior consistency across states
        pr0 = [rows[(s0['id'], g, d)]['mean_belief'] - rows[(s0['id'], g, d)]['mean_belief_change'] for g in range(30) for d in range(2)]
        pr1 = [rows[(s1['id'], g, d)]['mean_belief'] - rows[(s1['id'], g, d)]['mean_belief_change'] for g in range(30) for d in range(2)]
        ent = {'anchor': {'mu': mu, 'q': q, 'beta_N': beta, 'mode': mode, 'role': 'table3' if mu > 0 else 'mu0_ceiling_exception'},
               'scenario_ids': {'D0_neither': s0['id'], 'D1': s1['id']},
               'max_abs_prior_difference_D1_vs_D0_runs': float(max(abs(a - b) for a, b in zip(pr0, pr1))),
               'D0_levels': L0, 'D1_levels': L1, 'paired_D1_minus_D0': {}}
        cond = {'mu': mu, 'q': q, 'beta_N': beta, 'mode': mode, 'D_high': 1.0, 'D_low': 0.0}
        for fam, metric, lab in (('primary', 'share_rate', 'R'), ('primary', 'mean_belief', 'B'), ('supporting', 'group0_mean_belief', 'B_A'),
                                 ('supporting', 'group1_mean_belief', 'B_B'), ('supporting', 'group1_share_rate', 'C'),
                                 ('supporting', 'low_belief_rate', 'U')):
            c = stored[(fam, 'endpoint_threat_effect', metric, sj(cond))]
            vec = np.array([(rows[(s1['id'], g, 0)][metric] + rows[(s1['id'], g, 1)][metric]) / 2
                            - (rows[(s0['id'], g, 0)][metric] + rows[(s0['id'], g, 1)][metric]) / 2 for g in range(30)])
            assert abs(vec.mean() - c['estimate']) < 1e-12
            ent['paired_D1_minus_D0'][lab] = {'estimate': c['estimate'], 'se': c['standard_error'], 'fixed_lo': c['lower'], 'fixed_up': c['upper'],
                                              'status': c['status'], 'fixed_critical': c['critical_value'], 'recomputed_from_rows_error': float(abs(vec.mean() - c['estimate']))}
        ev = np.array([(rows[(s1['id'], g, 0)]['exposure_rate'] + rows[(s1['id'], g, 1)]['exposure_rate']) / 2
                       - (rows[(s0['id'], g, 0)]['exposure_rate'] + rows[(s0['id'], g, 1)]['exposure_rate']) / 2 for g in range(30)])
        ent['paired_D1_minus_D0']['exposure_rate'] = {'estimate': float(ev.mean()), 'se': float(ev.std(ddof=1) / np.sqrt(30)),
                                                       'registered_band': None}
        out['anchors'].append(ent)
    # ---- community signs among decline cells (original)
    sup = {}
    for c in reg['contrasts']:
        if c['family'] == 'supporting' and c['metric'] in ('group0_mean_belief', 'group1_mean_belief'):
            sup[(c['metric'], sj(c['condition']))] = c
    sign_tab = {}
    for method in ('fixed_SE', 'studentized'):
        cells = [c for c in cases_by[('original', method)] if case_flags(c, M)['amp_and_belief_decrease']]
        cat_pt, cat_band = Counter(), Counter()
        by_mode, by_mu0 = Counter(), Counter()
        for c in cells:
            cond = {'mu': c['mu'], 'q': c['q'], 'beta_N': c['beta_N'], 'mode': c['mode'], 'D_high': 1.0, 'D_low': 0.0}
            a, b = sup[('group0_mean_belief', sj(cond))], sup[('group1_mean_belief', sj(cond))]
            ea, eb = a['estimate'], b['estimate']
            if c['mu'] == 0:
                cat = 'B_B_exactly_zero_at_mu0' if eb == 0 else 'mu0_other'
                by_mu0[cat] += 1
            elif ea > 0 and eb < 0:
                cat = 'opposite_signs_A_positive_B_negative'
            elif ea < 0 and eb < 0:
                cat = 'both_negative'
            elif ea > 0 and eb > 0:
                cat = 'both_positive'
            elif ea < 0 and eb > 0:
                cat = 'opposite_signs_A_negative_B_positive'
            else:
                cat = 'other_zero'
            cat_pt[cat] += 1
            by_mode[c['mode']] += 1
            if c['mu'] > 0:
                ba = 'A+' if a['lower'] > 0 else ('A-' if a['upper'] < 0 else 'A0')
                bb = 'B+' if b['lower'] > 0 else ('B-' if b['upper'] < 0 else 'B0')
                cat_band[f'{ba}|{bb}'] += 1
        sign_tab[method] = {'n_cells': len(cells), 'point_estimate_sign_categories': dict(cat_pt),
                            'fixed_SE_supporting_band_categories_positive_mixing': dict(cat_band),
                            'by_mode': dict(by_mode), 'mu0_cells': sum(c['mu'] == 0 for c in cells),
                            'note': 'Community effects use the stored fixed-SE supporting-family bands for both rows (no studentized supporting family exists).'}
    out['community_signs_among_original_amp_and_belief_decrease_cells_m0.02'] = sign_tab
    return out


def interior_mixing_maximum(rows, reg, scen_tab):
    idx = est_index_registry(reg)
    res = {'definitions': {
        'point_max_location': 'argmax over the 9-point mu grid of the stored original point estimate of Delta R or Delta B (D=1 minus D=0) in the original M1 sample',
        'band_supported_interior_peak': 'POST HOC / unregistered: the interior argmax mu* exceeds BOTH boundaries (mu=0 and mu=0.50) with paired block difference '
                                        'mean - c*SE > 0 where c is the primary-family fixed-SE (3.7419) or studentized (5.1768) critical value borrowed from the primary family; '
                                        'these differences are not members of the registered family, so this is a descriptive screen, not a simultaneous band.'},
           'fixed_critical': reg['families']['primary']['critical_value'], 'series': [], 'summary': {}}
    t_stud = load_json(DATASETS['original'])['methods']['studentized']['critical']
    res['studentized_critical'] = t_stud
    counts = defaultdict(Counter)
    for mode in MODES:
        for beta in BETAS:
            for q in (0.2, 0.5, 0.8):
                for met, lab in (('share_rate', 'R'), ('mean_belief', 'B')):
                    est = []
                    vecs = []
                    s0 = None
                    for mu in MU_GRID:
                        cond = {'mu': mu, 'q': q, 'beta_N': beta, 'mode': mode, 'D_high': 1.0, 'D_low': 0.0}
                        c = idx[('primary', 'endpoint_threat_effect', met, sj(cond))]
                        est.append(c['estimate'])
                        vec = contrast_block_vector(rows, c)
                        assert abs(vec.mean() - c['estimate']) < 1e-12
                        vecs.append(vec)
                    arg = int(np.argmax(est))
                    ties = [i for i, v in enumerate(est) if v == est[arg]]
                    loc = 'boundary_mu0.50' if arg == len(MU_GRID) - 1 else ('boundary_mu0' if arg == 0 else 'interior')
                    ent = {'mode': mode, 'beta_N': beta, 'q': q, 'metric': lab, 'estimates_by_mu': dict(zip([f'{m:g}' for m in MU_GRID], est)),
                           'argmax_mu': MU_GRID[arg], 'max_location': loc, 'argmax_ties': len(ties), 'max_estimate': est[arg]}
                    if loc == 'interior':
                        sup = {}
                        for bname, bi in (('mu0.50', len(MU_GRID) - 1), ('mu0', 0)):
                            d = vecs[arg] - vecs[bi]
                            sd = d.std(ddof=1) / np.sqrt(30)
                            sup[bname] = {'diff_mean': float(d.mean()), 'diff_se': float(sd),
                                          'lower_fixed_crit': float(d.mean() - res['fixed_critical'] * sd),
                                          'lower_studentized_crit': float(d.mean() - t_stud * sd)}
                        ent['paired_peak_minus_boundary'] = sup
                        ent['band_supported_interior_peak_fixed'] = bool(all(v['lower_fixed_crit'] > 0 for v in sup.values()))
                        ent['band_supported_interior_peak_studentized'] = bool(all(v['lower_studentized_crit'] > 0 for v in sup.values()))
                    counts[lab][loc] += 1
                    if loc == 'interior':
                        counts[lab]['interior_band_supported_fixed'] += ent['band_supported_interior_peak_fixed']
                        counts[lab]['interior_band_supported_studentized'] += ent['band_supported_interior_peak_studentized']
                    counts[f'{lab}|{mode}'][loc] += 1
                    res['series'].append(ent)
    res['summary'] = {k: dict(v) for k, v in counts.items()}
    res['n_series'] = len(res['series'])
    return res


def est_index_registry(reg):
    return {(c['family'], c['kind'], c['metric'], sj(c['condition'])): c for c in reg['contrasts']}


# =========================================================================== main
def main():
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    analyses = {k: load_json(p) for k, p in DATASETS.items()}
    reg = load_json(ANALYSIS_RESULTS)
    code = [Path(__file__), PB / 'analysis_common.py']
    inputs = [ANALYSIS_RESULTS, ANALYSIS_PLAN, EXECUTION_PLAN, MAIN_RESULTS, STATS / 'counts_by_mode.csv', STATS / 'counts_by_beta_mode.csv',
              STATS / 'studentization_classification_changes.csv', STATS / 'critical_values.csv', *DATASETS.values()]
    prov = provenance(inputs, code)

    # sanity: stored analysis.json fixed-SE original == analysis_results primary classifications
    stored_cls = {(sj(c['condition']), c['margin']): c for c in reg['primary_classifications']}
    fx_cls = analyses['original']['methods']['fixed_SE']['classifications']
    agree = sum(stored_cls[(sj(c['condition']), c['margin'])]['dissociation'] == c['dissociation'] for c in fx_cls)

    counts, cases_by, csv_rec = build_primary(analyses)
    table3, interactions = build_table3_and_interactions(analyses)
    facts = build_original_cell_facts(cases_by, analyses)
    primary = {'provenance': prov,
               'definitions': {
                   'dissociation': 'R_lower > m and B_upper < m (stored rule)',
                   'belief_decrease': 'B_upper < 0 (standalone, any R)',
                   'amp_and_belief_decrease': 'R_lower > m and B_upper < 0 (the "52 fixed-SE / 45 studentized" cells at m=0.02)',
                   'approx_unchanged': 'B_lower >= -m and B_upper <= m (stored rule), standalone',
                   'approx_unchanged_and_amp': 'approx_unchanged and R_lower > m',
                   'both_materially_rise': 'R_lower > m and B_lower > m',
                   'amp_ruled_out': 'R_upper <= m (material amplification ruled out)',
                   'unresolved': 'estimable cases that are none of dissociation, both_materially_rise, amp_ruled_out; split into '
                                 'amp material but belief band straddles m, and amplification neither established nor ruled out',
                   'scope': 'all 324 cases; positive_mixing mu>0 (288); zero_mixing mu=0 (36)',
                   'halfwidths': 'critical x stored SE; endpoint = 324 primary endpoint cases per metric; all_primary = 396 per metric incl. 72 mixing interactions'},
               'sanity': {'original_fixed_SE_dissociation_agreement_with_analysis_results_classifications': f'{agree}/{len(fx_cls)}',
                          'csv_reconciliation': csv_rec,
                          'critical_values': {k: {m: a['methods'][m]['critical'] for m in a['methods']} for k, a in analyses.items()}},
               'counts': counts, 'table3_and_mixing_interactions': table3,
               'reweight_mixing_interactions_48': interactions, 'original_cell_facts': facts}
    assert agree == len(fx_cls) and csv_rec['n_mismatches'] == 0, (agree, csv_rec)
    write_json(RESULTS_DIR / 'primary_studentized_summary.json', primary)

    ind = {'provenance': prov, **independent_margins(cases_by)}
    assert not ind['diagonal_vs_stored_tally_mismatches'], ind['diagonal_vs_stored_tally_mismatches']
    write_json(RESULTS_DIR / 'independent_margins.json', ind)

    rows = load_rows()
    m1_idx = {sj({k: c[k] for k in ('mu', 'q', 'beta_N', 'mode')}): c for c in cases_by[('original', 'fixed_SE')]}
    controls, recs_by_fam = build_controls(reg, None, rows, m1_idx, cases_by[('original', 'fixed_SE')])
    # registered supplement table check (within-control contexts qualifying under own fixed-SE bands at 0.02)
    supp = {'M5': (18, 54), 'M6': (18, 54), 'M7': (1, 36), 'M8': (18, 54), 'M9': (18, 54), 'M10': (0, 36), 'M11': (114, 336), 'M12': (18, 64)}
    check = {}
    for fam, (q, n) in supp.items():
        o = controls['families'][fam]['overall']
        check[fam] = {'expected': [q, n], 'found': [o['fixed_0.02']['qualifying'], o['contexts']]}
        assert check[fam]['expected'] == check[fam]['found'], (fam, check[fam])
    controls = {'provenance': prov, 'supplement_table_check_fixed_SE_0.02': check, **controls}
    write_json(RESULTS_DIR / 'controls_summary.json', controls)

    _, scen_tab = scenario_table()
    anchors = build_anchors(rows, reg, cases_by, scen_tab, analyses)
    mixmax = interior_mixing_maximum(rows, reg, scen_tab)
    write_json(RESULTS_DIR / 'supporting_and_estimand_anchors.json',
               {'provenance': prov, **anchors, 'intermediate_mixing_maximum_original': mixmax})
    print(f'done in {time.time() - t0:.1f}s')
    print('primary original fixed 0.02 total:', counts['original']['fixed_SE']['by_margin']['0.02']['all']['total'])
    print('primary original stud 0.02 total:', counts['original']['studentized']['by_margin']['0.02']['all']['total'])


if __name__ == '__main__':
    main()
