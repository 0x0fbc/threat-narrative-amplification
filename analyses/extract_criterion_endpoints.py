"""Read-only extraction of criterion-level effect sizes, simultaneous band endpoints,
and flat per-context / mixing-interaction CSVs across all three M1 samples and three band rules.

Reads only archived files under work/ and analyses/results/. Writes under analyses/results/.
Does not re-bootstrap; uses archived estimates, standard errors, fixed-SE and studentized critical
values, plus the exact two-sided nominal Bonferroni-t multiplier for (df=29, m=792).
"""
import sys
sys.dont_write_bytecode = True
import csv
import json
import math
import platform
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_common as ac

REV_SPEC = HERE / 'revision_specification.json'
OUT_JSON = ac.RESULTS_DIR / 'revision_criterion_endpoints_summary.json'
OUT_CTX_CSV = ac.RESULTS_DIR / 'primary_324_contexts_all_bands.csv'
OUT_MIX_CSV = ac.RESULTS_DIR / 'primary_144_mixing_interactions_all_bands.csv'

ALPHA = 0.05
PRIMARY_M = 792
PRIMARY_DF = 29
BONF_MULT = ac.bonferroni_t(ALPHA, PRIMARY_M, PRIMARY_DF)
IND_MARGINS = (0.01, 0.02, 0.05)


def rev_provenance(inputs, code):
    return {
        'specification': ac.rel(REV_SPEC),
        'specification_sha256': ac.sha256_file(REV_SPEC),
        'input_sha256': {ac.rel(p): ac.sha256_file(p) for p in inputs},
        'code_sha256': {ac.rel(p): ac.sha256_file(p) for p in code},
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scope': 'read-only extraction from archived primary M1 analyses',
    }


def build_contexts_and_interactions(analysis):
    """Build 324 paired endpoint contexts and 144 mixing-interaction records with all 3 band rules."""
    m_fixed = analysis['methods']['fixed_SE']
    m_stud = analysis['methods']['studentized']
    crit = {
        'fixed_SE': float(m_fixed['critical']),
        'bonferroni_t': float(BONF_MULT),
        'studentized': float(m_stud['critical']),
    }
    est_fixed = {e['id']: e for e in m_fixed['estimates']}
    est_stud = {e['id']: e for e in m_stud['estimates']}
    assert len(est_fixed) == PRIMARY_M and len(est_stud) == PRIMARY_M

    by_cond = {}
    interactions = []
    for cid, ef in est_fixed.items():
        es = est_stud[cid]
        assert ef['estimate'] == es['estimate'] and ef['standard_error'] == es['standard_error']
        est = float(ef['estimate'])
        se = float(ef['standard_error'])
        bands = {
            'fixed_SE': (float(ef['lower']), float(ef['upper'])),
            'bonferroni_t': (est - BONF_MULT * se, est + BONF_MULT * se),
            'studentized': (float(es['lower']), float(es['upper'])),
        }
        # Verify stored endpoints agree with est +/- crit*se within 1e-15
        for nm in ('fixed_SE', 'studentized'):
            lo, hi = bands[nm]
            assert abs(lo - (est - crit[nm] * se)) < 1e-15
            assert abs(hi - (est + crit[nm] * se)) < 1e-15

        if ef['kind'] == 'endpoint_threat_effect':
            c = ef['condition']
            key = (c['mode'], float(c['beta_N']), float(c['q']), float(c['mu']))
            by_cond.setdefault(key, {'condition': c})[ef['metric']] = {
                'id': cid,
                'estimate': est,
                'se': se,
                'bands': bands,
            }
        elif ef['kind'] == 'difference_in_threat_effect_by_mixing':
            c = ef['condition']
            interactions.append({
                'contrast_id': cid,
                'metric': ef['metric'],
                'mode': c['mode'],
                'beta_N': float(c['beta_N']),
                'q': float(c['q']),
                'mu_low': float(c['mu_low']),
                'mu_high': float(c['mu_high']),
                'estimate': est,
                'se': se,
                'bands': bands,
            })
        else:
            raise ValueError(f'unexpected kind: {ef["kind"]}')

    assert len(by_cond) == 324 and len(interactions) == 144
    contexts = []
    for key in sorted(by_cond):
        mode, beta_N, q, mu = key
        rec = by_cond[key]
        assert 'share_rate' in rec and 'mean_belief' in rec
        contexts.append({
            'mode': mode,
            'beta_N': beta_N,
            'q': q,
            'mu': mu,
            'R': rec['share_rate'],
            'B': rec['mean_belief'],
        })
    interactions.sort(key=lambda r: (r['metric'], r['mode'], r['beta_N'], r['q'], r['mu_low'], r['mu_high']))
    return crit, contexts, interactions


def eval_flags(ctx, method, delta_R, delta_B, approx_inclusive=True):
    r_lo, r_hi = ctx['R']['bands'][method]
    b_lo, b_hi = ctx['B']['bands'][method]
    mat_amp = r_lo > delta_R
    no_mat_b = b_hi < delta_B
    diss = mat_amp and no_mat_b
    both_rise = mat_amp and (b_lo > delta_B)
    ruled_out = r_hi <= delta_R
    if approx_inclusive:
        approx_eq = (b_lo >= -delta_B) and (b_hi <= delta_B)
    else:
        approx_eq = (b_lo > -delta_B) and (b_hi < delta_B)
    approx_eq_joint = mat_amp and approx_eq
    b_dec = b_hi < 0.0
    b_dec_joint = mat_amp and b_dec
    if diss:
        cls4 = 'dissociation'
    elif both_rise:
        cls4 = 'both_materially_rise'
    elif ruled_out:
        cls4 = 'amp_ruled_out'
    else:
        cls4 = 'unresolved'
    unres_amp_mat = (cls4 == 'unresolved') and mat_amp
    unres_amp_strad = (cls4 == 'unresolved') and (not mat_amp)
    return {
        'material_amplification': mat_amp,
        'no_material_belief_increase': no_mat_b,
        'joint_dissociation': diss,
        'dissoc_belief_decrease': diss and b_dec,
        'dissoc_belief_straddles_zero': diss and (b_lo <= 0.0 <= b_hi),
        'dissoc_belief_positive_below_margin': diss and (b_lo > 0.0) and no_mat_b,
        'approx_equiv_standalone': approx_eq,
        'approx_equiv_joint': approx_eq_joint,
        'belief_decrease_standalone': b_dec,
        'belief_decrease_joint': b_dec_joint,
        'belief_decrease_joint_overlapping_approx_equiv': b_dec_joint and approx_eq,
        'belief_decrease_joint_not_approx_equiv': b_dec_joint and (b_lo < -delta_B),
        'belief_decrease_joint_entire_band_below_neg_margin': b_dec_joint and (b_hi < -delta_B),
        'belief_decrease_joint_straddles_neg_margin': b_dec_joint and (b_lo < -delta_B) and (b_hi >= -delta_B),
        'both_materially_rise': both_rise,
        'amp_ruled_out': ruled_out,
        'unresolved': cls4 == 'unresolved',
        'unresolved_amp_material_belief_straddles': unres_amp_mat,
        'unresolved_amp_straddles': unres_amp_strad,
        'class_4': cls4,
    }


def subset_stats(sub, method, denom):
    n = len(sub)
    if n == 0:
        return {'count': 0, 'denominator': denom, 'fraction': 0.0, 'R_pp': None, 'B_pp': None}

    def metric_block(mkey):
        ests = np.array([c[mkey]['estimate'] * 100.0 for c in sub], dtype=float)
        los = np.array([c[mkey]['bands'][method][0] * 100.0 for c in sub], dtype=float)
        his = np.array([c[mkey]['bands'][method][1] * 100.0 for c in sub], dtype=float)
        i_min_lo = int(np.argmin(los))
        i_max_lo = int(np.argmax(los))
        i_min_hi = int(np.argmin(his))
        i_max_hi = int(np.argmax(his))

        def loc(idx):
            c = sub[idx]
            return {
                'contrast_id': c[mkey]['id'],
                'mode': c['mode'], 'beta_N': c['beta_N'], 'q': c['q'], 'mu': c['mu'],
                'estimate_pp': float(ests[idx]),
                'lower_pp': float(los[idx]),
                'upper_pp': float(his[idx]),
            }

        return {
            'estimate_median_pp': float(np.median(ests)),
            'estimate_min_pp': float(ests.min()),
            'estimate_max_pp': float(ests.max()),
            'band_envelope_pp': [float(los.min()), float(his.max())],
            'lower_min_pp': float(los.min()),
            'lower_max_pp': float(los.max()),
            'upper_min_pp': float(his.min()),
            'upper_max_pp': float(his.max()),
            'attaining_lower_min': loc(i_min_lo),
            'attaining_lower_max': loc(i_max_lo),
            'attaining_upper_min': loc(i_min_hi),
            'attaining_upper_max': loc(i_max_hi),
        }

    return {
        'count': n,
        'denominator': denom,
        'fraction': n / denom if denom else 0.0,
        'R_pp': metric_block('R'),
        'B_pp': metric_block('B'),
    }


CRITERIA_ORDER = (
    'all_contexts',
    'material_amplification',
    'no_material_belief_increase',
    'joint_dissociation',
    'dissoc_belief_decrease',
    'dissoc_belief_straddles_zero',
    'dissoc_belief_positive_below_margin',
    'approx_equiv_standalone',
    'approx_equiv_joint',
    'belief_decrease_joint',
    'belief_decrease_joint_overlapping_approx_equiv',
    'belief_decrease_joint_not_approx_equiv',
    'belief_decrease_joint_entire_band_below_neg_margin',
    'belief_decrease_joint_straddles_neg_margin',
    'belief_decrease_standalone',
    'both_materially_rise',
    'amp_ruled_out',
    'unresolved',
    'unresolved_amp_material_belief_straddles',
    'unresolved_amp_straddles',
)


def summarize_scope(contexts, method, delta_R, delta_B, approx_inclusive=True):
    denom = len(contexts)
    flagged = [(c, eval_flags(c, method, delta_R, delta_B, approx_inclusive=approx_inclusive)) for c in contexts]
    out = {}
    for cname in CRITERIA_ORDER:
        if cname == 'all_contexts':
            sub = [c for c, _ in flagged]
        else:
            sub = [c for c, f in flagged if f[cname]]
        out[cname] = subset_stats(sub, method, denom)
    # Partition invariants
    assert (out['joint_dissociation']['count'] + out['both_materially_rise']['count']
            + out['amp_ruled_out']['count'] + out['unresolved']['count']) == denom
    assert (out['dissoc_belief_decrease']['count'] + out['dissoc_belief_straddles_zero']['count']
            + out['dissoc_belief_positive_below_margin']['count']) == out['joint_dissociation']['count']
    assert (out['belief_decrease_joint_overlapping_approx_equiv']['count']
            + out['belief_decrease_joint_not_approx_equiv']['count']) == out['belief_decrease_joint']['count']
    assert (out['belief_decrease_joint_entire_band_below_neg_margin']['count']
            + out['belief_decrease_joint_straddles_neg_margin']['count']) == out['belief_decrease_joint_not_approx_equiv']['count']
    assert (out['unresolved_amp_material_belief_straddles']['count']
            + out['unresolved_amp_straddles']['count']) == out['unresolved']['count']
    return out


def summarize_interactions(interactions, method):
    out = {}
    for metric in ('share_rate', 'mean_belief'):
        sub = [r for r in interactions if r['metric'] == metric]
        pos = [r for r in sub if r['bands'][method][0] > 0.0]
        neg = [r for r in sub if r['bands'][method][1] < 0.0]
        zero = [r for r in sub if r['bands'][method][0] <= 0.0 <= r['bands'][method][1]]
        assert len(pos) + len(neg) + len(zero) == len(sub) == 72

        def grp(items):
            if not items:
                return {'count': 0, 'estimate_median_pp': None, 'estimate_range_pp': None, 'band_envelope_pp': None}
            ests = np.array([r['estimate'] * 100.0 for r in items], dtype=float)
            los = np.array([r['bands'][method][0] * 100.0 for r in items], dtype=float)
            his = np.array([r['bands'][method][1] * 100.0 for r in items], dtype=float)
            return {
                'count': len(items),
                'estimate_median_pp': float(np.median(ests)),
                'estimate_range_pp': [float(ests.min()), float(ests.max())],
                'band_envelope_pp': [float(los.min()), float(his.max())],
            }

        out[metric] = {
            'all_72': grp(sub),
            'strictly_positive': grp(pos),
            'strictly_negative': grp(neg),
            'straddles_zero': grp(zero),
        }
    return out


def main():
    inputs = [ac.DATASETS['original'], ac.DATASETS['confirmation_91'], ac.DATASETS['confirmation_92'],
              ac.RESULTS_DIR / 'independent_margins.json']
    code = [Path(__file__).resolve(), HERE / 'analysis_common.py']

    ind_ref = ac.load_json(ac.RESULTS_DIR / 'independent_margins.json')

    summary = {
        'provenance': rev_provenance(inputs, code),
        'notes': {
            'envelope_interpretation': (
                'Band envelope [min(lower), max(upper)] is a descriptive cross-context range whose lower '
                'and upper endpoints may come from different grid cells; it is not a confidence interval for the median.'
            ),
            'bonferroni_t_scope': (
                'Deterministic nominal Bonferroni-t multiplier t_{df=29, 1 - 0.05/(2*792)} = '
                f'{BONF_MULT:.9f}. Exact marginal coverage requires independent Gaussian block means; '
                'this is a deterministic nominal sensitivity, not a distribution-free finite-sample guarantee.'
            ),
            'coupled_vs_independent_inequalities': (
                'Coupled-margin approximate belief equivalence uses inclusive bounds (-delta <= L_B and U_B <= delta) '
                'matching stored analysis.json; independent (delta_R, delta_B) uses strict bounds (-delta_B < L_B and U_B < delta_B) '
                'matching independent_margins.json. Both conventions are checked for ties.'
            ),
            'mixing_interactions_scope': (
                'The 144 mixing-interaction contrasts (72 DeltaDelta R, 72 DeltaDelta B) belong to the same 792-contrast '
                'primary family and are classified by sign relative to zero (never counted as endpoint contexts or evaluated against endpoint margins).'
            ),
        },
        'critical_values': {},
        'inclusive_vs_strict_approx_ties': 0,
        'datasets': {},
        'independent_margins_summary': {},
        'mixing_interactions_144': {},
    }

    ctx_rows = []
    mix_rows = []
    tie_count = 0

    for ds in ('original', 'confirmation_91', 'confirmation_92'):
        analysis = ac.load_json(ac.DATASETS[ds])
        crit, contexts, interactions = build_contexts_and_interactions(analysis)
        summary['critical_values'][ds] = crit
        summary['datasets'][ds] = {}
        summary['independent_margins_summary'][ds] = {}
        summary['mixing_interactions_144'][ds] = {}

        # Verify inclusive vs strict ties on all margins & methods
        for method in ('studentized', 'bonferroni_t', 'fixed_SE'):
            summary['datasets'][ds][method] = {'by_coupled_margin': {}}
            summary['mixing_interactions_144'][ds][method] = summarize_interactions(interactions, method)
            for m in IND_MARGINS:
                mkey = f'{m:.2f}'
                for c in contexts:
                    f_inc = eval_flags(c, method, m, m, approx_inclusive=True)
                    f_str = eval_flags(c, method, m, m, approx_inclusive=False)
                    if f_inc['approx_equiv_standalone'] != f_str['approx_equiv_standalone']:
                        tie_count += 1
                scope_dict = {}
                for sc_name, sc_list in (
                    ('all', contexts),
                    ('positive_mixing', [c for c in contexts if c['mu'] > 0.0]),
                    ('zero_mixing', [c for c in contexts if c['mu'] == 0.0]),
                ):
                    by_mode = {}
                    for mode in ac.MODES:
                        by_mode[mode] = summarize_scope([c for c in sc_list if c['mode'] == mode], method, m, m, approx_inclusive=True)
                    scope_dict[sc_name] = {
                        'total': summarize_scope(sc_list, method, m, m, approx_inclusive=True),
                        'by_mode': by_mode,
                    }
                summary['datasets'][ds][method]['by_coupled_margin'][mkey] = scope_dict

            # Independent (delta_R, delta_B) grid
            ind_out = {}
            for dR in IND_MARGINS:
                for dB in IND_MARGINS:
                    pkey = f'deltaR={dR:g}|deltaB={dB:g}'
                    st = summarize_scope(contexts, method, dR, dB, approx_inclusive=False)
                    ind_out[pkey] = {
                        k: st[k] for k in (
                            'material_amplification', 'approx_equiv_standalone',
                            'joint_dissociation', 'approx_equiv_joint', 'belief_decrease_joint'
                        )
                    }
                    # Cross-check against archived independent_margins.json for fixed_SE & studentized
                    if method in ('fixed_SE', 'studentized'):
                        ref = ind_ref['datasets'][ds][method][pkey]['all']['total']
                        assert st['material_amplification']['count'] == ref['material_amplification']
                        assert st['approx_equiv_standalone']['count'] == ref['approx_equivalence_standalone']
                        assert st['joint_dissociation']['count'] == ref['joint_dissociation']
                        assert st['approx_equiv_joint']['count'] == ref['joint_and_approx_equivalence']
                        assert st['belief_decrease_joint']['count'] == ref['joint_and_belief_decrease']
            summary['independent_margins_summary'][ds][method] = ind_out

        # Flat CSV rows: 324 per sample
        for c in contexts:
            row = {
                'sample': ds,
                'R_contrast_id': c['R']['id'],
                'B_contrast_id': c['B']['id'],
                'mode': c['mode'],
                'beta_N': c['beta_N'],
                'q': c['q'],
                'mu': c['mu'],
                'R_estimate': f"{c['R']['estimate']:.12f}",
                'R_se': f"{c['R']['se']:.12f}",
                'B_estimate': f"{c['B']['estimate']:.12f}",
                'B_se': f"{c['B']['se']:.12f}",
            }
            for method, tag in (('fixed_SE', 'fixed'), ('bonferroni_t', 'bonf'), ('studentized', 'stud')):
                r_lo, r_hi = c['R']['bands'][method]
                b_lo, b_hi = c['B']['bands'][method]
                row[f'R_lo_{tag}'] = f'{r_lo:.12f}'
                row[f'R_hi_{tag}'] = f'{r_hi:.12f}'
                row[f'B_lo_{tag}'] = f'{b_lo:.12f}'
                row[f'B_hi_{tag}'] = f'{b_hi:.12f}'
                for m in IND_MARGINS:
                    mtag = str(m).replace('.', 'p')
                    fl = eval_flags(c, method, m, m, approx_inclusive=True)
                    row[f'cls4_{tag}_m{mtag}'] = fl['class_4']
                    row[f'dissoc_{tag}_m{mtag}'] = int(fl['joint_dissociation'])
                    row[f'approx_eq_stand_{tag}_m{mtag}'] = int(fl['approx_equiv_standalone'])
                    row[f'approx_eq_joint_{tag}_m{mtag}'] = int(fl['approx_equiv_joint'])
                    row[f'bdec_joint_{tag}_m{mtag}'] = int(fl['belief_decrease_joint'])
                    row[f'bdec_stand_{tag}_m{mtag}'] = int(fl['belief_decrease_standalone'])
                # Independent (delta_R, delta_B) joint dissociation flags
                for dR in IND_MARGINS:
                    for dB in IND_MARGINS:
                        if dR == dB:
                            continue
                        fl = eval_flags(c, method, dR, dB, approx_inclusive=False)
                        rtag = str(dR).replace('.', 'p')
                        btag = str(dB).replace('.', 'p')
                        row[f'ind_dissoc_{tag}_r{rtag}_b{btag}'] = int(fl['joint_dissociation'])
                        row[f'ind_eqjoint_{tag}_r{rtag}_b{btag}'] = int(fl['approx_equiv_joint'])
                        row[f'ind_bdecjoint_{tag}_r{rtag}_b{btag}'] = int(fl['belief_decrease_joint'])
            ctx_rows.append(row)

        # Flat CSV rows: 144 mixing interactions per sample
        for r in interactions:
            row = {
                'sample': ds,
                'contrast_id': r['contrast_id'],
                'metric': r['metric'],
                'mode': r['mode'],
                'beta_N': r['beta_N'],
                'q': r['q'],
                'mu_low': r['mu_low'],
                'mu_high': r['mu_high'],
                'estimate': f"{r['estimate']:.12f}",
                'se': f"{r['se']:.12f}",
            }
            for method, tag in (('fixed_SE', 'fixed'), ('bonferroni_t', 'bonf'), ('studentized', 'stud')):
                lo, hi = r['bands'][method]
                row[f'lo_{tag}'] = f'{lo:.12f}'
                row[f'hi_{tag}'] = f'{hi:.12f}'
                row[f'sign_{tag}'] = 'positive' if lo > 0.0 else ('negative' if hi < 0.0 else 'straddles_zero')
            mix_rows.append(row)

    summary['inclusive_vs_strict_approx_ties'] = tie_count
    assert len(ctx_rows) == 972 and len(mix_rows) == 432

    ac.write_json(OUT_JSON, summary)
    with open(OUT_CTX_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(ctx_rows[0].keys()))
        w.writeheader()
        w.writerows(ctx_rows)
    with open(OUT_MIX_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(mix_rows[0].keys()))
        w.writeheader()
        w.writerows(mix_rows)
    print(f'Wrote {ac.rel(OUT_JSON)}, {ac.rel(OUT_CTX_CSV)} ({len(ctx_rows)} rows), '
          f'{ac.rel(OUT_MIX_CSV)} ({len(mix_rows)} rows); ties={tie_count}')


if __name__ == '__main__':
    main()
