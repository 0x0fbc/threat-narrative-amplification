"""Read-only unified 12-family nominal Bonferroni-t and within-family comparator extraction.

Covers ALL 12 named inferential families (primary, supporting, M2, M3, M5-M12; M4 is descriptive):
  - Deterministic nominal Bonferroni-t multipliers across all 12 families;
  - Matched M1 reference counts under primary Bonferroni-t (4.671659) and studentized (5.176811);
  - Paired within-family control_minus_main_threat_effect summaries for M5-M12 (exact block counts:
    20 for M5-M10, 10 for M11-M12);
  - Explicit documentation that M2 and M3 have no registered control_minus_main contrasts, plus exact
    verification of the M2 direct (alpha_D=0.5) == M3 direct (D=0.5) alias (max diff 0.0).
"""
import sys
sys.dont_write_bytecode = True
import platform
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_common as ac

REV_SPEC = HERE / 'revision_specification.json'
OUT_JSON = ac.RESULTS_DIR / 'revision_unified_bonferroni_summary.json'

ALPHA = 0.05
FAMILIES_ORDERED = ('primary', 'supporting', 'M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11', 'M12')
CONTROL_FAMS = ('M2', 'M3', 'M5', 'M6', 'M7', 'M8', 'M9', 'M10', 'M11', 'M12')
M = 0.02


def rev_provenance(inputs, code):
    return {
        'specification': ac.rel(REV_SPEC),
        'specification_sha256': ac.sha256_file(REV_SPEC),
        'input_sha256': {ac.rel(p): ac.sha256_file(p) for p in inputs},
        'code_sha256': {ac.rel(p): ac.sha256_file(p) for p in code},
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scope': 'read-only unified 12-family deterministic nominal Bonferroni-t and within-family comparator extraction',
    }


def classify_pair(r_est, r_se, b_est, b_se, mult, m=M):
    r_lo = r_est - mult * r_se
    b_hi = b_est + mult * b_se
    diss = (r_lo > m) and (b_hi < m)
    dec = (r_lo > m) and (b_hi < 0.0)
    return diss, dec


def main():
    inputs = [ac.ANALYSIS_RESULTS, ac.ANALYSIS_PLAN, ac.DATASETS['original'],
              ac.RESULTS_DIR / 'controls_summary.json']
    code = [Path(__file__).resolve(), HERE / 'analysis_common.py']

    ar = ac.load_json(ac.ANALYSIS_RESULTS)
    oa = ac.load_json(ac.DATASETS['original'])
    cs = ac.load_json(ac.RESULTS_DIR / 'controls_summary.json')

    by_fam = defaultdict(list)
    for c in ar['contrasts']:
        by_fam[c['family']].append(c)
    assert set(by_fam.keys()) == set(FAMILIES_ORDERED)

    # 1. Unified 12-family table
    fam_table = {}
    for fam in FAMILIES_ORDERED:
        clist = by_fam[fam]
        blocks = sorted({int(c['graph_count']) for c in clist})
        assert len(blocks) == 1, (fam, blocks)
        n = blocks[0]
        df = n - 1
        n_total = len(clist)
        n_nonest = sum(1 for c in clist if c['status'] != 'estimated')
        n_struct_zero = sum(1 for c in clist if c.get('structurally_zero'))
        # m_estimable matches Table S3 convention: estimated and not structurally zero
        m_est = sum(1 for c in clist if c['status'] == 'estimated' and not c.get('structurally_zero'))
        bonf_t = float(ac.bonferroni_t(ALPHA, m_est, df))
        fixed_crit = float(ar['families'][fam]['critical_value'])
        if fam == 'primary':
            p_inf = float(cs['primary_family_infinite_studentized_probability']
                          ['exact_probability_resampled_studentized_max_is_infinite']['probability'])
            stud_crit = float(oa['methods']['studentized']['critical'])
        elif fam in cs['bonferroni_t_table']:
            bt = cs['bonferroni_t_table'][fam]
            assert bt['m_estimable'] == m_est and bt['blocks'] == n
            assert abs(bt['bonferroni_t_multiplier'] - bonf_t) < 1e-12
            p_inf = float(bt['exact_probability_resampled_studentized_max_is_infinite']['probability'])
            stud_crit = None
        else:
            # supporting family
            p_inf = None
            stud_crit = None
        fam_table[fam] = {
            'blocks': n,
            'df': df,
            'contrasts_total': n_total,
            'nonestimable': n_nonest,
            'structural_zeros': n_struct_zero,
            'm_estimable': m_est,
            'fixed_SE_critical': fixed_crit,
            'bonferroni_t_multiplier': bonf_t,
            'studentized_critical': stud_crit,
            'exact_prob_studentized_max_infinite': p_inf,
        }

    # 2. Index Original M1 324 endpoint contexts by (mu, q, beta_N, mode) for matched comparisons
    m1_bonf = fam_table['primary']['bonferroni_t_multiplier']
    m1_stud = fam_table['primary']['studentized_critical']
    m1_fixed = fam_table['primary']['fixed_SE_critical']
    m1_pairs = {}
    for e in oa['methods']['studentized']['estimates']:
        if e['kind'] != 'endpoint_threat_effect':
            continue
        cond = e['condition']
        key = (float(cond['mu']), float(cond['q']), float(cond['beta_N']), cond['mode'])
        m1_pairs.setdefault(key, {})[e['metric']] = (float(e['estimate']), float(e['standard_error']))
    assert len(m1_pairs) == 324

    # 3. For each control family M2, M3, M5-M12: within-control counts (fixed-SE & Bonf-t),
    #    matched M1 counts under ALL THREE M1 rules (fixed-SE, Bonf-t, studentized),
    #    and within-family control_minus_main_threat_effect summaries (M5-M12).
    controls_out = {}
    for fam in CONTROL_FAMS:
        clist = by_fam[fam]
        n = fam_table[fam]['blocks']
        bonf_crit = fam_table[fam]['bonferroni_t_multiplier']
        fixed_crit = fam_table[fam]['fixed_SE_critical']

        # Pair within-control endpoint contrasts
        within_kinds = {'endpoint_threat_effect', 'midpoint_threat_effect', 'within_control_threat_effect'}
        wc_pairs = {}
        cmm_list = []
        for c in clist:
            if c['kind'] in within_kinds:
                cond = c['condition']
                mode_key = cond['mode'] if 'mode' in cond else f"h={cond['h']}|main={cond['main_mode']}"
                main_mode = cond['main_mode'] if 'main_mode' in cond else cond['mode']
                key = (cond.get('setting', 'default'), float(cond['mu']), float(cond['q']),
                       float(cond['beta_N']), mode_key, main_mode)
                wc_pairs.setdefault(key, {})[c['metric']] = c
            elif c['kind'] == 'control_minus_main_threat_effect':
                cmm_list.append(c)
            else:
                raise ValueError((fam, c['kind']))

        # Compute within-control & matched M1 counts overall and by setting/mode
        def tally_keys(keys):
            res = {
                'tested': len(keys),
                'distinct_m1_contexts': len({(k[1], k[2], k[3], k[5]) for k in keys}),
                'fixed_SE': {'dissociation': 0, 'decrease': 0},
                'bonferroni_t': {'dissociation': 0, 'decrease': 0},
                'matched_m1_fixed_SE': {'dissociation': 0, 'decrease': 0},
                'matched_m1_bonferroni_t': {'dissociation': 0, 'decrease': 0},
                'matched_m1_studentized': {'dissociation': 0, 'decrease': 0},
            }
            for k in keys:
                rc, bc = wc_pairs[k]['share_rate'], wc_pairs[k]['mean_belief']
                for nm, mult in (('fixed_SE', fixed_crit), ('bonferroni_t', bonf_crit)):
                    if rc.get('structurally_zero') and bc.get('structurally_zero'):
                        d, dec = False, False
                    else:
                        d, dec = classify_pair(float(rc['estimate']), float(rc['standard_error']),
                                               float(bc['estimate']), float(bc['standard_error']), mult)
                    res[nm]['dissociation'] += int(d)
                    res[nm]['decrease'] += int(dec)
                mk = (k[1], k[2], k[3], k[5])
                r_m1, b_m1 = m1_pairs[mk]['share_rate'], m1_pairs[mk]['mean_belief']
                for nm, mult in (('matched_m1_fixed_SE', m1_fixed),
                                 ('matched_m1_bonferroni_t', m1_bonf),
                                 ('matched_m1_studentized', m1_stud)):
                    d, dec = classify_pair(r_m1[0], r_m1[1], b_m1[0], b_m1[1], mult)
                    res[nm]['dissociation'] += int(d)
                    res[nm]['decrease'] += int(dec)
            return res

        all_keys = sorted(wc_pairs.keys())
        overall = tally_keys(all_keys)
        # Reconcile fixed_SE, bonf_t, and matched_m1_fixed_SE with archived controls_summary.json!
        ref_ov = cs['families'][fam]['overall']
        assert overall['tested'] == ref_ov['contexts']
        assert overall['fixed_SE']['dissociation'] == ref_ov['fixed_0.02']['qualifying']
        assert overall['fixed_SE']['decrease'] == ref_ov['fixed_0.02']['amp_and_belief_decrease']
        assert overall['bonferroni_t']['dissociation'] == ref_ov['bonf_0.02']['qualifying']
        assert overall['bonferroni_t']['decrease'] == ref_ov['bonf_0.02']['amp_and_belief_decrease']
        assert overall['matched_m1_fixed_SE']['dissociation'] == ref_ov['matched_m1_0.02']['qualifying'], (fam, overall, ref_ov)
        assert overall['matched_m1_fixed_SE']['decrease'] == ref_ov['matched_m1_0.02']['amp_and_belief_decrease']

        # By setting/mode slice (matching Table S4)
        by_slice = {}
        settings = sorted({k[0] for k in all_keys})
        modes = sorted({k[4] for k in all_keys})
        for st in settings:
            for md in modes:
                sk = [k for k in all_keys if k[0] == st and k[4] == md]
                if sk:
                    by_slice[f'{st}|{md}'] = tally_keys(sk)

        # Within-family control_minus_main_threat_effect summary under nominal Bonferroni-t
        cmm_summary = {
            'has_registered_contrasts': len(cmm_list) > 0,
            'blocks_used': n if cmm_list else None,
            'total_contrasts': len(cmm_list),
            'structural_zeros': sum(1 for c in cmm_list if c.get('structurally_zero')),
        }
        if cmm_list:
            for metric in ('share_rate', 'mean_belief'):
                sub = [c for c in cmm_list if c['metric'] == metric]
                nz = [c for c in sub if not c.get('structurally_zero')]
                pos = neg = zc = 0
                ests = []
                los = []
                his = []
                for c in nz:
                    est, se = float(c['estimate']), float(c['standard_error'])
                    lo, hi = est - bonf_crit * se, est + bonf_crit * se
                    ests.append(est * 100.0)
                    los.append(lo * 100.0)
                    his.append(hi * 100.0)
                    if lo > 0.0:
                        pos += 1
                    elif hi < 0.0:
                        neg += 1
                    else:
                        zc += 1
                cmm_summary[metric] = {
                    'total': len(sub),
                    'non_structural_zero': len(nz),
                    'bonf_excludes_zero_total': pos + neg,
                    'bonf_strictly_positive': pos,
                    'bonf_strictly_negative': neg,
                    'bonf_straddles_zero': zc,
                    'estimate_range_pp': [float(min(ests)), float(max(ests))] if ests else None,
                    'bonf_band_envelope_pp': [float(min(los)), float(max(his))] if los else None,
                }
        controls_out[fam] = {
            'blocks': n,
            'fixed_SE_critical': fixed_crit,
            'bonferroni_t_multiplier': bonf_crit,
            'overall': overall,
            'by_slice': by_slice,
            'within_family_control_minus_main': cmm_summary,
        }

    # 4. Exact verification of M2 direct (alpha_D=0.5) == M3 direct (D=0.5) alias
    m2_d = {}
    m3_d = {}
    for c in by_fam['M2']:
        if c['condition'].get('mode') == 'direct' and c['condition'].get('setting') == 'alphaD_0.5':
            k = (float(c['condition']['mu']), float(c['condition']['q']), float(c['condition']['beta_N']), c['metric'])
            m2_d[k] = (float(c['estimate']), float(c['standard_error']))
    for c in by_fam['M3']:
        if c['condition'].get('mode') == 'direct':
            k = (float(c['condition']['mu']), float(c['condition']['q']), float(c['condition']['beta_N']), c['metric'])
            m3_d[k] = (float(c['estimate']), float(c['standard_error']))
    common = sorted(set(m2_d) & set(m3_d))
    assert len(common) == 48
    alias_check = {
        'description': 'Exact algebraic alias in direct mode: (alpha_D=0.5, D=1) in M2 == (alpha_D=1, D=0.5) in M3 because alpha_D * D = 0.5.',
        'contrasts_compared': len(common),
        'contexts_compared': len(common) // 2,
        'max_abs_estimate_diff': float(max(abs(m2_d[k][0] - m3_d[k][0]) for k in common)),
        'max_abs_se_diff': float(max(abs(m2_d[k][1] - m3_d[k][1]) for k in common)),
    }
    assert alias_check['max_abs_estimate_diff'] == 0.0 and alias_check['max_abs_se_diff'] == 0.0

    # 5. Supporting family nominal Bonferroni-t summary
    supp_c = by_fam['supporting']
    supp_bonf = fam_table['supporting']['bonferroni_t_multiplier']
    supp_by_metric = {}
    for metric in sorted({c['metric'] for c in supp_c}):
        sub = [c for c in supp_c if c['metric'] == metric]
        est_sub = [c for c in sub if c['status'] == 'estimated']
        nonest = len(sub) - len(est_sub)
        pos = sum(1 for c in est_sub if float(c['estimate']) - supp_bonf * float(c['standard_error']) > 0.0)
        neg = sum(1 for c in est_sub if float(c['estimate']) + supp_bonf * float(c['standard_error']) < 0.0)
        supp_by_metric[metric] = {
            'total': len(sub), 'estimated': len(est_sub), 'nonestimable_mu0': nonest,
            'bonf_positive': pos, 'bonf_negative': neg, 'bonf_straddles_zero': len(est_sub) - pos - neg,
        }

    payload = {
        'provenance': rev_provenance(inputs, code),
        'notes': {
            'bonferroni_t_caveat': (
                'Bonferroni-t is a deterministic nominal sensitivity relying on Gaussian marginal t_{n-1} pivots; '
                'it is not a distribution-free finite-sample simultaneous coverage guarantee for bounded/skewed/sparse '
                'cascade contrasts, and differing (n, m) yield differing multipliers and precision across families.'
            ),
            'within_family_rule': (
                'Formal control-vs.-main comparisons use the paired within-family control_minus_main_threat_effect '
                'contrasts in M5-M12 (20 blocks for M5-M10; 10 blocks for M11-M12). M2 and M3 have no registered '
                'control_minus_main contrasts.'
            ),
        },
        'families_12': fam_table,
        'supporting_bonferroni_summary': supp_by_metric,
        'controls': controls_out,
        'm2_m3_direct_alias_check': alias_check,
    }
    ac.write_json(OUT_JSON, payload)
    print(f'Wrote {ac.rel(OUT_JSON)}')
    for fam in CONTROL_FAMS:
        co = controls_out[fam]
        ov = co['overall']
        cmm = co['within_family_control_minus_main']
        cmm_str = (f"cmm(R={cmm['share_rate']['bonf_excludes_zero_total']}/{cmm['share_rate']['non_structural_zero']}, "
                   f"B={cmm['mean_belief']['bonf_excludes_zero_total']}/{cmm['mean_belief']['non_structural_zero']})") if cmm['has_registered_contrasts'] else 'no registered cmm'
        print(f"  {fam:4s} (n={co['blocks']:2d}, t={co['bonferroni_t_multiplier']:.4f}): "
              f"Bonf={ov['bonferroni_t']['dissociation']:3d}({ov['bonferroni_t']['decrease']:2d}) | "
              f"M1_Bonf={ov['matched_m1_bonferroni_t']['dissociation']:3d}({ov['matched_m1_bonferroni_t']['decrease']:2d}) | "
              f"M1_Stud={ov['matched_m1_studentized']['dissociation']:3d}({ov['matched_m1_studentized']['decrease']:2d}) | {cmm_str}")


if __name__ == '__main__':
    main()
