"""M4 fixed-w paired contrasts, same-beta_N M1-vs-M4 comparison, and M5/M6 cross-mixing
point differences. Descriptive; no new simulation and no new bands.

Run (inside replication/):
  .venv-core/bin/python -B analyses/extract_m4_and_controls_diffs.py
"""
import sys
sys.dont_write_bytecode = True
import itertools, time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from analysis_common import *

NB = 20                                   # matched blocks 0..19
ALLOC = ((0.0, 4.0), (0.5, 3.5), (1.0, 3.0), (2.5, 1.5))     # (beta_N, alpha_N), w = beta_N + alpha_N = 4
ANCH = (0.02, 0.15, 0.5)
ENDQ = (0.2, 0.8)
ACTIVE = ('direct', 'reweight', 'both')
SHARED = ('share_rate', 'exposure_rate', 'group0_share_rate', 'group1_share_rate', 'endogenous_sharers')
TOL = 1e-12


def stats(vec):
    v = np.asarray(vec, float)
    return {'mean': float(v.mean()), 'block_sd': float(v.std(ddof=1)), 'block_se': float(v.std(ddof=1) / np.sqrt(len(v)))}


def bvec(rows, sid, metric, nb=NB):
    return block_values(rows, sid, metric, nb)


def scen_ids(tab, beta, mu, q):
    """(D0 id, {mode: D1 id}) for allocation beta at (mu, q); beta=2.5 uses the M1 (w=4) scenarios."""
    if beta == 2.5:
        d0 = tab[('M1', mu, q, 2.5, 0.0, 'neither', 'default')]['id']
        d1 = {m: tab[('M1', mu, q, 2.5, 1.0, m, 'default')]['id'] for m in ACTIVE}
        src = 'M1'
    else:
        st = f'w4_beta_{beta:g}'
        d0 = tab[('M4', mu, q, beta, 0.0, 'neither', st)]['id']
        d1 = {m: tab[('M4', mu, q, beta, 1.0, m, st)]['id'] for m in ACTIVE}
        src = 'M4'
    return d0, d1, src


def m1_ids(tab, beta, mu, q):
    d0 = tab[('M1', mu, q, beta, 0.0, 'neither', 'default')]['id']
    return d0, {m: tab[('M1', mu, q, beta, 1.0, m, 'default')]['id'] for m in ACTIVE}


def build_m4(rows, tab):
    cells = []
    max_dR_alloc = 0.0           # across allocations, per block
    max_dR_alloc_mean = 0.0
    for mu, q, mode in itertools.product(ANCH, ENDQ, ACTIVE):
        per = {}
        for beta, alpha in ALLOC:
            d0, d1, src = scen_ids(tab, beta, mu, q)
            R0, R1 = bvec(rows, d0, 'share_rate'), bvec(rows, d1[mode], 'share_rate')
            B0, B1 = bvec(rows, d0, 'mean_belief'), bvec(rows, d1[mode], 'mean_belief')
            per[beta] = {'allocation': {'beta_N': beta, 'alpha_N': alpha, 'w': beta + alpha, 'source_family': src},
                         'scenario_ids': {'D0': d0, 'D1': d1[mode]},
                         'delta_R': stats(R1 - R0), 'delta_B': stats(B1 - B0),
                         'D0_levels': {'R': float(R0.mean()), 'B': float(B0.mean()), 'exposure_rate': float(bvec(rows, d0, 'exposure_rate').mean()),
                                       'B_A': float(bvec(rows, d0, 'group0_mean_belief').mean()), 'B_B': float(bvec(rows, d0, 'group1_mean_belief').mean())},
                         'D1_levels': {'R': float(R1.mean()), 'B': float(B1.mean()), 'exposure_rate': float(bvec(rows, d1[mode], 'exposure_rate').mean()),
                                       'B_A': float(bvec(rows, d1[mode], 'group0_mean_belief').mean()), 'B_B': float(bvec(rows, d1[mode], 'group1_mean_belief').mean())},
                         '_dR_vec': R1 - R0}
        ref = per[2.5]['_dR_vec']
        for beta in per:
            max_dR_alloc = max(max_dR_alloc, float(np.max(np.abs(per[beta]['_dR_vec'] - ref))))
            max_dR_alloc_mean = max(max_dR_alloc_mean, abs(per[beta]['delta_R']['mean'] - per[2.5]['delta_R']['mean']))
        for beta in per:
            per[beta]['delta_R_minus_beta2.5_allocation'] = float(per[beta]['delta_R']['mean'] - per[2.5]['delta_R']['mean'])
            per[beta]['delta_B_minus_beta2.5_allocation'] = float(per[beta]['delta_B']['mean'] - per[2.5]['delta_B']['mean'])
            del per[beta]['_dR_vec']
        cells.append({'mu': mu, 'q': q, 'mode': mode, 'allocations': {f'beta_N={b:g}': per[b] for b in per}})
    # raw-row structural check: M4 shared quantities identical to M1 beta=2.5 reference rows
    raw = {k: 0.0 for k in SHARED}
    n_rows = 0
    for mu, q in itertools.product(ANCH, ENDQ):
        for beta in (0.0, 0.5, 1.0):
            st = f'w4_beta_{beta:g}'
            for D, mode in ((0.0, 'neither'), (1.0, 'direct'), (1.0, 'reweight'), (1.0, 'both')):
                s4 = tab[('M4', mu, q, beta, D, mode, st)]
                s1 = tab[('M1', mu, q, 2.5, D, mode, 'default')]
                assert s4['reference_id'] == s1['id']
                for g in range(NB):
                    for d in range(2):
                        n_rows += 1
                        for k in SHARED:
                            raw[k] = max(raw[k], abs(rows[(s4['id'], g, d)][k] - rows[(s1['id'], g, d)][k]))
    return cells, {'max_abs_block_delta_R_difference_across_allocations': max_dR_alloc,
                   'max_abs_mean_delta_R_difference_across_allocations': max_dR_alloc_mean,
                   'tolerance': TOL, 'proposition4_invariance_pass': bool(max_dR_alloc < TOL),
                   'raw_row_max_abs_difference_M4_vs_M1_reference': raw, 'raw_rows_compared': n_rows,
                   'contexts': len(cells)}


def build_same_beta(rows, tab):
    out = []
    spread = []
    for beta, mu, q, mode in itertools.product((0.0, 0.5, 1.0), ANCH, ENDQ, ACTIVE):
        a0, a1 = m1_ids(tab, beta, mu, q)
        b0, b1, _ = scen_ids(tab, beta, mu, q)
        row = {'beta_N': beta, 'mu': mu, 'q': q, 'mode': mode, 'M1_w': beta + 1.5, 'M4_w': 4.0}
        for met, lab in (('share_rate', 'R'), ('mean_belief', 'B')):
            m1 = bvec(rows, a1[mode], met) - bvec(rows, a0, met)
            m4 = bvec(rows, b1[mode], met) - bvec(rows, b0, met)
            d = m4 - m1
            row[f'delta_{lab}_M1'] = stats(m1)
            row[f'delta_{lab}_M4'] = stats(m4)
            row[f'delta_{lab}_M4_minus_M1'] = stats(d)
            row[f'delta_{lab}_M4_minus_M1']['paired_t_descriptive'] = (float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
                                                                         if d.std(ddof=1) > 0 else None)
        out.append(row)
    summ = {}
    for lab in ('R', 'B'):
        key = f'delta_{lab}_M4_minus_M1'
        for beta in (0.0, 0.5, 1.0):
            sub = [r[key]['mean'] for r in out if r['beta_N'] == beta]
            summ[f'{lab}|beta_N={beta:g}'] = {'min': min(sub), 'max': max(sub), 'mean': float(np.mean(sub)), 'n_cells': len(sub),
                                              'n_positive': sum(x > 0 for x in sub), 'n_negative': sum(x < 0 for x in sub)}
        for mode in ACTIVE:
            sub = [r[key]['mean'] for r in out if r['mode'] == mode]
            summ[f'{lab}|mode={mode}'] = {'min': min(sub), 'max': max(sub), 'mean': float(np.mean(sub)), 'n_cells': len(sub)}
    return out, summ


def build_cross_mixing(rows, reg):
    idx = {}
    for c in reg['contrasts']:
        cond = c['condition']
        if c['family'] == 'primary' and c['kind'] == 'endpoint_threat_effect':
            idx[('M1', c['metric'], cond['mu'], cond['q'], cond['beta_N'], cond['mode'])] = c
        elif c['family'] in ('M5', 'M6') and c['kind'] == 'within_control_threat_effect':
            idx[(c['family'], c['metric'], cond['mu'], cond['q'], cond['beta_N'], cond['mode'])] = c
    out = {}
    for fam in ('M5', 'M6'):
        cells = []
        for q, beta, mode in itertools.product(ENDQ, (0.0, 1.0, 2.5), ACTIVE):
            cell = {'q': q, 'beta_N': beta, 'mode': mode, 'metrics': {}}
            for met, lab in (('share_rate', 'R'), ('mean_belief', 'B')):
                vec = {}
                for src in (fam, 'M1'):
                    for mu in ANCH:
                        c = idx[(src, met, mu, q, beta, mode)]
                        vec[(src, mu)] = contrast_block_vector(rows, c, NB)
                m = {'levels_delta_by_mu': {src: {f'{mu:g}': stats(vec[(src, mu)]) for mu in ANCH} for src in (fam, 'M1')}}
                diffs = {}
                for lo, hi in ((0.02, 0.15), (0.15, 0.5), (0.02, 0.5)):
                    ctrl = vec[(fam, hi)] - vec[(fam, lo)]
                    main = vec[('M1', hi)] - vec[('M1', lo)]
                    diffs[f'{lo:g}->{hi:g}'] = {fam: stats(ctrl), 'M1_blocks_0_19': stats(main), f'{fam}_minus_M1': stats(ctrl - main)}
                m['cross_mixing_point_differences'] = diffs
                cell['metrics'][lab] = m
            cells.append(cell)
        summ = {}
        for lab in ('R', 'B'):
            for iv in ('0.02->0.15', '0.15->0.5', '0.02->0.5'):
                ctrl = [c['metrics'][lab]['cross_mixing_point_differences'][iv][fam]['mean'] for c in cells]
                main = [c['metrics'][lab]['cross_mixing_point_differences'][iv]['M1_blocks_0_19']['mean'] for c in cells]
                dd = [a - b for a, b in zip(ctrl, main)]
                summ[f'{lab}|{iv}'] = {'control_min': min(ctrl), 'control_max': max(ctrl), 'M1_min': min(main), 'M1_max': max(main),
                                       'control_minus_M1_min': min(dd), 'control_minus_M1_max': max(dd), 'n_cells': len(cells),
                                       'cells_same_sign_as_M1': sum((a > 0) == (b > 0) for a, b in zip(ctrl, main)),
                                       'cells_control_positive': sum(a > 0 for a in ctrl), 'cells_M1_positive': sum(b > 0 for b in main)}
        out[fam] = {'cells': cells, 'summary': summ}
    return out


def main():
    t0 = time.time()
    code = [Path(__file__), PB / 'analysis_common.py']
    inputs = [ANALYSIS_RESULTS, EXECUTION_PLAN, MAIN_RESULTS]
    prov = provenance(inputs, code)
    reg = load_json(ANALYSIS_RESULTS)
    _, tab = scenario_table()
    rows = load_rows(modules={'M1', 'M4', 'M5', 'M6'})
    m4, check = build_m4(rows, tab)
    same, same_summ = build_same_beta(rows, tab)
    cross = build_cross_mixing(rows, reg)
    out = {'provenance': prov,
           'definitions': {
               'pairing': 'Each allocation (beta_N, alpha_N) with its OWN D=0 (neither) baseline; graph blocks 0..19, draws 0..1; block = mean of two draws; '
                          'beta_N=2.5 (alpha_N=1.5) is the matched M1 scenario on blocks 0..19; SE = block SD (ddof=1)/sqrt(20).',
               'estimand_status': 'Descriptive paired contrasts in the synthetic model; no family-wise bands are attached.',
               'proposition4_check': 'Delta R should not depend on the allocation of a fixed total relay weight w; checked per block and in the mean.',
               'same_beta_comparison': 'M4 (w=4) minus M1 (w=beta_N+1.5) at beta_N in {0,0.5,1.0}; paired by block on blocks 0..19.',
               'cross_mixing': 'Point differences of Delta X across mu (M5, M6 vs M1 on blocks 0..19); paired block SD/SE are descriptive only.'},
           'm4_fixed_w_contrasts': m4, 'proposition4_check': check,
           'same_beta_M1_vs_M4': {'cells': same, 'summary': same_summ},
           'm5_m6_cross_mixing': cross}
    write_json(RESULTS_DIR / 'm4_fixed_w_contrasts.json', out)
    print(f'done in {time.time() - t0:.1f}s')
    print(check)
    print(same_summ)


if __name__ == '__main__':
    main()
