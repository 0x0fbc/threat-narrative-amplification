"""Read-only realized-graph, seed-placement, realized-diffusion, and block-influence diagnostics.

Deterministically reconstructs and SHA-256-verifies all 930 graphs and 420 populations recorded in
graph_provenance.json across Original (M1, M6 degree-preserving chains, M11 N/k variants), Fresh 91,
and Fresh 92; audits zero-endogenous-sharing and zero-receiving-community-amplification runs; runs
whole-block isolate-exclusion bootstrap and leave-one-block-out / median / trimmed-mean stability checks.
"""
import sys
sys.dont_write_bytecode = True
import json
import platform
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'band_calibration'))
import analysis_common as ac
import bands

sys.path.insert(0, str(ac.STUDY))
import networks
import population as popmod
import runner

REV_SPEC = HERE / 'revision_specification.json'
OUT_JSON = ac.RESULTS_DIR / 'revision_graph_and_block_diagnostics.json'

PROV_FILES = {
    'original': ac.STUDY / 'main' / 'graph_provenance.json',
    'confirmation_91': ac.STATS / 'confirmation_91' / 'graph_provenance.json',
    'confirmation_92': ac.STATS / 'confirmation_92' / 'graph_provenance.json',
}
RESULT_FILES = {
    'original': ac.MAIN_RESULTS,
    'confirmation_91': ac.STATS / 'confirmation_91' / 'results.jsonl',
    'confirmation_92': ac.STATS / 'confirmation_92' / 'results.jsonl',
}
BLOCK_MATRICES = {
    'original': ac.STATS / 'original_sensitivity' / 'primary_block_matrix.npy',
    'confirmation_91': ac.STATS / 'confirmation_91' / 'primary_block_matrix.npy',
    'confirmation_92': ac.STATS / 'confirmation_92' / 'primary_block_matrix.npy',
}
FAMILY_INT = {'original': 10, 'confirmation_91': 91, 'confirmation_92': 92}


def rev_provenance(inputs, code):
    return {
        'specification': ac.rel(REV_SPEC),
        'specification_sha256': ac.sha256_file(REV_SPEC),
        'input_sha256': {ac.rel(p): ac.sha256_file(p) for p in inputs},
        'code_sha256': {ac.rel(p): ac.sha256_file(p) for p in code},
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scope': 'read-only graph, seed, diffusion, and descriptive block-influence diagnostics',
    }


def component_map(graph):
    n = len(graph)
    comp_id = np.full(n, -1, dtype=int)
    sizes = []
    cid = 0
    for v in range(n):
        if comp_id[v] == -1:
            q = deque([v])
            comp_id[v] = cid
            sz = 0
            while q:
                u = q.popleft()
                sz += 1
                for w in graph[u]:
                    wi = int(w)
                    if comp_id[wi] == -1:
                        comp_id[wi] = cid
                        q.append(wi)
            sizes.append(sz)
            cid += 1
    return comp_id, sizes


def bfs_distances(graph, seeds):
    n = len(graph)
    dist = np.full(n, -1, dtype=int)
    q = deque()
    for s in seeds:
        si = int(s)
        dist[si] = 0
        q.append(si)
    while q:
        u = q.popleft()
        for w in graph[u]:
            wi = int(w)
            if dist[wi] == -1:
                dist[wi] = dist[u] + 1
                q.append(wi)
    return dist


def reconstruct_population(entry, n):
    """Reconstruct Population from archived graph_provenance population metadata and verify SHA-256."""
    base = entry['base_actor_key']
    # base_actor_key = [master0, version, family_int, kind=2, n, gid, draw]
    fam_int = base[2]
    gid = base[5]
    draw = base[6]

    def mk_rng(kind):
        key = [base[0], base[1], fam_int, kind, n, gid, draw]
        return np.random.default_rng(np.random.SeedSequence(key))

    prior = mk_rng(2).beta(*entry['prior_shape'], size=n)
    dread = mk_rng(3).beta(2, 2, size=n)
    threshold = mk_rng(4).random(n)
    sign = np.r_[np.ones(n // 2), -np.ones(n // 2)]
    if not entry['alignment']:
        sign = mk_rng(7).permutation(sign)
    order_A = mk_rng(5).permutation(n // 2)
    order_B = mk_rng(6).permutation(n // 2) + n // 2
    cnt = int(entry['seed_count'])
    sm = entry['seed_mode']
    if sm == 'A':
        seeds = order_A[:cnt]
    elif sm == 'B':
        seeds = order_B[:cnt]
    elif sm == 'balanced':
        seeds = np.r_[order_A[:cnt // 2], order_B[:cnt // 2]]
    else:
        raise ValueError(sm)
    pop = popmod.Population(
        prior, dread, np.full(n, float(entry['identity_strength'])), sign, threshold,
        np.asarray(seeds, dtype=np.int64),
    )
    assert runner.population_digest(pop) == entry['population_sha256']
    return pop


def summarize_graph_group(items):
    def agg(vals):
        a = np.asarray(vals, dtype=float)
        return {'mean': float(a.mean()), 'sd': float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                'min': float(a.min()), 'max': float(a.max())}

    out = {
        'n_graphs': len(items),
        'mean_degree': agg([x['mean_degree'] for x in items]),
        'within_graph_degree_sd': agg([x['degree_sd'] for x in items]),
        'degree_min_overall': int(min(x['degree_min'] for x in items)),
        'degree_max_overall': int(max(x['degree_max'] for x in items)),
        'realized_mixing': agg([x['realized_mixing'] for x in items]),
        'cross_edges': agg([x['cross_edges'] for x in items]),
        'b_boundary_nodes': agg([x['b_boundary_nodes'] for x in items]),
        'a_boundary_nodes': agg([x['a_boundary_nodes'] for x in items]),
        'partition_modularity': agg([x['partition_modularity'] for x in items]),
        'mean_local_clustering': agg([x['mean_local_clustering'] for x in items]),
        'components_min_max': [int(min(x['components'] for x in items)), int(max(x['components'] for x in items))],
        'lcf_min_max': [float(min(x['lcf'] for x in items)), float(max(x['lcf'] for x in items))],
        'second_component_size_max': int(max(x['second_comp'] for x in items)),
        'isolates_total': int(sum(x['isolates'] for x in items)),
        'isolates_max_per_graph': int(max(x['isolates'] for x in items)),
        'graphs_with_isolates': int(sum(1 for x in items if x['isolates'] > 0)),
        'isolate_graph_ids': sorted([x['graph_id'] for x in items if x['isolates'] > 0]),
    }
    if items and 'seed_stats' in items[0]:
        ss = [s for x in items for s in x['seed_stats']]
        out['seed_placements'] = {
            'n_graph_draw_pairs': len(ss),
            'total_seed_slots': int(sum(s['n_seeds'] for s in ss)),
            'seeds_isolate': int(sum(s['seeds_isolate'] for s in ss)),
            'seeds_outside_giant': int(sum(s['seeds_outside_giant'] for s in ss)),
            'seed_degree_mean': float(np.mean([s['seed_degree_mean'] for s in ss])),
            'seed_degree_min': int(min(s['seed_degree_min'] for s in ss)),
            'seed_degree_max': int(max(s['seed_degree_max'] for s in ss)),
            'seeds_with_cross_edge_mean': float(np.mean([s['seeds_with_cross_edge'] for s in ss])),
            'seeds_with_cross_edge_min_max': [int(min(s['seeds_with_cross_edge'] for s in ss)),
                                              int(max(s['seeds_with_cross_edge'] for s in ss))],
            'min_seed_dist_to_receiving_community_counts': dict(sorted(Counter(s['min_dist_other'] for s in ss).items())),
        }
    return out


def analyze_dataset_graphs(ds_name):
    gp = ac.load_json(PROV_FILES[ds_name])
    # 1. Reconstruct and hash-verify ALL populations
    pops = {}
    pop_verified = 0
    for pkey, pentry in gp['populations'].items():
        n = int(pkey.split('/')[0][1:])
        pop = reconstruct_population(pentry, n)
        pops[pkey] = pop
        pop_verified += 1
    assert pop_verified == len(gp['populations'])

    # Index standard seed_A, seed_B, seed_balanced, and shuffled populations by (n, gid, draw, seed_mode, align)
    pop_by_key = {}
    for pkey, pentry in gp['populations'].items():
        n = int(pkey.split('/')[0][1:])
        base = pentry['base_actor_key']
        gid, draw = int(base[5]), int(base[6])
        k = (n, gid, draw, tuple(pentry['prior_shape']), float(pentry['identity_strength']),
             bool(pentry['alignment']), pentry['seed_mode'])
        pop_by_key[k] = pops[pkey]

    # 2. Reconstruct and hash-verify ALL graphs (including M6 degree-preserving chains)
    graphs = {}
    graph_verified = 0
    chain_verified = 0
    # First reconstruct all SBM graphs
    for gkey, gentry in gp['graphs'].items():
        if not gkey.startswith('sbm/'):
            continue
        parts = gkey.split('/')
        n = int(parts[1][1:])
        deg = float(parts[2][1:])
        mu = float(gentry['target_mu'])
        G = networks.block_graph(n, deg, mu, np.random.SeedSequence(gentry['stream_key']))
        assert networks.graph_digest(G) == gentry['graph_sha256']
        graphs[gkey] = (G, gentry)
        graph_verified += 1

    # Next reconstruct degree_chain graphs if present (Original M6)
    dc_entries = {k: v for k, v in gp['graphs'].items() if k.startswith('degree_chain/')}
    if dc_entries:
        # Group by gid
        gids = sorted({int(k.split('/g')[1]) for k in dc_entries})
        for gid in gids:
            src_key = f'sbm/N1000/k12/mu0.02/g{gid:02d}'
            src_G, _ = graphs[src_key]
            seed = np.random.SeedSequence(popmod.stream_key('main', 'rewiring', 1000, gid))
            chain = networks.degree_preserving_chain(src_G, targets=(0.15, 0.5), seed=seed, max_attempts_per_swap=1000)
            for target, (G_new, meta) in chain.items():
                ckey = f'degree_chain/N1000/k12/mu{target:g}/g{gid:02d}'
                assert ckey in dc_entries
                gentry = dc_entries[ckey]
                assert networks.graph_digest(G_new) == gentry['graph_sha256']
                graphs[ckey] = (G_new, gentry)
                graph_verified += 1
                chain_verified += 1
    assert graph_verified == len(gp['graphs'])

    def graph_record(gkey, seed_mode='A'):
        G, gentry = graphs[gkey]
        d = gentry['diagnostics']
        n = len(G)
        half = n // 2
        gid = int(gkey.split('/g')[1])
        degs = np.array([len(row) for row in G], dtype=int)
        comp_id, comp_sizes = component_map(G)
        giant = max(comp_sizes)
        mu = float(gentry['target_mu'])
        a_bound = sum(1 for u in range(half) if any(int(w) >= half for w in G[u]))
        b_bound = sum(1 for u in range(half, n) if any(int(w) < half for w in G[u]))
        rec = {
            'graph_key': gkey,
            'graph_id': gid,
            'n': n,
            'target_mu': mu,
            'mean_degree': float(d['mean_degree']),
            'degree_sd': float(degs.std(ddof=1)),
            'degree_min': int(d['degree_min']),
            'degree_max': int(d['degree_max']),
            'realized_mixing': float(d['realized_mixing']),
            'cross_edges': int(d['cross_edges']),
            'a_boundary_nodes': int(a_bound),
            'b_boundary_nodes': int(b_bound),
            'partition_modularity': float(d['partition_modularity']),
            'mean_local_clustering': float(d['mean_local_clustering']),
            'components': int(d['components']),
            'lcf': float(d['largest_component_fraction']),
            'second_comp': int(d['component_sizes'][1]) if len(d['component_sizes']) > 1 else 0,
            'isolates': int(d['isolates']),
        }
        # Attach seed stats for draws 0 and 1
        sstats = []
        for draw in (0, 1):
            pk = (n, gid, draw, (2.0, 4.0), 0.5, True, seed_mode)
            if pk not in pop_by_key:
                continue
            seeds = pop_by_key[pk].seeds
            sdegs = [int(degs[int(s)]) for s in seeds]
            if mu == 0.0 and seed_mode == 'A':
                target_comp_size = half
            elif mu == 0.0 and seed_mode == 'B':
                target_comp_size = half
            else:
                target_comp_size = giant
            out_giant = sum(1 for s in seeds if comp_sizes[comp_id[int(s)]] < target_comp_size)
            iso_cnt = sum(1 for s in seeds if degs[int(s)] == 0)
            if seed_mode == 'A':
                cross_cnt = sum(1 for s in seeds if any(int(w) >= half for w in G[int(s)]))
                dist = bfs_distances(G, seeds)
                other_d = dist[half:]
            elif seed_mode == 'B':
                cross_cnt = sum(1 for s in seeds if any(int(w) < half for w in G[int(s)]))
                dist = bfs_distances(G, seeds)
                other_d = dist[:half]
            else:
                # balanced: seeds in both A and B; count cross edges from any seed and distance to opposite community
                cross_cnt = sum(1 for s in seeds if any((int(w) >= half) != (int(s) >= half) for w in G[int(s)]))
                dist = bfs_distances(G, seeds)
                other_d = dist  # all nodes reachable from balanced seeds
            reach = other_d[other_d >= 0]
            min_d = int(reach.min()) if len(reach) > 0 else -1
            sstats.append({
                'draw': draw,
                'n_seeds': int(len(seeds)),
                'seeds_isolate': int(iso_cnt),
                'seeds_outside_giant': int(out_giant),
                'seed_degree_mean': float(np.mean(sdegs)),
                'seed_degree_min': int(min(sdegs)),
                'seed_degree_max': int(max(sdegs)),
                'seeds_with_cross_edge': int(cross_cnt),
                'min_dist_other': min_d,
            })
        if sstats:
            rec['seed_stats'] = sstats
        return rec

    # Summarize M1 (sbm/N1000/k12) by mu
    m1_by_mu = {}
    for mu in ac.MU_GRID:
        prefix = f'sbm/N1000/k12/mu{mu:g}/'
        keys = sorted(k for k in graphs if k.startswith(prefix))
        recs = [graph_record(k, seed_mode='A') for k in keys]
        m1_by_mu[f'{mu:g}'] = summarize_graph_group(recs)

    extra = {}
    if ds_name == 'original':
        # M6 degree-preserving chains
        m6 = {}
        for target in (0.15, 0.5):
            prefix = f'degree_chain/N1000/k12/mu{target:g}/'
            keys = sorted(k for k in graphs if k.startswith(prefix))
            recs = [graph_record(k, seed_mode='A') for k in keys]
            m6[f'mu{target:g}'] = summarize_graph_group(recs)
        extra['M6_degree_preserving_chains'] = m6

        # M8 (seed_B) and M9 (balanced) on reused first 20 M1 graphs at anchor mu in (0.02, 0.15, 0.5)
        for mod, sm in (('M8_reversed_seeds_B', 'B'), ('M9_balanced_seeds', 'balanced')):
            out_m = {}
            for mu in (0.02, 0.15, 0.5):
                keys = [f'sbm/N1000/k12/mu{mu:g}/g{g:02d}' for g in range(20)]
                recs = [graph_record(k, seed_mode=sm) for k in keys]
                out_m[f'mu{mu:g}'] = summarize_graph_group(recs)
            extra[mod] = out_m

        # M5 shuffled congruence check on first 20 graphs (verify same total +1/-1 counts per population)
        m5_pops = [p for k, p in pops.items() if 'align0' in k]
        m5_a_pos_fracs = [float((p.congruence[:500] == 1).mean()) for p in m5_pops]
        extra['M5_shuffled_congruence_populations'] = {
            'n_populations': len(m5_pops),
            'all_exact_500_500_totals': all(int((p.congruence == 1).sum()) == 500 for p in m5_pops),
            'community_A_positive_fraction_range': [float(min(m5_a_pos_fracs)), float(max(m5_a_pos_fracs))],
            'community_A_positive_fraction_mean': float(np.mean(m5_a_pos_fracs)),
        }

        # M11 non-default (N, k) graphs
        m11 = {}
        prefixes = sorted({'/'.join(k.split('/')[:4]) for k in graphs
                           if k.startswith('sbm/') and not k.startswith('sbm/N1000/k12/')})
        for pref in prefixes:
            keys = sorted(k for k in graphs if k.startswith(pref + '/'))
            recs = [graph_record(k, seed_mode='A') for k in keys]
            m11[pref] = summarize_graph_group(recs)
        extra['M11_network_variants'] = m11

    return {
        'graphs_verified': graph_verified,
        'populations_verified': pop_verified,
        'degree_chains_verified': chain_verified,
        'M1_by_mu': m1_by_mu,
        **extra,
    }


def analyze_realized_diffusion():
    _, scen_table = ac.scenario_table()
    scen_by_id = {s['id']: s for s in ac.load_json(ac.EXECUTION_PLAN)['scenarios']}
    out = {}
    for ds_name, rpath in RESULT_FILES.items():
        m1_total = 0
        m1_zero_endo = 0
        m1_pos_mu_total = 0
        m1_pos_mu_zero_B = 0
        m1_pos_mu_zero_B_by = Counter()
        m1_exp_rates = []
        m1_pos_exp_rates = []
        all_zero_endo = []
        with open(rpath, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                mod = r['module']
                m = r['metrics']
                s = scen_by_id[r['scenario_id']]
                if m['no_endogenous_sharing']:
                    all_zero_endo.append({
                        'run_id': r['run_id'], 'module': mod, 'scenario_id': r['scenario_id'],
                        'setting': s['setting'], 'mu': s['mu'], 'q': s['q'], 'beta_N': s['beta_N'],
                        'threat': s['threat'], 'mode': s['mode'], 'evidence': s['evidence'],
                    })
                if mod == 'M1':
                    m1_total += 1
                    m1_exp_rates.append(float(m['exposure_rate']))
                    if m['no_endogenous_sharing']:
                        m1_zero_endo += 1
                    if s['mu'] > 0.0:
                        m1_pos_mu_total += 1
                        m1_pos_exp_rates.append(float(m['exposure_rate']))
                        if m['group1_share_rate'] == 0.0:
                            m1_pos_mu_zero_B += 1
                            m1_pos_mu_zero_B_by[f"mu={s['mu']:g}|q={s['q']:g}|D={s['threat']:g}|mode={s['mode']}"] += 1
        out[ds_name] = {
            'M1_total_runs': m1_total,
            'M1_zero_endogenous_sharing': m1_zero_endo,
            'M1_exposure_rate_min_med_max': [float(min(m1_exp_rates)), float(np.median(m1_exp_rates)), float(max(m1_exp_rates))],
            'M1_positive_mu_runs': m1_pos_mu_total,
            'M1_positive_mu_zero_community_B_amplification': m1_pos_mu_zero_B,
            'M1_positive_mu_zero_community_B_fraction': m1_pos_mu_zero_B / m1_pos_mu_total,
            'M1_positive_mu_zero_community_B_breakdown': dict(m1_pos_mu_zero_B_by.most_common()),
            'M1_positive_mu_exposure_rate_min_med_max': [float(min(m1_pos_exp_rates)), float(np.median(m1_pos_exp_rates)), float(max(m1_pos_exp_rates))],
            'all_modules_zero_endogenous_sharing_count': len(all_zero_endo),
            'all_modules_zero_endogenous_sharing_runs': all_zero_endo,
        }
    return out


def analyze_block_influence(graph_diag):
    """Whole-block isolate-exclusion bootstrap + leave-one-block-out / median / trimmed-mean checks."""
    plan = ac.load_json(ac.ANALYSIS_PLAN)
    prim_contrasts = [c for c in plan['contrasts'] if c['family'] == 'primary']
    assert len(prim_contrasts) == 792
    amend = ac.load_json(ac.STATS / 'amendment.json')
    seeds = {'original': amend['bootstrap']['original_paired_seed']}
    for entry in amend['confirmation_datasets']:
        seeds[entry['name']] = entry['bootstrap_seed']
    # Pair R/B column indices for all 324 endpoint contexts
    by_cond = {}
    for idx, c in enumerate(prim_contrasts):
        if c['kind'] != 'endpoint_threat_effect':
            continue
        cond = c['condition']
        key = (cond['mode'], float(cond['beta_N']), float(cond['q']), float(cond['mu']))
        by_cond.setdefault(key, {})[c['metric']] = idx
    pairs = sorted(by_cond.items())
    assert len(pairs) == 324

    def classify_from_bands(res, method, m=0.02):
        lo = res[method]['lower']
        hi = res[method]['upper']
        cls = {}
        diss = dec = 0
        for key, d in pairs:
            ir, ib = d['share_rate'], d['mean_belief']
            if lo[ir] > m and hi[ib] < m:
                c4 = 'dissociation'
                diss += 1
                if hi[ib] < 0.0:
                    dec += 1
            elif lo[ir] > m and lo[ib] > m:
                c4 = 'both_materially_rise'
            elif hi[ir] <= m:
                c4 = 'amp_ruled_out'
            else:
                c4 = 'unresolved'
            cls[key] = c4
        return {'dissociation': diss, 'amp_and_belief_decrease': dec, 'class_4': cls}

    out = {'whole_block_isolate_exclusion': {}, 'original_robustness_estimators': {}}
    for ds in ('original', 'confirmation_91', 'confirmation_92'):
        X = np.load(BLOCK_MATRICES[ds])
        assert X.shape == (30, 792)
        iso_blocks = sorted({gid for v in graph_diag[ds]['M1_by_mu'].values() for gid in v['isolate_graph_ids']})
        full_res = bands.max_deviation_bands(X, seed=seeds[ds], replicates=5000, coverage=0.95)
        entry = {'isolate_blocks': iso_blocks, 'n_blocks_retained': 30 - len(iso_blocks)}
        if iso_blocks:
            keep = [i for i in range(30) if i not in iso_blocks]
            sub_res = bands.max_deviation_bands(X[keep], seed=seeds[ds], replicates=5000, coverage=0.95)
            for method in ('studentized', 'fixed_SE'):
                c_full = classify_from_bands(full_res, method, 0.02)
                c_sub = classify_from_bands(sub_res, method, 0.02)
                moved = [
                    {'mode': k[0], 'beta_N': k[1], 'q': k[2], 'mu': k[3],
                     'full_class': c_full['class_4'][k], 'reduced_class': c_sub['class_4'][k]}
                    for k in c_full['class_4'] if c_full['class_4'][k] != c_sub['class_4'][k]
                ]
                entry[method] = {
                    'full_critical': float(full_res[method]['critical']),
                    'reduced_critical': float(sub_res[method]['critical']),
                    'full_dissociation': c_full['dissociation'],
                    'reduced_dissociation': c_sub['dissociation'],
                    'full_decrease': c_full['amp_and_belief_decrease'],
                    'reduced_decrease': c_sub['amp_and_belief_decrease'],
                    'four_class_changes_count': len(moved),
                    'four_class_changes': moved,
                }
        else:
            entry['note'] = 'No isolate blocks present; full 30-block matrix unchanged.'
        out['whole_block_isolate_exclusion'][ds] = entry

    # Leave-one-block-out, median, 10% trimmed mean point check on Original M1
    X_orig = np.load(BLOCK_MATRICES['original'])
    full_orig = bands.max_deviation_bands(X_orig, seed=seeds['original'], replicates=5000, coverage=0.95)
    for method in ('studentized', 'fixed_SE'):
        c_full = classify_from_bands(full_orig, method, 0.02)
        diss_keys = [k for k, v in c_full['class_4'].items() if v == 'dissociation']
        med_ok = trim_ok = lobo_ok = 0
        for k in diss_keys:
            ir, ib = by_cond[k]['share_rate'], by_cond[k]['mean_belief']
            xr, xb = X_orig[:, ir], X_orig[:, ib]
            if np.median(xr) > 0.02 and np.median(xb) < 0.02:
                med_ok += 1
            # 10% trimmed mean = drop 3 lowest and 3 highest of 30
            tr_r = np.sort(xr)[3:-3].mean()
            tr_b = np.sort(xb)[3:-3].mean()
            if tr_r > 0.02 and tr_b < 0.02:
                trim_ok += 1
            # Every single leave-one-block-out mean
            lobo_r = (xr.sum() - xr) / 29.0
            lobo_b = (xb.sum() - xb) / 29.0
            if np.all((lobo_r > 0.02) & (lobo_b < 0.02)):
                lobo_ok += 1
        out['original_robustness_estimators'][method] = {
            'n_dissociation_contexts': len(diss_keys),
            'median_clears_point_criteria': med_ok,
            'trimmed_10pct_clears_point_criteria': trim_ok,
            'all_30_leave_one_block_out_means_clear_point_criteria': lobo_ok,
        }
    return out


def main():
    inputs = [*PROV_FILES.values(), *RESULT_FILES.values(), *BLOCK_MATRICES.values(),
              ac.ANALYSIS_PLAN, ac.EXECUTION_PLAN, ac.STATS / 'amendment.json']
    code = [Path(__file__).resolve(), HERE / 'analysis_common.py', HERE / 'band_calibration' / 'bands.py']

    graphs_out = {ds: analyze_dataset_graphs(ds) for ds in ('original', 'confirmation_91', 'confirmation_92')}
    diff_out = analyze_realized_diffusion()
    block_out = analyze_block_influence(graphs_out)

    payload = {
        'provenance': rev_provenance(inputs, code),
        'scope_notes': {
            'seed_placement_reuse': (
                'Within each dataset, actor traits and seed placements are shared across the 9 mixing values '
                'for each (graph_id, draw) block-draw; thus 5,400 seed slots per M1 dataset reflect 600 unique '
                'seed assignments evaluated across 9 independent graphs per block.'
            ),
            'whole_block_exclusion_scope': (
                'Whole-block isolate-exclusion recomputes the 5,000-resample bootstrap after dropping the entire '
                'paired graph-label blocks containing any isolate across mu. This is a descriptive influence diagnostic, '
                'not recalibrated nominal coverage for reduced n=27 or n=29 designs.'
            ),
        },
        'graph_diagnostics': graphs_out,
        'realized_diffusion': diff_out,
        'block_influence': block_out,
    }
    ac.write_json(OUT_JSON, payload)
    print(f'Wrote {ac.rel(OUT_JSON)}')
    for ds in ('original', 'confirmation_91', 'confirmation_92'):
        g = graphs_out[ds]
        d = diff_out[ds]
        b = block_out['whole_block_isolate_exclusion'][ds]
        print(f"  {ds:16s}: graphs={g['graphs_verified']}, pops={g['populations_verified']}, "
              f"zero_endo={d['M1_zero_endogenous_sharing']}, zero_B={d['M1_positive_mu_zero_community_B_amplification']}, "
              f"iso_blocks={b['isolate_blocks']}")


if __name__ == '__main__':
    main()
