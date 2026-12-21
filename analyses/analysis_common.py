"""Shared read-only helpers for replication summary extractions and replays.

Nothing here writes outside analyses/. The archived study code under work/ is only
imported (never modified); bytecode writing is disabled so no __pycache__ appears there.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, math, platform
from pathlib import Path
import numpy as np

PB = Path(__file__).resolve().parent
REPL = PB.parent
WORK = REPL / 'work'
STUDY = WORK / 'study_v2'
STATS = WORK / 'manuscript' / 'statistics'
RESULTS_DIR = PB / 'results'
SPEC_FILE = PB / 'analysis_specification.json'
AMENDMENT = SPEC_FILE  # backward-compatible alias

MAIN_RESULTS = STUDY / 'main' / 'results.jsonl'
ANALYSIS_RESULTS = STUDY / 'main' / 'analysis' / 'analysis_results.json'
ANALYSIS_PLAN = STUDY / 'prospective_analysis_plan.json'
EXECUTION_PLAN = STUDY / 'prospective_execution_plan.json'
DATASETS = {
    'original': STATS / 'original_sensitivity' / 'analysis.json',
    'confirmation_91': STATS / 'confirmation_91' / 'analysis.json',
    'confirmation_92': STATS / 'confirmation_92' / 'analysis.json',
}
MARGINS = (0.01, 0.02, 0.05)
MODES = ('direct', 'reweight', 'both')
BETAS = (0.0, 0.5, 1.0, 2.5)
MU_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
LABEL = {'share_rate': 'R', 'mean_belief': 'B'}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPL))
    except ValueError:
        return str(p)


def provenance(inputs, code):
    """SHA-256 of every input and code file plus runtime facts."""
    return {
        'specification': rel(SPEC_FILE),
        'specification_sha256': sha256_file(SPEC_FILE),
        'input_sha256': {rel(p): sha256_file(p) for p in inputs},
        'code_sha256': {rel(p): sha256_file(p) for p in code},
        'python': platform.python_version(), 'numpy': np.__version__,
        'scope': 'descriptive, simulator-internal',
    }


def write_json(path, obj):
    path = Path(path)
    assert path.resolve().is_relative_to(PB), 'outputs must stay under analyses/'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False, sort_keys=False) + '\n', encoding='utf-8')


def sj(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ---------------------------------------------------------------- Student t (stdlib only)
def _betacf(a, b, x, itmax=1000, eps=3e-16):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > tiny else tiny
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = d if abs(d) > tiny else tiny
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            return h
    raise RuntimeError('betacf did not converge')


def betainc_reg(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t, df):
    """P(T > t) for t >= 0."""
    if t <= 0:
        return 0.5
    return 0.5 * betainc_reg(df / 2.0, 0.5, df / (df + t * t))


def student_t_upper_quantile(p, df):
    """t with P(T > t) = p (0 < p < 0.5), by bisection on the exact tail."""
    lo, hi = 0.0, 1.0
    while student_t_sf(hi, df) > p:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError('quantile out of range')
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if student_t_sf(mid, df) > p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def bonferroni_t(alpha, m, df):
    """Two-sided Bonferroni-t multiplier: upper quantile at alpha / (2 m)."""
    return student_t_upper_quantile(alpha / (2.0 * m), df)


# ---------------------------------------------------------------- results rows
KEEP = ('share_rate', 'mean_belief', 'group0_mean_belief', 'group1_mean_belief', 'group0_share_rate',
        'group1_share_rate', 'low_belief_rate', 'exposure_rate', 'mean_belief_change',
        'group0_belief_change', 'group1_belief_change', 'low_belief_count', 'endogenous_sharers',
        'low_belief_fraction')


def load_rows(path=MAIN_RESULTS, modules=None):
    """{(scenario_id, graph_id, draw): metrics} for the selected metrics."""
    rows = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if modules is not None and r['module'] not in modules:
                continue
            key = (r['scenario_id'], r['graph_id'], r['draw'])
            assert key not in rows
            rows[key] = {k: r['metrics'][k] for k in KEEP}
    return rows


def block_values(rows, sid, metric, n_blocks):
    """Per graph-label block mean of the two behavioural draws."""
    return np.array([(rows[(sid, g, 0)][metric] + rows[(sid, g, 1)][metric]) / 2 for g in range(n_blocks)])


def contrast_block_vector(rows, contrast, n_blocks=None):
    n = contrast['graph_count'] if n_blocks is None else n_blocks
    x = np.zeros(n)
    for sid, w in contrast['weights'].items():
        x += w * block_values(rows, sid, contrast['metric'], n)
    return x


def scenario_table():
    """{(module, mu, q, beta_N, threat, mode, setting): scenario dict} from the frozen execution plan."""
    plan = load_json(EXECUTION_PLAN)
    table = {}
    for s in plan['scenarios']:
        key = (s['module'], s['mu'], s['q'], s['beta_N'], s['threat'], s['mode'], s['setting'])
        assert key not in table, key
        table[key] = s
    return plan, table


# ---------------------------------------------------------------- primary cases
def load_primary_cases(analysis, method):
    """Pair R/B primary endpoint contrasts into 324 case dicts."""
    cases = {}
    for c in analysis['methods'][method]['estimates']:
        if c['kind'] != 'endpoint_threat_effect':
            continue
        cond = c['condition']
        key = sj(cond)
        d = cases.setdefault(key, {'mu': cond['mu'], 'q': cond['q'], 'beta_N': cond['beta_N'], 'mode': cond['mode']})
        d[LABEL[c['metric']]] = {'id': c['id'], 'est': c['estimate'], 'se': c['standard_error'],
                                 'lo': c['lower'], 'up': c['upper'], 'status': c['status']}
    out = [v for k, v in sorted(cases.items())]
    assert len(out) == 324 and all('R' in v and 'B' in v for v in out)
    return out


def case_flags(case, m):
    """All margin-m flags of one case from stored bands (strictness as in the frozen rules)."""
    R, B = case['R'], case['B']
    if R['lo'] is None or B['lo'] is None:
        return {'estimable': False}
    mat = R['lo'] > m
    return {
        'estimable': True,
        'material_amplification': mat,
        'dissociation': bool(mat and B['up'] < m),
        'belief_decrease': bool(B['up'] < 0),
        'amp_and_belief_decrease': bool(mat and B['up'] < 0),
        'approx_unchanged': bool(B['lo'] >= -m and B['up'] <= m),
        'approx_unchanged_and_amp': bool(mat and B['lo'] >= -m and B['up'] <= m),
        'both_materially_rise': bool(mat and B['lo'] > m),
        'amp_ruled_out': bool(R['up'] <= m),
    }
