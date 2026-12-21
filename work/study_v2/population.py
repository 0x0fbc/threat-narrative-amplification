"""Independent, explicitly keyed streams for the prospective v2 study."""
from dataclasses import replace
import math
import numpy as np
from model import Population

SEED_SCHEMA = {
    'version': 2, 'master_entropy': [20261031, 2],
    'families': {'main': 10, 'pilot': 20, 'verification': 30},
    'kinds': {'graph': 1, 'prior': 2, 'sensitivity': 3, 'threshold': 4,
              'seed_A': 5, 'seed_B': 6, 'label_shuffle': 7, 'rewiring': 8,
              'asynchronous_order': 9},
    'key_order': ['master0', 'version', 'family', 'kind', 'N', 'graph_id',
                  'behavior_draw', 'extra_integers'],
    'graph_extras': ['round(expected_degree*1000)', 'round(mixing*10000)'],
    'actor_pairing': 'Actor keys exclude mixing, claim cues, coefficients, and mechanism.',
    'prior_pairing': 'Prior-shape parameters change the Beta draw only; every other trait has its own stream.',
}

def stream_key(family, kind, n, graph_id, draw=0, *extra):
    if family not in SEED_SCHEMA['families'] or kind not in SEED_SCHEMA['kinds']:
        raise ValueError('Unknown stream family or kind')
    vals = [n, graph_id, draw, *extra]
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0 for v in vals):
        raise ValueError('Stream identifiers must be nonnegative integers')
    return [*SEED_SCHEMA['master_entropy'], SEED_SCHEMA['families'][family],
            SEED_SCHEMA['kinds'][kind], *map(int, vals)]

def rng(family, kind, n, graph_id, draw=0, *extra):
    return np.random.default_rng(np.random.SeedSequence(stream_key(family, kind, n, graph_id, draw, *extra)))

def graph_seed(family, n, degree, mixing, graph_id):
    if not math.isfinite(degree) or not math.isfinite(mixing):
        raise ValueError('Nonfinite graph parameter')
    dk, mk = round(degree*1000), round(mixing*10000)
    if abs(degree-dk/1000)>1e-12 or abs(mixing-mk/10000)>1e-12:
        raise ValueError('Graph inputs exceed declared key precision')
    return np.random.SeedSequence(stream_key(family, 'graph', n, graph_id, 0, dk, mk))

def draw_population(n, family, graph_id, draw, prior_shape=(2.,4.),
                    identity_strength=.5, alignment=True, seed_mode='A', seed_fraction=.01):
    if isinstance(n,bool) or not isinstance(n,int) or n<4 or n%2:
        raise ValueError('Need an even population of at least four')
    if len(prior_shape)!=2 or any(not math.isfinite(x) or x<=0 for x in prior_shape):
        raise ValueError('Beta shapes must be positive and finite')
    if not math.isfinite(identity_strength) or not 0<=identity_strength<=1:
        raise ValueError('Invalid identity strength')
    if not math.isfinite(seed_fraction) or not 0<seed_fraction<.5:
        raise ValueError('Invalid seed fraction')
    if seed_mode not in ('A','B','balanced'):
        raise ValueError('Unknown seed arrangement')
    prior=rng(family,'prior',n,graph_id,draw).beta(*prior_shape,size=n)
    dread=rng(family,'sensitivity',n,graph_id,draw).beta(2,2,size=n)
    threshold=rng(family,'threshold',n,graph_id,draw).random(n)
    # Reject numerical boundary draws instead of silently altering the prior law.
    if np.any((prior<=0)|(prior>=1)):
        raise FloatingPointError('Beta prior numerically reached a boundary')
    sign=np.r_[np.ones(n//2),-np.ones(n//2)]
    if not alignment:
        sign=rng(family,'label_shuffle',n,graph_id,draw).permutation(sign)
    count=max(1,round(n*seed_fraction))
    if count>=n//2:
        raise ValueError('Seeds must leave nonseeds in each community')
    order_A=rng(family,'seed_A',n,graph_id,draw).permutation(n//2)
    order_B=rng(family,'seed_B',n,graph_id,draw).permutation(n//2)+n//2
    if seed_mode=='A':seeds=order_A[:count]
    elif seed_mode=='B':seeds=order_B[:count]
    else:
        if count%2:raise ValueError('Balanced seeding requires an even total seed count')
        seeds=np.r_[order_A[:count//2],order_B[:count//2]]
    return Population(prior,dread,np.full(n,identity_strength),sign,threshold,
                      np.asarray(seeds,dtype=np.int64))
