"""Version 2 threat, claim-belief, and once-only amplification model.

Synthetic agents and uncalibrated coefficients. No empirical prediction claim.
The source cue is beta_E * e + beta_Q * q; q never supplies negative support.
Only NumPy and the Python standard library are required.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

MODEL_VERSION = "2.0.0"
MODES = ("neither", "direct", "reweight", "both")


@dataclass(frozen=True)
class Parameters:
    evidence_weight: float = 1.0
    credibility_weight: float = 1.0
    identity_weight: float = 0.8
    norm_weight: float = 2.5
    attenuation: float = 1.0
    identity_threat: float = 1.0
    share_intercept: float = -1.8
    belief_share: float = 1.0
    direct_threat: float = 1.0
    expressive_identity: float = 0.4
    expressive_norm: float = 1.5
    skepticism: float = 0.0


@dataclass
class Population:
    prior: np.ndarray
    dread: np.ndarray
    identity: np.ndarray
    congruence: np.ndarray
    threshold: np.ndarray
    seeds: np.ndarray


def logistic(x):
    """Stable logistic, retaining rather than silently clipping saturation."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(x, dtype=float)))


def graph_from_edges(n, edges):
    """Construct a simple undirected graph for tests and small hand examples."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    neighbors = [set() for _ in range(n)]
    for a, b in edges:
        if (not isinstance(a, (int, np.integer))
                or not isinstance(b, (int, np.integer))
                or a == b or not 0 <= a < n or not 0 <= b < n):
            raise ValueError("Graph edges must be distinct in-range vertices")
        if b in neighbors[a]:
            raise ValueError("Duplicate graph edge")
        neighbors[a].add(b)
        neighbors[b].add(a)
    return tuple(np.array(sorted(row), dtype=np.int64) for row in neighbors)


def validate_graph(graph):
    """Validate once per simulator call, outside the event loop."""
    n = len(graph)
    if n < 4 or n % 2:
        raise ValueError("Outcomes require even n >= 4 and two equal communities")
    if any(not isinstance(row, np.ndarray) or row.ndim != 1
           or row.dtype.kind not in "iu" for row in graph):
        raise ValueError("Adjacency rows must be one-dimensional integer arrays")
    degree = np.fromiter((len(row) for row in graph), dtype=np.int64, count=n)
    if degree.sum():
        targets = np.concatenate(graph).astype(np.int64, copy=False)
        sources = np.repeat(np.arange(n, dtype=np.int64), degree)
        if np.any(targets < 0) or np.any(targets >= n) or np.any(sources == targets):
            raise ValueError("Graph must have no loops or out-of-range neighbors")
        codes = sources * n + targets
        ordered = np.sort(codes)
        if np.any(ordered[1:] == ordered[:-1]):
            raise ValueError("Graph has duplicate adjacency entries")
        if not np.array_equal(ordered, np.sort(targets * n + sources)):
            raise ValueError("Graph must be undirected")
    return degree


def _validate_population(pop, n):
    arrays = (pop.prior, pop.dread, pop.identity, pop.congruence, pop.threshold)
    if any(not isinstance(x, np.ndarray) or x.ndim != 1 or len(x) != n for x in arrays):
        raise ValueError("Population arrays must be one-dimensional and match graph size")
    if any(not np.isfinite(x).all() for x in arrays):
        raise ValueError("Population traits must be finite")
    if np.any((pop.prior <= 0) | (pop.prior >= 1)):
        raise ValueError("Priors must lie strictly between zero and one")
    if any(np.any((x < 0) | (x > 1)) for x in (pop.dread, pop.identity, pop.threshold)):
        raise ValueError("Sensitivity, identity, and thresholds must lie in [0,1]")
    if not np.isin(pop.congruence, [-1, 1]).all():
        raise ValueError("Congruence must be +1 or -1")
    seeds = pop.seeds
    if (not isinstance(seeds, np.ndarray) or seeds.ndim != 1 or seeds.dtype.kind not in "iu"
            or len(np.unique(seeds)) != len(seeds)
            or np.any(seeds < 0) or np.any(seeds >= n)):
        raise ValueError("Seeds must be unique in-range integer indices")
    if np.count_nonzero(seeds < n // 2) >= n // 2 or np.count_nonzero(seeds >= n // 2) >= n // 2:
        raise ValueError("Each community needs at least one nonseed")


def _validate_message(threat, credibility, evidence, mode, p):
    if (mode not in MODES or not math.isfinite(threat) or not 0 <= threat <= 1
            or not math.isfinite(credibility) or not 0 <= credibility <= 1
            or not math.isfinite(evidence)):
        raise ValueError("Invalid message or mechanism")
    values = asdict(p)
    if any(not math.isfinite(v) for v in values.values()) or p.attenuation <= -1:
        raise ValueError("Coefficients must be finite and attenuation > -1")
    if any(v < 0 for key, v in values.items() if key not in ("share_intercept", "attenuation")):
        raise ValueError("Protocol coefficients other than intercept/attenuation are nonnegative")


def _base_scores(pop, threat, credibility, evidence, mode, p):
    z = pop.dread * threat
    rw = mode in ("reweight", "both")
    direct = mode in ("direct", "both")
    cue = p.evidence_weight * evidence + p.credibility_weight * credibility
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            base = np.log(pop.prior) - np.log1p(-pop.prior)
            base = base + (cue / (1 + p.attenuation * z) if rw else cue)
            base = base + p.identity_weight * pop.identity * pop.congruence * (
                1 + p.identity_threat * z if rw else 1)
            if rw:
                base = base - p.skepticism * z
            intercept = (p.share_intercept + p.belief_share * base
                         + (p.direct_threat * z if direct else 0)
                         + p.expressive_identity * pop.identity * pop.congruence)
            w = p.belief_share * p.norm_weight + p.expressive_norm
        except FloatingPointError as exc:
            raise ValueError("Nonfinite model score from coefficient arithmetic") from exc
    if not np.isfinite(base).all() or not np.isfinite(intercept).all() or not math.isfinite(w):
        raise ValueError("Nonfinite model score")
    return base, intercept, w


def scores(pop, fractions, threat, credibility, evidence, mode, p=Parameters()):
    """Belief logit and amplification score at fixed exposure fractions.

    The structural form S=c(D)+(alpha_B*beta_N+alpha_N)*f makes the
    observational-equivalence comparison numerically stable.
    """
    _validate_population(pop, len(pop.prior))
    _validate_message(threat, credibility, evidence, mode, p)
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != pop.prior.shape or not np.isfinite(fractions).all() or np.any(
            (fractions < 0) | (fractions > 1)):
        raise ValueError("Exposure fractions must match the population and lie in [0,1]")
    base, intercept, w = _base_scores(pop, threat, credibility, evidence, mode, p)
    with np.errstate(over="raise", invalid="raise"):
        try:
            ell = base + p.norm_weight * fractions
            share = intercept + w * fractions
        except FloatingPointError as exc:
            raise ValueError("Nonfinite model score") from exc
    if not np.isfinite(ell).all() or not np.isfinite(share).all():
        raise ValueError("Nonfinite model score")
    return ell, share


def _threshold_logits(threshold):
    # Extended logit handles u=0 and u=1 without rounded-probability decisions.
    with np.errstate(divide="ignore"):
        return np.log(threshold) - np.log1p(-threshold)


def _initialize(graph, pop, threat, credibility, evidence, mode, p):
    degree = validate_graph(graph)
    n = len(degree)
    _validate_population(pop, n)
    _validate_message(threat, credibility, evidence, mode, p)
    base, intercept, w = _base_scores(pop, threat, credibility, evidence, mode, p)
    with np.errstate(over="raise", invalid="raise"):
        try:
            end_ell = base + p.norm_weight
            end_share = intercept + w
        except FloatingPointError as exc:
            raise ValueError("Nonfinite model score on the exposure domain") from exc
    if not np.isfinite(end_ell).all() or not np.isfinite(end_share).all():
        raise ValueError("Nonfinite score on the exposure domain")
    relayers = np.zeros(n, dtype=np.int64)
    shared = np.zeros(n, dtype=bool)
    shared[pop.seeds] = True
    exposed = shared.copy()
    belief = pop.prior.copy()
    belief[shared] = logistic(base[shared])
    at_share = np.full(n, np.nan)
    share_time = np.full(n, -1, dtype=np.int64)
    share_time[shared] = 0
    return (degree, base, intercept, w, _threshold_logits(pop.threshold), relayers,
            shared, exposed, belief, at_share, share_time)


def _summarize(pop, degree, base, intercept, w, relayers, shared, exposed,
               belief, at_share, share_time, history, schedule, keep_nodes):
    n = len(degree)
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[pop.seeds] = True
    eligible = ~seed_mask
    endogenous = shared & eligible
    low = endogenous & (at_share < 0.5)
    group0 = eligible & (np.arange(n) < n // 2)
    group1 = eligible & ~ (np.arange(n) < n // 2)
    seeded_groups = np.unique((pop.seeds >= n // 2).astype(int))
    if len(seeded_groups) == 1:
        local = group0 if seeded_groups[0] == 0 else group1
        other = group1 if seeded_groups[0] == 0 else group0
    else:
        local = other = None
    final_fractions = np.divide(relayers, degree, out=np.zeros(n), where=degree > 0)
    final_share_score = intercept + w * final_fractions
    share_probabilities = logistic(final_share_score)
    saturation = {
        "belief_zero": int(np.count_nonzero(belief == 0)),
        "belief_one": int(np.count_nonzero(belief == 1)),
        "propensity_zero": int(np.count_nonzero(share_probabilities == 0)),
        "propensity_one": int(np.count_nonzero(share_probabilities == 1)),
    }
    out = {
        "share_rate": float(shared[eligible].mean()),
        "local_share_rate": float(shared[local].mean()) if local is not None else None,
        "other_share_rate": float(shared[other].mean()) if other is not None else None,
        "group0_share_rate": float(shared[group0].mean()),
        "group1_share_rate": float(shared[group1].mean()),
        "exposure_rate": float(exposed[eligible].mean()),
        "mean_belief": float(belief[eligible].mean()),
        "group0_mean_belief": float(belief[group0].mean()),
        "group1_mean_belief": float(belief[group1].mean()),
        "mean_belief_change": float((belief - pop.prior)[eligible].mean()),
        "group0_belief_change": float((belief - pop.prior)[group0].mean()),
        "group1_belief_change": float((belief - pop.prior)[group1].mean()),
        "endorsement_rate": float((belief[eligible] >= .75).mean()),
        "endorsement_change": float(((belief[eligible] >= .75).astype(float)
                                     - (pop.prior[eligible] >= .75)).mean()),
        "low_belief_count": int(low.sum()),
        "low_belief_rate": float(low.sum() / eligible.sum()),
        "low_belief_fraction": float(low.sum() / endogenous.sum()) if endogenous.any() else None,
        "endogenous_sharers": int(endogenous.sum()),
        "no_endogenous_sharing": not bool(endogenous.any()),
        "belief_gap_change": float(abs(belief[group0].mean() - belief[group1].mean())
                                   - abs(pop.prior[group0].mean() - pop.prior[group1].mean())),
        "transmitting_generations": len(history),
        "schedule": schedule,
        "timing_unit": "broadcast_deliveries" if schedule == "asynchronous" else "synchronous_generations",
        "numerical_saturation": saturation,
    }
    if keep_nodes:
        out.update(belief=belief, shared=shared, exposed=exposed, at_share=at_share,
                   relayers=relayers, fractions=final_fractions, share_time=share_time,
                   history=history)
    return out


def simulate(graph, pop, threat, credibility, evidence=0.0, mode="both",
             p=Parameters(), keep_nodes=False):
    """Synchronous generations, including the final frontier's delivery."""
    state = _initialize(graph, pop, threat, credibility, evidence, mode, p)
    degree, base, intercept, w, threshold, v, shared, exposed, belief, at_share, share_time = state
    n = len(graph)
    frontier = pop.seeds.copy()
    generation = 0
    history = []
    while len(frontier):
        generation += 1
        if generation > n:
            raise RuntimeError("Finite-cascade bound violated")
        targets = np.concatenate([graph[j] for j in frontier])
        incoming = np.bincount(targets, minlength=n)
        receives = incoming > 0
        v += incoming
        if np.any(v > degree):
            raise RuntimeError("A neighbor broadcast more than once")
        exposed |= receives
        fractions = np.divide(v, degree, out=np.zeros(n), where=degree > 0)
        ell = base + p.norm_weight * fractions
        belief[receives] = logistic(ell[receives])
        new = receives & ~shared & (threshold < intercept + w * fractions)
        at_share[new] = belief[new]
        share_time[new] = generation
        shared |= new
        frontier = np.flatnonzero(new)
        history.append({"generation": generation, "new_sharers": int(new.sum()),
                        "all_sharers": int(shared.sum()), "exposed": int(exposed.sum())})
    return _summarize(pop, degree, base, intercept, w, v, shared, exposed, belief,
                      at_share, share_time, history, "synchronous", keep_nodes)


def simulate_async(graph, pop, threat, credibility, evidence=0.0, mode="both",
                   p=Parameters(), keep_nodes=False, seed=0):
    """Fair randomized one-broadcast-at-a-time reference implementation.

    Every activated agent's pending broadcast is eventually delivered once.
    It supports terminal-closure checks, not comparisons of duration or U.
    """
    state = _initialize(graph, pop, threat, credibility, evidence, mode, p)
    degree, base, intercept, w, threshold, v, shared, exposed, belief, at_share, share_time = state
    rng = np.random.default_rng(seed)
    pending = pop.seeds.tolist()
    history = []
    while pending:
        if len(history) >= len(graph):
            raise RuntimeError("Finite-cascade bound violated")
        index = int(rng.integers(len(pending)))
        node = pending[index]
        pending[index] = pending[-1]
        pending.pop()
        targets = graph[node]
        v[targets] += 1
        if np.any(v[targets] > degree[targets]):
            raise RuntimeError("A neighbor broadcast more than once")
        exposed[targets] = True
        fractions = v[targets] / degree[targets]
        belief[targets] = logistic(base[targets] + p.norm_weight * fractions)
        new_targets = targets[~shared[targets] & (threshold[targets] < intercept[targets] + w * fractions)]
        at_share[new_targets] = belief[new_targets]
        share_time[new_targets] = len(history) + 1
        shared[new_targets] = True
        pending.extend(new_targets.tolist())
        history.append({"generation": len(history) + 1, "broadcast_node": node,
                        "new_sharers": len(new_targets), "all_sharers": int(shared.sum()),
                        "exposed": int(exposed.sum())})
    return _summarize(pop, degree, base, intercept, w, v, shared, exposed, belief,
                      at_share, share_time, history, "asynchronous", keep_nodes)
