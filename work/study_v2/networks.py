"""Network generators and pre-outcome controls for protocol 2.0.

The block model fixes expected degree.  The nested rewiring control preserves
every actor's realized degree, but is deliberately not a uniform constrained
graph sampler.  Only NumPy and the Python standard library are required.
"""
from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from numbers import Integral, Real
from typing import Iterable

import numpy as np

Graph = tuple[np.ndarray, ...]


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_number(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def graph_from_edges(n: int, edges: Iterable[tuple[int, int]]) -> Graph:
    """Create a simple undirected graph without silently removing duplicates."""
    n = _positive_integer(n, "n")
    adjacency = [set() for _ in range(n)]
    for edge in edges:
        try:
            a, b = edge
        except (TypeError, ValueError) as exc:
            raise ValueError("Each edge must contain exactly two integer vertices") from exc
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in (a, b)):
            raise ValueError("Edge vertices must be integers")
        a, b = int(a), int(b)
        if a == b or not 0 <= a < n or not 0 <= b < n:
            raise ValueError("Edges must be loop-free and vertices must be in range")
        if b in adjacency[a]:
            raise ValueError("Duplicate undirected edge")
        adjacency[a].add(b)
        adjacency[b].add(a)
    return _from_sets(adjacency)


def _from_sets(adjacency: list[set[int]]) -> Graph:
    return tuple(np.asarray(sorted(neighbors), dtype=np.int64) for neighbors in adjacency)


def validate_graph(graph) -> bool:
    """Raise on invalid adjacency; return True for a simple symmetric graph."""
    try:
        n = len(graph)
    except TypeError as exc:
        raise ValueError("Graph must be a sequence of adjacency rows") from exc
    if n < 1:
        raise ValueError("Graph needs at least one vertex")
    rows = []
    for i, neighbors in enumerate(graph):
        arr = np.asarray(neighbors)
        if arr.ndim != 1:
            raise ValueError("Adjacency rows must be one-dimensional")
        # Empty Python lists naturally have float dtype and contain no invalid vertex.
        if arr.size and (arr.dtype.kind not in "iu" or arr.dtype.kind == "b"):
            raise ValueError("Neighbor vertices must be integers")
        values = [int(j) for j in arr]
        if len(values) != len(set(values)):
            raise ValueError("Duplicate adjacency entry")
        if any(j == i or not 0 <= j < n for j in values):
            raise ValueError("Adjacency must be loop-free and in range")
        rows.append(set(values))
    for i, neighbors in enumerate(rows):
        if any(i not in rows[j] for j in neighbors):
            raise ValueError("Graph must be undirected and symmetric")
    return True


def block_graph(n: int, degree: float, mixing: float, seed) -> Graph:
    """Sample independent Bernoulli SBM edges at fixed expected degree."""
    n = _positive_integer(n, "n")
    degree = _finite_number(degree, "degree")
    mixing = _finite_number(mixing, "mixing")
    if n < 4 or n % 2 or degree < 0 or not 0 <= mixing <= 1:
        raise ValueError("Need even n >= 4, nonnegative degree, and mixing in [0,1]")
    half = n // 2
    p_in = degree * (1 - mixing) / (half - 1)
    p_out = degree * mixing / half
    if not 0 <= p_in <= 1 or not 0 <= p_out <= 1:
        raise ValueError("Block edge probabilities must be in [0,1]")
    rng = np.random.default_rng(seed)
    edges = []
    for offset in (0, half):
        rows, cols = np.where(np.triu(rng.random((half, half)) < p_in, k=1))
        edges.extend(zip((rows + offset).tolist(), (cols + offset).tolist()))
    rows, cols = np.where(rng.random((half, half)) < p_out)
    edges.extend(zip(rows.tolist(), (cols + half).tolist()))
    return graph_from_edges(n, edges)


def graph_digest(graph) -> str:
    """Canonical SHA-256, invariant to adjacency order and integer dtype."""
    validate_graph(graph)
    digest = hashlib.sha256()
    digest.update(np.asarray([len(graph)], dtype="<u8").tobytes())
    for neighbors in graph:
        row = np.asarray(sorted(int(j) for j in neighbors), dtype="<u8")
        digest.update(np.asarray([len(row)], dtype="<u8").tobytes())
        digest.update(row.tobytes())
    return digest.hexdigest()


def graph_diagnostics(graph) -> dict:
    """Exact realized block statistics and mean local clustering (isolates=0)."""
    validate_graph(graph)
    n = len(graph)
    half = n // 2
    adjacency = [set(int(j) for j in row) for row in graph]
    degrees = np.asarray([len(row) for row in adjacency], dtype=np.int64)
    edge_count = int(degrees.sum() // 2)
    cross_edges = sum(1 for i in range(half) for j in adjacency[i] if j >= half)
    unseen = set(range(n))
    components = []
    while unseen:
        stack = [unseen.pop()]
        size = 0
        while stack:
            i = stack.pop()
            size += 1
            for j in adjacency[i]:
                if j in unseen:
                    unseen.remove(j)
                    stack.append(j)
        components.append(size)
    components.sort(reverse=True)
    clustering_sum = 0.0
    for i, neighbors in enumerate(adjacency):
        k = len(neighbors)
        if k > 1:
            # The intersections count each edge among i's neighbors twice.
            twice_links = sum(len(neighbors & adjacency[j]) for j in neighbors)
            clustering_sum += twice_links / (k * (k - 1))
    if edge_count:
        degree_total = 2 * edge_count
        shares = [degrees[:half].sum() / degree_total, degrees[half:].sum() / degree_total]
        modularity = 1 - cross_edges / edge_count - sum(float(s) ** 2 for s in shares)
    else:
        modularity = 0.0
    realized_mixing = cross_edges / edge_count if edge_count else 0.0
    clustering = clustering_sum / n
    return {
        "n": n,
        "edge_count": edge_count,
        "cross_edges": cross_edges,
        "mean_degree": float(degrees.mean()),
        "degree_min": int(degrees.min()),
        "degree_max": int(degrees.max()),
        "realized_mixing": float(realized_mixing),
        "mixing": float(realized_mixing),
        "partition_modularity": float(modularity),
        "components": len(components),
        "component_sizes": components,
        "largest_component_fraction": components[0] / n,
        "isolates": int(np.count_nonzero(degrees == 0)),
        "clustering": float(clustering),
        "mean_local_clustering": float(clustering),
    }


class RewiringError(RuntimeError):
    """Pre-outcome graph feasibility failure with machine-readable diagnostics."""

    def __init__(self, message: str, metadata: dict):
        super().__init__(message)
        self.metadata = metadata


def _nearest_parity_count(target: float, edges: int, parity: int) -> int:
    # Decimal target values in the manifest are the intended fractions; exact
    # arithmetic prevents binary-float noise from reversing a downward tie.
    raw = Fraction(str(target)) * edges
    lower = parity + 2 * ((raw - parity) // 2)
    candidates = [v for v in (lower, lower + 2) if 0 <= v <= edges]
    if not candidates:
        raise ValueError("No parity-compatible edge count exists")
    # Downward tie-breaking, including exact half-way integer targets.
    return min(candidates, key=lambda v: (abs(v - raw), v))


def degree_preserving_chain(graph, targets=(0.15, 0.5), seed=0,
                            max_attempts_per_swap: int = 1000) -> dict[float, tuple[Graph, dict]]:
    """Increase block mixing along a nested simple-graph, fixed-degree chain.

    Each accepted operation removes AA and BB edges and inserts two AB edges.
    Cross-edge count therefore changes by two. Targets are rounded to the
    nearest count of the source parity, with lower-count tie-breaking.  Failure
    raises RewiringError; neither targets nor graph seeds are silently changed.
    """
    validate_graph(graph)
    n = len(graph)
    if n < 4 or n % 2:
        raise ValueError("The two-block control needs even n >= 4")
    max_attempts_per_swap = _positive_integer(max_attempts_per_swap, "max_attempts_per_swap")
    targets = tuple(_finite_number(t, "target") for t in targets)
    if any(not 0 <= t <= 1 for t in targets) or any(b <= a for a, b in zip(targets, targets[1:])):
        raise ValueError("Targets must be strictly increasing and in [0,1]")
    half = n // 2
    adjacency = [set(int(j) for j in row) for row in graph]
    source_degrees = np.asarray([len(row) for row in adjacency], dtype=np.int64)
    edge_count = int(source_degrees.sum() // 2)
    internal_a, internal_b = [], []
    cross_count = 0
    for i, neighbors in enumerate(adjacency):
        for j in sorted(neighbors):
            if j <= i:
                continue
            if i < half <= j:
                cross_count += 1
            elif i < half:
                internal_a.append((i, j))
            else:
                internal_b.append((i, j))
    source_cross = cross_count
    parity = cross_count % 2
    source_hash = graph_digest(graph)
    degree_hash = hashlib.sha256(source_degrees.astype("<u8").tobytes()).hexdigest()
    rng = np.random.default_rng(seed)
    cumulative_attempts = cumulative_accepted = cumulative_rejections = 0
    previous_hash = source_hash
    previous_mix = source_cross / edge_count if edge_count else 0.0
    out = {}
    for target in targets:
        metadata = {
            "algorithm": "nested-AA-BB-to-two-AB-v1",
            "uniform_constrained_sample": False,
            "target_mixing": target,
            "rounding": "nearest source-parity-compatible cross-edge count; ties downward",
            "n": n,
            "edge_count": edge_count,
            "source_cross_edges": source_cross,
            "source_mixing": source_cross / edge_count if edge_count else 0.0,
            "input_mixing": previous_mix,
            "reference_graph_sha256": source_hash,
            "previous_graph_sha256": previous_hash,
            "degree_sha256": degree_hash,
            "max_attempts_per_swap": max_attempts_per_swap,
            "attempts": 0,
            "accepted_swaps": 0,
            "duplicate_rejections": 0,
        }
        if edge_count == 0:
            if target != 0:
                metadata.update(status="failed", reason="zero edges have no nonzero mixing target")
                raise RewiringError(metadata["reason"], metadata)
            target_count = 0
        else:
            target_count = _nearest_parity_count(target, edge_count, parity)
        metadata["target_cross_edges"] = target_count
        metadata["input_cross_edges"] = cross_count
        if target_count < cross_count:
            metadata.update(status="failed", reason="target requires decreasing mixing")
            raise RewiringError(metadata["reason"], metadata)
        # Necessary capacity bounds, not a claim of global feasibility.
        capacity = min(cross_count + 2 * min(len(internal_a), len(internal_b)), half * half)
        metadata["necessary_cross_edge_capacity_bound"] = capacity
        if target_count > capacity:
            metadata.update(status="failed", reason="insufficient internal-edge or cross-pair capacity")
            raise RewiringError(metadata["reason"], metadata)
        while cross_count < target_count:
            accepted = False
            for _ in range(max_attempts_per_swap):
                if not internal_a or not internal_b:
                    metadata.update(status="failed", reason="no paired internal edges remain")
                    raise RewiringError(metadata["reason"], metadata)
                ia = int(rng.integers(len(internal_a)))
                ib = int(rng.integers(len(internal_b)))
                a, b = internal_a[ia]
                c, d = internal_b[ib]
                if int(rng.integers(2)):
                    c, d = d, c
                metadata["attempts"] += 1
                cumulative_attempts += 1
                if c in adjacency[a] or d in adjacency[b]:
                    metadata["duplicate_rejections"] += 1
                    cumulative_rejections += 1
                    continue
                adjacency[a].remove(b); adjacency[b].remove(a)
                adjacency[c].remove(d); adjacency[d].remove(c)
                adjacency[a].add(c); adjacency[c].add(a)
                adjacency[b].add(d); adjacency[d].add(b)
                internal_a[ia] = internal_a[-1]; internal_a.pop()
                internal_b[ib] = internal_b[-1]; internal_b.pop()
                cross_count += 2
                metadata["accepted_swaps"] += 1
                cumulative_accepted += 1
                accepted = True
                break
            if not accepted:
                metadata.update(status="failed", reason="proposal limit reached without a valid swap",
                                achieved_cross_edges=cross_count,
                                achieved_mixing=cross_count / edge_count)
                raise RewiringError(metadata["reason"], metadata)
        new_graph = _from_sets(adjacency)
        validate_graph(new_graph)
        new_degrees = np.asarray([len(row) for row in new_graph], dtype=np.int64)
        degrees_preserved = bool(np.array_equal(source_degrees, new_degrees))
        edges_preserved = int(new_degrees.sum() // 2) == edge_count
        if not degrees_preserved or not edges_preserved:
            raise RuntimeError("Internal error: degree-preserving control changed graph degrees")
        actual_cross = sum(1 for i in range(half) for j in adjacency[i] if j >= half)
        if actual_cross != target_count:
            raise RuntimeError("Internal error: target cross-edge count disagrees with graph")
        new_hash = graph_digest(new_graph)
        metadata.update(
            status="completed", achieved_cross_edges=actual_cross,
            achieved_mixing=actual_cross / edge_count if edge_count else 0.0,
            cumulative_attempts=cumulative_attempts,
            cumulative_accepted_swaps=cumulative_accepted,
            cumulative_duplicate_rejections=cumulative_rejections,
            actor_degrees_preserved=degrees_preserved, edge_count_preserved=edges_preserved,
            graph_sha256=new_hash,
        )
        out[target] = (new_graph, metadata)
        previous_hash = new_hash
        previous_mix = metadata["achieved_mixing"]
    if graph_digest(graph) != source_hash:
        raise RuntimeError("Internal error: source graph was modified")
    return out
