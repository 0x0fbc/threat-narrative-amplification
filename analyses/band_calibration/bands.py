"""Simultaneous Monte Carlo bands shared by every empirical analysis.

max_deviation_bands is a port of paired_bootstrap() in the frozen replication package
(replication/work/manuscript/statistics/analyze_confirmation.py): complete units are
resampled, the largest absolute standardized deviation over all contrasts is recorded for
each resample, and its upper order statistic multiplies the standard errors. "fixed_SE"
standardizes by the original standard error (the manuscript's original method);
"studentized" standardizes by each resample's own standard error (the dated amendment).

posterior_max_bands applies the same max-statistic construction to posterior draws.
"""
from __future__ import annotations

import math

import numpy as np

METHODS = ("fixed_SE", "studentized")


def _order_statistic(values, coverage):
    """Upper order statistic; keeps +inf instead of interpolating through it."""
    values = np.sort(np.asarray(values, dtype=float))
    return float(values[int(math.ceil(coverage * (len(values) - 1)))])


def _strata_rows(strata, n):
    """Sorted stratum labels and, for each, the ascending row positions. One label per row."""
    labels = np.asarray(strata)
    if labels.ndim != 1 or labels.shape[0] != n:
        raise ValueError("strata must be a one-dimensional array with one label per row")
    names = np.unique(labels)
    rows = [np.flatnonzero(labels == name) for name in names]
    if min(len(r) for r in rows) < 2:
        raise ValueError("every stratum needs at least 2 rows")
    return names, rows


def stratified_indices(strata, rng, size):
    """`size` resamples of the row positions, drawn with replacement within each stratum.

    Returns an integer array (size, n). Columns are ordered by sorted stratum label, so stratum h
    occupies a contiguous block of m_h columns and every resample keeps every stratum size.
    """
    _, rows = _strata_rows(strata, len(np.asarray(strata)))
    return np.concatenate([r[rng.integers(0, len(r), size=(size, len(r)))] for r in rows], axis=1)


def _stratified_variance_of_mean(values, rows, n, axis):
    """sum_h (m_h / n)^2 var_h / m_h, with var_h = 0 where a stratum is constant.

    `values` holds the units along `axis`; rows are the (contiguous or not) positions of each stratum.
    """
    total = 0.0
    for r in rows:
        block = np.take(values, r, axis=axis)
        var = block.var(axis=axis, ddof=1)
        var = np.where(np.all(block == np.take(block, [0], axis=axis), axis=axis), 0.0, var)
        total = total + (len(r) / n) ** 2 * var / len(r)
    return total


def max_deviation_bands(matrix, seed, replicates=5000, coverage=0.95, chunk=128, strata=None):
    """Bands for the column means of a (units x contrasts) matrix.

    strata: optional one label per row. Units are then resampled with replacement within their
    stratum (every stratum size is kept in every resample), and the standard error of a mean is
    the stratified one, sum_h (m_h / n)^2 var_h / m_h, in the sample and in each resample. Each
    stratum needs at least 2 rows. With strata=None nothing changes: the output is bit-identical
    to the unstratified implementation.

    Returns a dict with per-contrast arrays "estimate", "standard_error", "valid", and for
    each method in METHODS a dict with "critical", "lower", "upper" (NaN where a contrast
    is not estimable or the critical value is infinite) and "finite".
    """
    X = np.asarray(matrix, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or not np.isfinite(X).all():
        raise ValueError("matrix must be finite with shape (units >= 2, contrasts)")
    n, p = X.shape
    mean = X.mean(axis=0)
    if strata is None:
        se = X.std(axis=0, ddof=1) / np.sqrt(n)
        constant = np.all(X == X[:1], axis=0)
        se[constant] = 0
    else:
        names, rows = _strata_rows(strata, n)
        se = np.sqrt(_stratified_variance_of_mean(X, rows, n, axis=0))
        blocks, start = [], 0
        for r in rows:
            blocks.append(np.arange(start, start + len(r)))
            start += len(r)
    valid = se > 0
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    max_fixed = np.zeros(replicates)
    max_t = np.zeros(replicates)
    infinite_replicates = 0
    for start in range(0, replicates, chunk):
        size = min(chunk, replicates - start)
        if strata is None:
            indices = rng.integers(0, n, size=(size, n))
        else:
            indices = stratified_indices(strata, rng, size)
        if not valid.any():
            continue
        samples = X[indices][:, :, valid]
        means = samples.mean(axis=1)
        delta = np.abs(means - mean[valid])
        max_fixed[start:start + size] = (delta / se[valid]).max(axis=1)
        if strata is None:
            star_se = samples.std(axis=1, ddof=1) / np.sqrt(n)
            star_se[np.all(samples == samples[:, :1, :], axis=1)] = 0
        else:
            star_se = np.sqrt(_stratified_variance_of_mean(samples, blocks, n, axis=1))
        zero = star_se == 0
        student = np.divide(delta, star_se, out=np.full_like(delta, np.inf), where=~zero)
        student[zero & (delta == 0)] = 0
        maximum = student.max(axis=1)
        infinite_replicates += int(np.isinf(maximum).sum())
        max_t[start:start + size] = maximum
    result = {
        "estimate": mean, "standard_error": se, "valid": valid, "units": n, "contrasts": p,
        "replicates": replicates, "coverage": coverage, "seed": seed,
        "infinite_replicates": infinite_replicates,
    }
    if strata is not None:
        result["strata"] = {"labels": names.tolist(), "sizes": [len(r) for r in rows]}
    for name, maxima in (("fixed_SE", max_fixed), ("studentized", max_t)):
        critical = _order_statistic(maxima, coverage) if valid.any() else float("nan")
        finite = bool(np.isfinite(critical))
        half = np.where(valid, critical * se, np.nan) if finite else np.full(p, np.nan)
        result[name] = {"critical": critical, "finite": finite,
                        "lower": mean - half, "upper": mean + half}
    return result


def posterior_max_bands(draws, coverage=0.95):
    """Simultaneous and pointwise bands from posterior draws with shape (draws, parameters)."""
    D = np.asarray(draws, dtype=float)
    if D.ndim != 2 or D.shape[0] < 100 or not np.isfinite(D).all():
        raise ValueError("draws must be finite with shape (draws >= 100, parameters)")
    mean = D.mean(axis=0)
    sd = D.std(axis=0, ddof=1)
    if not (sd > 0).all():
        raise ValueError("a parameter has zero posterior spread")
    critical = _order_statistic(np.abs((D - mean) / sd).max(axis=1), coverage)
    tail = (1 - coverage) / 2
    return {
        "estimate": mean, "posterior_sd": sd, "critical": critical, "coverage": coverage,
        "lower": mean - critical * sd, "upper": mean + critical * sd,
        "pointwise_lower": np.quantile(D, tail, axis=0),
        "pointwise_upper": np.quantile(D, 1 - tail, axis=0),
    }


def endpoint_mcse(draws, chain_ids, coverage=0.95):
    """Monte Carlo standard error of the simultaneous-band endpoints by batch means.

    Each chain is split in half; bands are recomputed on every half-chain batch.
    """
    D = np.asarray(draws, dtype=float)
    chain_ids = np.asarray(chain_ids)
    batches = []
    for chain in np.unique(chain_ids):
        rows = np.flatnonzero(chain_ids == chain)
        half = len(rows) // 2
        batches += [rows[:half], rows[half:2 * half]]
    lower = np.array([posterior_max_bands(D[rows], coverage)["lower"] for rows in batches])
    upper = np.array([posterior_max_bands(D[rows], coverage)["upper"] for rows in batches])
    scale = np.sqrt(len(batches))
    return {"batches": len(batches), "lower_mcse": lower.std(axis=0, ddof=1) / scale,
            "upper_mcse": upper.std(axis=0, ddof=1) / scale}


def simulate_coverage(units, contrasts, correlation, replications, seed,
                      replicates=1000, coverage=0.95, distribution="normal"):
    """Fraction of simulated data sets whose bands contain every true mean (truth = 0).

    distribution: "normal", or "bernoulli" (centered 0/1 outcomes with success rate 0.3,
    made dependent through a shared normal factor) for count-like contrasts.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, units, contrasts]))
    load = math.sqrt(correlation)
    rest = math.sqrt(1 - correlation)
    hits = {name: 0 for name in METHODS}
    finite = {name: 0 for name in METHODS}
    for r in range(replications):
        latent = (load * rng.standard_normal((units, 1))
                  + rest * rng.standard_normal((units, contrasts)))
        if distribution == "normal":
            X = latent
        elif distribution == "bernoulli":
            X = (latent < -0.5244005127080407).astype(float) - 0.3   # Phi(-0.5244) = 0.3
        else:
            raise ValueError(distribution)
        bands = max_deviation_bands(X, seed=[seed, r], replicates=replicates, coverage=coverage)
        for name in METHODS:
            band = bands[name]
            if not band["finite"]:
                continue
            finite[name] += 1
            ok = bands["valid"]
            hits[name] += bool(np.all((band["lower"][ok] <= 0) & (0 <= band["upper"][ok])))
    return {"units": units, "contrasts": contrasts, "correlation": correlation,
            "distribution": distribution, "replications": replications,
            "nominal": coverage,
            "coverage": {name: hits[name] / replications for name in METHODS},
            "finite_fraction": {name: finite[name] / replications for name in METHODS},
            "monte_carlo_se": math.sqrt(coverage * (1 - coverage) / replications)}


def calibrate_on_matrix(matrix, replications, seed, mode="resample",
                        replicates=1000, coverage=0.95, strata=None):
    """Coverage of the bands when the observed matrix is treated as the population.

    mode "resample": units are drawn with replacement from the observed rows (double
    bootstrap). mode "gaussian": rows are drawn from a normal law with the observed mean
    and covariance. The truth is the observed column mean. Contrasts that are constant in
    a simulated data set are not estimable there and are left out of that data set's check.

    strata: optional one label per row. Both modes then work within strata (rows redrawn within
    their stratum, or a normal law with each stratum's own mean and covariance), the stratum sizes
    are those of the observed matrix, and the bands are the stratified ones of max_deviation_bands.
    With strata=None the computation and its random stream are unchanged.
    """
    X = np.asarray(matrix, dtype=float)
    n, p = X.shape
    truth = X.mean(axis=0)
    centered = X - truth
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7919, {"resample": 0, "gaussian": 1}[mode]]))
    hits = {name: 0 for name in METHODS}
    finite = {name: 0 for name in METHODS}
    if strata is not None:
        names, rows = _strata_rows(strata, n)
        sample_strata = np.repeat(names, [len(r) for r in rows])
        order = np.concatenate(rows)
    for r in range(replications):
        if strata is None:
            if mode == "resample":
                sample = X[rng.integers(0, n, size=n)]
            else:
                sample = truth + rng.standard_normal((n, n)) @ centered / math.sqrt(n - 1)
            bands = max_deviation_bands(sample, seed=[seed, r], replicates=replicates, coverage=coverage)
        else:
            if mode == "resample":
                sample = X[stratified_indices(strata, rng, 1)[0]]
            else:
                parts = []
                for rows_h in rows:
                    block = X[rows_h]
                    centre = block.mean(axis=0)
                    parts.append(centre + rng.standard_normal((len(rows_h), len(rows_h)))
                                 @ (block - centre) / math.sqrt(len(rows_h) - 1))
                sample = np.concatenate(parts, axis=0)
            bands = max_deviation_bands(sample, seed=[seed, r], replicates=replicates,
                                        coverage=coverage, strata=sample_strata)
        ok = bands["valid"]
        for name in METHODS:
            band = bands[name]
            if not band["finite"]:
                continue
            finite[name] += 1
            hits[name] += bool(np.all((band["lower"][ok] <= truth[ok]) & (truth[ok] <= band["upper"][ok])))
    result = {"units": n, "contrasts": p, "mode": mode, "replications": replications,
              "replicates": replicates, "nominal": coverage,
              "coverage": {name: hits[name] / replications for name in METHODS},
              "finite_fraction": {name: finite[name] / replications for name in METHODS},
              "monte_carlo_se": math.sqrt(coverage * (1 - coverage) / replications)}
    if strata is not None:
        result["strata"] = {"labels": names.tolist(), "sizes": [len(r) for r in rows]}
    return result
