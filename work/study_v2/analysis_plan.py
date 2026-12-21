"""Prospective contrast registry for protocol 2.0, with no outcome access.

Each contrast is a linear combination of physical scenario outcomes within a
graph-label block and behavioral draw. Average the two draws in a block before
resampling complete paired graph-label blocks. Cached aliases never become
additional observations. This module depends only on design.py and stdlib.
"""
from collections import Counter
from itertools import product
import json
from design import Design, MU, ANCHOR, Q, ENDQ, BETA, CONTROL_BETA, ACTIVE


PRIMARY_METRICS = ("share_rate", "mean_belief")
SUPPORTING_METRICS = ("group1_share_rate", "low_belief_rate",
                      "group0_mean_belief", "group1_mean_belief")
EXPECTED_FAMILY_COUNTS = {
    "primary": 792,
    "supporting": 1296,
    "M2": 192,
    "M3": 144,
    "M5": 216,
    "M6": 216,
    "M7": 144,
    "M8": 216,
    "M9": 216,
    "M10": 144,
    "M11": 1344,
    "M12": 256,
}


def _weights(terms):
    """Combine repeated physical IDs and cancel exact zero weights."""
    combined = {}
    for ident, value in terms:
        combined[ident] = combined.get(ident, 0.0) + float(value)
    return {ident: value for ident, value in sorted(combined.items()) if value != 0}


def _condition(scenario):
    return {"mu": scenario.mu, "q": scenario.q, "beta_N": scenario.beta_N,
            "mode": scenario.mode, "setting": scenario.setting,
            "threat": scenario.threat}


def build_contrasts(design=None):
    """Return the complete JSON-friendly registry, including structural zeros.

    graph_count is the number of matched graph-label blocks used for this
    contrast, not the number available in a reused main-study scenario.
    """
    d = design if design is not None else Design()
    result = []
    serials = Counter()

    def add(family, kind, metric, terms, graph_count, condition):
        weights = _weights(terms)
        for ident in weights:
            if ident not in d.by_id:
                raise AssertionError(f"Unresolved physical scenario: {ident}")
            scenario = d.by_id[ident]
            if scenario.graphs < graph_count or scenario.draws < 2:
                raise AssertionError("Contrast requests unavailable matched replications")
        if sum(weights.values()) != 0:
            raise AssertionError("An outcome contrast must have zero total weight")
        serial = serials[family]
        serials[family] += 1
        result.append({
            "id": f"{family}-{serial:05d}",
            "family": family,
            "kind": kind,
            "metric": metric,
            "graph_count": graph_count,
            "draws": 2,
            "weights": weights,
            "structurally_zero": not bool(weights),
            "condition": condition,
        })

    # Primary endpoint effects: 324 active cases x two outcomes = 648.
    for mu, q, beta, mode in product(MU, Q, BETA, ACTIVE):
        high = d.main(mu, q, beta, 1, mode)
        low = d.main(mu, q, beta, 0, mode)
        condition = {"mu": mu, "q": q, "beta_N": beta, "mode": mode,
                     "D_high": 1.0, "D_low": 0.0}
        for metric in PRIMARY_METRICS:
            add("primary", "endpoint_threat_effect", metric,
                [(high, 1), (low, -1)], 30, condition)
        for metric in SUPPORTING_METRICS:
            add("supporting", "endpoint_threat_effect", metric,
                [(high, 1), (low, -1)], 30, condition)

    # Direct differences in threat effects, rather than differences in significance.
    for mu_low, mu_high in ((.02, .15), (.15, .50)):
        for q, beta, mode in product(Q, BETA, ACTIVE):
            terms = [
                (d.main(mu_high, q, beta, 1, mode), 1),
                (d.main(mu_high, q, beta, 0, mode), -1),
                (d.main(mu_low, q, beta, 1, mode), -1),
                (d.main(mu_low, q, beta, 0, mode), 1),
            ]
            condition = {"mu_low": mu_low, "mu_high": mu_high, "q": q,
                         "beta_N": beta, "mode": mode,
                         "D_high": 1.0, "D_low": 0.0}
            for metric in PRIMARY_METRICS:
                add("primary", "difference_in_threat_effect_by_mixing", metric,
                    terms, 30, condition)

    # The alpha_D and midpoint extensions use their declared main-study baselines.
    for s in d.scenarios:
        if s.module not in ("M2", "M3"):
            continue
        kind = "endpoint_threat_effect" if s.module == "M2" else "midpoint_threat_effect"
        for metric in PRIMARY_METRICS:
            add(s.module, kind, metric, [(s.id, 1), (s.baseline_id, -1)],
                30, _condition(s))

    def control_effect(module, high, low, main_high, main_low, graphs, condition):
        for metric in PRIMARY_METRICS:
            add(module, "within_control_threat_effect", metric,
                [(high, 1), (low, -1)], graphs, condition)
            add(module, "control_minus_main_threat_effect", metric,
                [(high, 1), (low, -1), (main_high, -1), (main_low, 1)],
                graphs, condition)

    # Physical high-threat scenarios for ordinary controls. M6 is handled below
    # because its unchanged mu=.02 reference is an alias, not a physical M6 row.
    for s in d.scenarios:
        if s.module not in ("M5", "M7", "M8", "M9", "M11", "M12") or s.threat == 0:
            continue
        main_high = d.main(s.mu, s.q, s.beta_N, 1, s.mode)
        main_low = d.main(s.mu, s.q, s.beta_N, 0, s.mode)
        control_effect(s.module, s.id, s.baseline_id, main_high, main_low,
                       s.graphs, _condition(s))

    # Full logical M6 grid, including the cached reference at the original mixing.
    degree_index = {(s.mu, s.q, s.beta_N, s.threat, s.mode): s
                    for s in d.scenarios if s.module == "M6"}
    for mu, q, beta, mode in product(ANCHOR, ENDQ, CONTROL_BETA, ACTIVE):
        main_high = d.main(mu, q, beta, 1, mode)
        main_low = d.main(mu, q, beta, 0, mode)
        if mu == .02:
            high, low = main_high, main_low
        else:
            scenario = degree_index[(mu, q, beta, 1.0, mode)]
            high, low = scenario.id, scenario.baseline_id
        condition = {"mu": mu, "q": q, "beta_N": beta, "mode": mode,
                     "graph_kind": "degree_chain", "D_high": 1.0, "D_low": 0.0,
                     "cached_reference": mu == .02}
        control_effect("M6", high, low, main_high, main_low, 20, condition)

    # M10 has no direct threat coefficient. Its h=0 threat effect is the exact
    # zero alias, while its comparison to the ordinary direct pathway is not zero.
    m10_bases = [s for s in d.scenarios if s.module == "M10" and s.threat == 0]
    m10_high = {(s.mu, s.q, s.beta_N): s.id for s in d.scenarios
                if s.module == "M10" and s.threat == 1}
    for base in m10_bases:
        for h, main_mode in ((0, "direct"), (1, "both")):
            high = base.id if h == 0 else m10_high[(base.mu, base.q, base.beta_N)]
            condition = {"mu": base.mu, "q": base.q, "beta_N": base.beta_N,
                         "h": h, "main_mode": main_mode,
                         "D_high": 1.0, "D_low": 0.0}
            control_effect("M10", high, base.id,
                           d.main(base.mu, base.q, base.beta_N, 1, main_mode),
                           d.main(base.mu, base.q, base.beta_N, 0, main_mode),
                           20, condition)

    counts = Counter(c["family"] for c in result)
    if dict(counts) != EXPECTED_FAMILY_COUNTS:
        raise AssertionError({"actual": dict(counts), "expected": EXPECTED_FAMILY_COUNTS})
    if len({c["id"] for c in result}) != len(result):
        raise AssertionError("Duplicate contrast IDs")
    return result


def equality_checks(design=None):
    """M4 structural checks, deliberately outside hypothesis-test families."""
    d = design if design is not None else Design()
    public = ["shared", "exposed", "relayers", "fractions", "share_time", "history",
              "transmitting_generations"]
    return [{"id": f"M4-equality-{s.id}", "scenario_id": s.id,
             "reference_id": s.reference_id, "graph_count": 20, "draws": 2,
             "required_equal": public.copy(),
             "not_required_equal": ["belief", "at_share", "low_belief_rate", "low_belief_fraction"],
             "belief_comparison": "Descriptive paired differences; not an additional hypothesis family"}
            for s in d.scenarios if s.module == "M4"]


def analysis_manifest(design=None):
    """Return a serializable prospective analysis specification."""
    d = design if design is not None else Design()
    contrasts = build_contrasts(d)
    counts = Counter(c["family"] for c in contrasts)
    zero_counts = Counter(c["family"] for c in contrasts if c["structurally_zero"])
    return {
        "protocol_version": "2.0",
        "status": "Prospective contrast registry; no new main-study outcomes inspected",
        "unit": "Mean of two behavioral draws within a matched graph-label block",
        "metrics": {"R": "share_rate", "B": "mean_belief", "C": "group1_share_rate",
                    "U": "low_belief_rate", "B_A": "group0_mean_belief", "B_B": "group1_mean_belief"},
        "families": dict(counts),
        "structurally_zero_by_family": dict(zero_counts),
        "total_contrasts_including_structural_zeros": len(contrasts),
        "inference": {
            "coverage": .95,
            "coverage_scope": "Simultaneous within each named family, not jointly across all families",
            "primary_joint_family": {"name": "primary", "contrasts": 792,
                                     "endpoint_effects": 648, "mixing_interactions": 144},
            "bootstrap_replicates": 5000,
            "resampling": "Resample complete graph-label blocks, preserving the entire paired contrast vector",
            "band": "Maximum standardized bootstrap deviation within family",
            "zero_variance": "Verified structural zeros receive constant zero bands and are omitted from standardization; other zero-SE estimates are flagged not estimable",
            "replication": "Fixed after the independent implementation pilot; no stopping on favorable outcomes",
            "interpretation": "Monte Carlo uncertainty within the simulator, not human-population uncertainty",
        },
        "regime_rules": {
            "material_amplification": "Lower primary bound for delta R > margin",
            "no_material_net_belief_increase": "Upper primary bound for delta B < margin",
            "dissociation": "Both preceding conditions in the same endpoint case",
            "approximately_unchanged_belief": "Entire primary band for delta B inside [-margin,+margin]",
            "belief_decrease": "Upper primary bound for delta B < 0",
            "main_margin": .02,
            "sensitivity_margins": [.01, .05],
        },
        "contrasts": contrasts,
        "M4_structural_checks": equality_checks(d),
    }


if __name__ == "__main__":
    manifest = analysis_manifest()
    print(json.dumps({key: manifest[key] for key in (
        "protocol_version", "families", "structurally_zero_by_family",
        "total_contrasts_including_structural_zeros")}, indent=2))
