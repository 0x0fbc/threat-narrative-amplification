"""Descriptive fixed-w main-study figure; no inferential error bars.

Uses M4's three nonreference allocations and the first 20 matching M1 blocks.
The complete data stream and frozen design are verified before aggregation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

from figures import _load_style, _load_plotting, _font_name, _style_axes, _save_figure


MU = (.02, .15, .50)
Q = (.2, .8)
BETA = (0., .5, 1., 2.5)
METRICS = ("share_rate", "mean_belief", "group0_share_rate", "group1_share_rate")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_fixed_w(main_dir, execution_plan, output_dir=None, style_path=None, packages=None):
    main = Path(main_dir).resolve()
    execution_path = Path(execution_plan).resolve()
    output = Path(output_dir).resolve() if output_dir else main / "figures"
    run_path = main / "run_manifest.json"
    analysis_path = main / "analysis" / "analysis_results.json"
    results_path = main / "results.jsonl"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    config = run.get("configuration", {})
    if (run.get("status") != "complete" or config.get("family") != "main"
            or config.get("main_study_results") is not True
            or run.get("completed_executions") != 62560
            or analysis.get("dataset_role") != "main"
            or str(analysis.get("protocol_version")) != "2.0"
            or str(execution.get("protocol_version")) != "2.0"):
        raise ValueError("This figure requires the complete protocol-2.0 main study, not a pilot")
    provenance = analysis.get("provenance", {})
    execution_hash, results_hash = _sha(execution_path), _sha(results_path)
    if execution_hash != provenance.get("execution_plan_sha256"):
        raise ValueError("Frozen execution plan does not match the analyzed main study")
    if results_hash != provenance.get("results_file_sha256"):
        raise ValueError("Results file does not match the analyzed main study")
    output.mkdir(parents=True, exist_ok=True)
    style, style_source = _load_style(style_path)
    matplotlib, plt, np = _load_plotting(output, packages)
    # Import the analyzer only after the plotting dependency path is resolved.
    # Its loader validates every physical identity, replication, and metric.
    from analyze import load_results
    arrays, scientific_hash, row_count = load_results(results_path, execution, METRICS, family="main")
    if scientific_hash != run.get("scientific_results_sha256") or row_count != 62560:
        raise ValueError("Canonical scientific-result checksum or inventory mismatch")
    scenarios = execution.get("scenarios", [])
    selected = {}
    for scenario in scenarios:
        if scenario["threat"] != 1 or scenario["mode"] != "both":
            continue
        mu, q, beta = scenario["mu"], scenario["q"], scenario["beta_N"]
        if mu not in MU or q not in Q or beta not in BETA:
            continue
        is_new = scenario["module"] == "M4" and beta in BETA[:-1]
        is_reference = scenario["module"] == "M1" and beta == 2.5
        if not (is_new or is_reference):
            continue
        alpha = scenario.get("coefficients", {}).get("expressive_norm", 1.5)
        belief_share = scenario.get("coefficients", {}).get("belief_share", 1.)
        if not math.isclose(belief_share * beta + alpha, 4., abs_tol=1e-12):
            raise ValueError("A plotted allocation does not retain total relay weight w=4")
        key = (mu, q, beta)
        if key in selected:
            raise ValueError("Duplicate fixed-w scenario in the frozen design")
        selected[key] = scenario
    expected = {(mu, q, beta) for mu in MU for q in Q for beta in BETA}
    if set(selected) != expected:
        raise ValueError("Missing one or more declared fixed-w main-study allocations")
    per_graph = {}
    raw_public_checks = 0
    max_public_difference = 0.
    summaries = []
    for mu in MU:
        for q in Q:
            data = np.stack([arrays[selected[(mu, q, beta)]["id"]][:20, :2, :]
                             for beta in BETA], axis=2)  # graph, draw, beta, metric
            reference = data[:, :, -1, :]
            for beta_index in range(3):
                for metric_index in (0, 2, 3):
                    candidate = data[:, :, beta_index, metric_index]
                    ref = reference[:, :, metric_index]
                    delta = float(np.max(np.abs(candidate - ref)))
                    max_public_difference = max(max_public_difference, delta)
                    if not np.array_equal(candidate, ref):
                        raise AssertionError("Amplification is not pointwise equal at fixed w")
                    raw_public_checks += candidate.size
            means = data.mean(axis=1)  # first average the paired actor draws
            per_graph[(mu, q)] = means
            for bi, beta in enumerate(BETA):
                summaries.append({
                    "mu": mu, "q": q, "beta_N": beta, "alpha_N": 4. - beta,
                    "scenario_id": selected[(mu, q, beta)]["id"],
                    "graph_count": 20, "draws": 2,
                    "mean_amplification_percent": float(100 * means[:, bi, 0].mean()),
                    "mean_claim_belief_percent": float(100 * means[:, bi, 1].mean()),
                })
    actual_font = _font_name(matplotlib, style.get("font", "Arial"))
    plt.rcParams.update({"font.family": actual_font, "font.size": 8.5,
                         "axes.labelsize": 8.5, "axes.titlesize": 9,
                         "text.color": "#24242A", "axes.labelcolor": "#24242A",
                         "xtick.color": "#24242A", "ytick.color": "#24242A",
                         "svg.fonttype": "none", "axes.unicode_minus": True})
    from matplotlib.lines import Line2D
    colors = {Q[0]: style["colors"][1], Q[1]: style["colors"][2]}
    markers = {Q[0]: "s", Q[1]: "^"}
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.97, bottom=.14, top=.84, hspace=.40, wspace=.29)
    for ri, mu in enumerate(MU):
        for col, metric in enumerate(("share_rate", "mean_belief")):
            ax = axes[ri, col]
            _style_axes(ax)
            for q in Q:
                block_values = 100 * per_graph[(mu, q)][:, :, col]
                for block in block_values:
                    ax.plot(BETA, block, color=colors[q], lw=.5, alpha=.13, zorder=2)
                ax.plot(BETA, block_values.mean(axis=0), color=colors[q], lw=2.1,
                        marker=markers[q], markersize=4.3, markeredgewidth=.75,
                        markerfacecolor="white" if q == Q[1] else colors[q], zorder=3)
            ax.set_xlim(-.08, 2.58)
            ax.set_ylim(0, 100)
            ax.set_xticks(BETA)
            ax.set_xticklabels(["0", "0.5", "1", "2.5"])
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_ylabel("Amplification (%)" if col == 0 else "Mean claim confidence (%)", labelpad=5)
            ax.text(.02, 1.035, f"({chr(97 + ri * 2 + col)})  μ = {mu:g}",
                    transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
            if ri == 0:
                ax.set_title("Same transmission" if col == 0 else "Different private belief",
                             fontsize=10, pad=23)
            if ri == 2:
                ax.set_xlabel("Belief reinforcement βN", labelpad=5)
    fig.text(.105, .978, "Fixed total relay influence w = 4; D = 1; both threat pathways", fontsize=10,
             ha="left", va="top")
    handles = [Line2D([0], [0], color=colors[q], marker=markers[q], lw=2,
                      markersize=4.5, markerfacecolor="white" if q == Q[1] else colors[q],
                      label=f"Source credibility q = {q:g}") for q in Q]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .943), ncol=2,
               frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=2.)
    fig.text(.105, .062, "Thin traces: 20 paired graph-block means, two actor draws each. Thick traces: grand means.",
             fontsize=7.8, ha="left")
    fig.text(.105, .040, "Descriptive only; no uncertainty intervals. αN = 4 − βN; rightmost points reuse M1.",
             fontsize=7.8, ha="left")
    description = ("Main-study fixed-w descriptive comparison over three mixing levels and two source credibility "
                   "levels. Pointwise amplification is exactly equal over four allocations; mean claim confidence "
                   "differs. Thin lines are graph-block means, not confidence intervals.")
    figure = _save_figure(fig, output, "fixed_w_equal_transmission", description)
    plt.close(fig)
    manifest = {
        "protocol_version": "2.0", "dataset_role": "main",
        "figure_type": "M4_fixed_w_descriptive", "total_relay_weight": 4.,
        "D": 1., "mechanism": "both", "mu": list(MU), "q": list(Q), "beta_N": list(BETA),
        "graph_count": 20, "draws_per_graph": 2,
        "scenario_count": len(selected), "raw_plot_observations": 20 * 2 * len(selected),
        "pointwise_amplification_equal": True,
        "checked_amplification_metrics": [METRICS[i] for i in (0, 2, 3)],
        "raw_equality_comparisons": raw_public_checks,
        "max_pointwise_amplification_difference": max_public_difference,
        "uncertainty_intervals": "None; this is the registered descriptive M4 comparison",
        "trace_definition": "One thin trace per graph block after averaging its two actor draws",
        "reference_reuse": "M1 beta_N=2.5,alpha_N=1.5, first20 matching graph blocks only",
        "source_hashes": {"execution_plan": execution_hash, "results_file": results_hash,
                          "scientific_results": scientific_hash, "run_manifest": _sha(run_path),
                          "analysis_results": _sha(analysis_path), "figure_source": _sha(__file__)},
        "style": {"id": style["id"], "source_sha256": _sha(style_source),
                  "actual_font": actual_font, "colors": colors},
        "software": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "summaries": summaries, "figure": figure,
    }
    (output / "fixed_w_figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, help="Complete main-study directory")
    parser.add_argument("--execution-plan", required=True, help="Frozen prospective_execution_plan.json")
    parser.add_argument("--output", help="Output directory; default MAIN/figures")
    parser.add_argument("--style", help="Selected Graphite and plum style JSON")
    parser.add_argument("--packages", help="Optional Matplotlib dependency directory")
    args = parser.parse_args()
    manifest = render_fixed_w(args.main, args.execution_plan, args.output, args.style, args.packages)
    print(json.dumps({"figure": manifest["figure"],
                      "max_pointwise_amplification_difference": manifest["max_pointwise_amplification_difference"],
                      "checked_scalar_equalities": manifest["raw_equality_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
