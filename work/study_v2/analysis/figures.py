"""Main-study scientific figures in the user-selected Graphite and plum style.

No pilot data are accepted. Input is analysis_results.json from analyze.py.
PNG and editable SVG share identical content. This module never computes new
effect estimates or substitutes pointwise intervals for the registered bands.
"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
import sys


EXPECTED_MU = (0., .02, .05, .10, .15, .20, .30, .40, .50)
EXPECTED_Q = (.2, .5, .8)
EXPECTED_BETA = (0., .5, 1., 2.5)
MODES = ("direct", "reweight", "both")
METRICS = ("share_rate", "mean_belief")
MODE_LABELS = {"direct": "Direct", "reweight": "Reweighting", "both": "Both"}
CATEGORY_LABELS = (
    "Amplification rise; no material net belief rise",
    "Material amplification and belief rise",
    "Material amplification rise ruled out",
    "Unresolved",
    "Band not estimable",
)


def _key(condition):
    return (round(float(condition["mu"]), 12), round(float(condition["q"]), 12),
            round(float(condition["beta_N"]), 12), condition["mode"])


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _expected_keys():
    return {(mu, q, beta, mode) for mu in EXPECTED_MU for q in EXPECTED_Q
            for beta in EXPECTED_BETA for mode in MODES}


def _load_style(style_path=None):
    project = Path(__file__).resolve().parents[1]
    candidates = ([Path(style_path)] if style_path else [])
    if os.environ.get("THREAT_FIGURE_STYLE"):
        candidates.append(Path(os.environ["THREAT_FIGURE_STYLE"]))
    candidates += [project / "figure_style.json", project / "selected_style.json",
                   project.parent / "figure_styles" / "selected_style.json"]
    selected = next((p for p in candidates if p.is_file()), None)
    if selected is None:
        raise FileNotFoundError("Selected figure style not found; pass --style or THREAT_FIGURE_STYLE")
    style = json.loads(selected.read_text(encoding="utf-8"))
    if style.get("id") != "graphite-and-plum":
        raise ValueError("This protocol selects the Graphite and plum figure style")
    if style.get("colors") != ["#8E9097", "#674963", "#A67A31", "#30343B"]:
        raise ValueError("The selected mechanism palette differs from the frozen style")
    return style, selected


def _load_plotting(output_dir, packages=None):
    # Set cache storage before importing Matplotlib. Do not depend on a home path.
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".mplconfig"))
    project = Path(__file__).resolve().parents[1]
    candidate_paths = []
    if packages:
        candidate_paths.append(Path(packages))
    if os.environ.get("THREAT_PLOT_PACKAGES"):
        candidate_paths.append(Path(os.environ["THREAT_PLOT_PACKAGES"]))
    candidate_paths.append(project.parent / "figure_style_packages")
    if importlib.util.find_spec("matplotlib") is None:
        found = next((p for p in candidate_paths if (p / "matplotlib").is_dir()), None)
        if found is None:
            raise ImportError("Install Matplotlib or pass --packages / THREAT_PLOT_PACKAGES")
        sys.path.insert(0, str(found))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    return matplotlib, plt, np


def _validate_main_analysis(payload):
    if payload.get("dataset_role") != "main":
        raise ValueError("Scientific study figures require dataset_role='main'; pilot input is refused")
    if str(payload.get("protocol_version")) != "2.0":
        raise ValueError("Expected protocol version 2.0")
    rows = [row for row in payload.get("contrasts", [])
            if row.get("family") == "primary" and row.get("kind") == "endpoint_threat_effect"]
    if len(rows) != 648:
        raise ValueError(f"Expected all 648 primary endpoint estimates, received {len(rows)}")
    indexed = {}
    ids = set()
    for row in rows:
        ident = row["id"]
        key = (_key(row["condition"]), row["metric"])
        if ident in ids or key in indexed:
            raise ValueError("Duplicate primary endpoint contrast")
        if row["metric"] not in METRICS or row.get("status") not in (
                "estimated", "structural_zero", "not_estimable"):
            raise ValueError("Unexpected primary metric or estimation status")
        if not _finite(row.get("estimate")):
            raise ValueError("A plotted effect needs a finite recorded point estimate")
        if row["status"] != "not_estimable":
            if not _finite(row.get("lower")) or not _finite(row.get("upper")):
                raise ValueError("Estimated bands require finite lower and upper bounds")
            if not row["lower"] <= row["estimate"] <= row["upper"]:
                raise ValueError("An effect estimate lies outside its recorded band")
        indexed[key] = row
        ids.add(ident)
    if {key[0] for key in indexed} != _expected_keys():
        raise ValueError("Primary figures must cover every declared mu/q/beta/mechanism case")
    for case in _expected_keys():
        if any((case, metric) not in indexed for metric in METRICS):
            raise ValueError("Missing paired amplification/belief estimate")
    return indexed


def _font_name(matplotlib, requested):
    from matplotlib import font_manager
    for family in (requested, "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            pass
    raise RuntimeError("No readable sans-serif font is available")


def _style_axes(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#D9D9DF", linewidth=.45, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#626269")
        spine.set_linewidth(.6)
    ax.tick_params(axis="both", labelsize=8, width=.55, length=3, pad=3)


def _save_figure(fig, output, stem, description):
    png = output / f"{stem}.png"
    svg = output / f"{stem}.svg"
    metadata = {"Creator": "Fairchild threat and belief study protocol 2.0",
                "Description": description}
    fig.savefig(png, dpi=300, facecolor="white", metadata=metadata)
    fig.savefig(svg, facecolor="white", metadata=metadata)
    return {"png": png.name, "svg": svg.name,
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (png, svg)}}


def _global_domains(indexed):
    domains = {}
    for metric in METRICS:
        values = [0., 2.]
        for (case, row_metric), row in indexed.items():
            if row_metric != metric:
                continue
            values.append(100 * row["estimate"])
            for boundary in (row.get("lower"), row.get("upper")):
                if _finite(boundary):
                    values.append(100 * boundary)
        low, high = min(values), max(values)
        span = max(high - low, 4.)
        domains[metric] = (low - .07 * span, high + .10 * span)
    return domains


def _effect_figure(plt, np, indexed, style, beta, domains, output):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.3), sharex=True)
    fig.subplots_adjust(left=.105, right=.97, bottom=.13, top=.88, hspace=.42, wspace=.33)
    colors = dict(zip(MODES, [style["colors"][1], style["colors"][2], style["colors"][3]]))
    markers = dict(zip(MODES, ["s", "^", "D"]))
    lines = {"direct": "-", "reweight": (0, (5, 3)), "both": "-"}
    contrast_ids = []
    missing_band_points = []
    for row_index, q in enumerate(EXPECTED_Q):
        for col, metric in enumerate(METRICS):
            ax = axes[row_index, col]
            _style_axes(ax)
            ax.axhline(0, color="#8E9097", lw=.65, zorder=1)
            ax.axhline(2, color="#8E9097", lw=.65, ls=(0, (1.5, 2)), zorder=1)
            for mode in MODES:
                rows = [indexed[((mu, q, beta, mode), metric)] for mu in EXPECTED_MU]
                estimates = np.array([100 * r["estimate"] for r in rows])
                lower = np.array([100 * r["lower"] if r["status"] != "not_estimable" else np.nan for r in rows])
                upper = np.array([100 * r["upper"] if r["status"] != "not_estimable" else np.nan for r in rows])
                ax.fill_between(EXPECTED_MU, lower, upper, color=colors[mode], alpha=.12, lw=0, zorder=2)
                ax.plot(EXPECTED_MU, estimates, color=colors[mode], ls=lines[mode], lw=1.45,
                        marker=markers[mode], markersize=3.5, markeredgewidth=.55,
                        markerfacecolor="white" if mode == "reweight" else colors[mode], zorder=3)
                unknown = [i for i, r in enumerate(rows) if r["status"] == "not_estimable"]
                if unknown:
                    ax.scatter([EXPECTED_MU[i] for i in unknown], estimates[unknown],
                               color=colors[mode], marker="x", s=35, linewidths=.9, zorder=4)
                    missing_band_points.extend(rows[i]["id"] for i in unknown)
                contrast_ids.extend(r["id"] for r in rows)
            ax.set_xlim(-.012, .512)
            ax.set_ylim(*domains[metric])
            ax.set_xticks([0, .15, .30, .50])
            ax.set_xticklabels(["0", "0.15", "0.30", "0.50"])
            ax.set_ylabel("ΔR (percentage points)" if metric == "share_rate" else "ΔB (percentage points)", labelpad=4)
            ax.text(.02, 1.035, f"({chr(97 + row_index * 2 + col)})  q = {q:g}",
                    transform=ax.transAxes, fontsize=8.5, ha="left", va="bottom")
            if row_index == 0:
                ax.set_title("Amplification" if metric == "share_rate" else "Mean belief",
                             fontsize=10, pad=23)
            if row_index == 2:
                ax.set_xlabel("Expected cross-community fraction μ", labelpad=5)
    handles = [Line2D([0], [0], color=colors[m], ls=lines[m], lw=1.6, marker=markers[m],
                      markersize=4, markerfacecolor="white" if m == "reweight" else colors[m],
                      label=MODE_LABELS[m]) for m in MODES]
    fig.text(.105, .977, f"Belief reinforcement βN = {beta:g}", fontsize=10, ha="left", va="top")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.56, .955),
               ncol=3, frameon=False, fontsize=8.5, handlelength=2.5, columnspacing=1.5)
    fig.text(.105, .050, "Shading: simultaneous 95% Monte Carlo bands for the joint primary family.",
             fontsize=8, ha="left")
    fig.text(.105, .029, "D = 1 minus D = 0. Dotted reference: 2 pp margin. Lines connect tested settings only.",
             fontsize=8, ha="left")
    if missing_band_points:
        fig.text(.105, .008, "× marks an estimate whose Monte Carlo band is not estimable.", fontsize=8, ha="left")
    description = ("Main-study primary threat contrasts; all nine expected mixing fractions, three credibility levels, "
                   "and active mechanisms for beta_N=" + str(beta) + ". Bands are simultaneous Monte Carlo "
                   "uncertainty, not empirical or psychological confidence intervals.")
    stem = "primary_effects_beta_" + f"{beta:g}".replace(".", "p")
    record = _save_figure(fig, output, stem, description)
    plt.close(fig)
    record.update({"figure_type": "primary_effects", "beta_N": beta,
                   "q": list(EXPECTED_Q), "mu": list(EXPECTED_MU), "modes": list(MODES),
                   "metrics": list(METRICS), "units": "percentage points",
                   "contrast_ids": contrast_ids, "estimate_count": len(contrast_ids),
                   "not_estimable_ids": missing_band_points})
    return record


def _regime_category(record, margin):
    """Five categories with explicit unresolved and non-estimable states."""
    for prefix in ("R", "B"):
        if record.get(f"{prefix}_status") == "not_estimable" or any(
                not _finite(record.get(f"{prefix}_{bound}")) for bound in ("lower", "upper")):
            return 4
    amp = record["R_lower"] > margin
    no_belief = record["B_upper"] < margin
    dissociation = amp and no_belief
    if record.get("dissociation") is not None and bool(record["dissociation"]) != dissociation:
        raise ValueError("Recorded classification disagrees with the registered primary-band rule")
    if dissociation:
        return 0
    if amp and record["B_lower"] > margin:
        return 1
    if record["R_upper"] <= margin:
        return 2
    return 3


def _regime_figure(plt, records, style, margin, output):
    from matplotlib.patches import Rectangle, Patch
    selected = [r for r in records if math.isclose(float(r["margin"]), margin, abs_tol=1e-12)]
    if len(selected) != 324 or len({_key(r["condition"]) for r in selected}) != 324:
        raise ValueError(f"Expected all 324 classifications for margin={margin}")
    lookup = {_key(r["condition"]): r for r in selected}
    if set(lookup) != _expected_keys():
        raise ValueError("Regime map is missing primary-grid cases")
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.12, right=.98, top=.895, bottom=.265, wspace=.13, hspace=.30)
    fills = [style["colors"][1], style["colors"][2], "#E1E2E6", "white", "white"]
    hatches = ["", "", "", "///", "xx"]
    category_counts = Counter()
    ids = []
    for ri, q in enumerate(EXPECTED_Q):
        for ci, beta in enumerate(EXPECTED_BETA):
            ax = axes[ri, ci]
            for mode_index, mode in enumerate(MODES):
                for mu_index, mu in enumerate(EXPECTED_MU):
                    record = lookup[(mu, q, beta, mode)]
                    category = _regime_category(record, margin)
                    category_counts[CATEGORY_LABELS[category]] += 1
                    ids.append({"R": record["R_contrast_id"], "B": record["B_contrast_id"]})
                    ax.add_patch(Rectangle((mu_index - .5, mode_index - .5), 1, 1,
                                           facecolor=fills[category], edgecolor="#94949B",
                                           linewidth=.28, hatch=hatches[category]))
            ax.set_xlim(-.5, 8.5)
            ax.set_ylim(2.5, -.5)
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(["Direct", "Reweight", "Both"], fontsize=7.8)
            ax.set_xticks(range(9))
            ax.set_xticklabels([f"{mu:g}" for mu in EXPECTED_MU], rotation=65,
                               ha="right", rotation_mode="anchor", fontsize=7.7)
            ax.tick_params(length=0, pad=3)
            for spine in ax.spines.values():
                spine.set_color("#626269")
                spine.set_linewidth(.5)
            if ri == 0:
                ax.set_title(f"βN = {beta:g}", fontsize=9, pad=8)
            if ci == 0:
                ax.text(-.13, 1.10, f"q = {q:g}", transform=ax.transAxes,
                        fontsize=8.5, ha="left", va="bottom")
    fig.text(.12, .974, f"Dissociation classification at a {100 * margin:g} percentage-point margin",
             fontsize=10, ha="left", va="top")
    fig.text(.55, .174, "Expected cross-community fraction μ  (tested settings)",
             fontsize=8.5, ha="center")
    handles = [Patch(facecolor=fills[i], edgecolor="#94949B", linewidth=.4,
                     hatch=hatches[i], label=label) for i, label in enumerate(CATEGORY_LABELS)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.105, .035),
               ncol=2, fontsize=7.6, frameon=False, columnspacing=1.0,
               handlelength=1.6, handleheight=1.15, labelspacing=.55)
    fig.text(.12, .012, "Categories use simultaneous 95% Monte Carlo bands; unresolved is not evidence of no effect.",
             fontsize=7.6, ha="left")
    stem = "primary_regimes_margin_" + f"{margin:g}".replace(".", "p")
    record = _save_figure(fig, output, stem,
                          "Main-study regime map over all 324 primary cases. Categories are derived from the "
                          "registered simultaneous Monte Carlo bands, including unresolved and non-estimable cases.")
    plt.close(fig)
    record.update({"figure_type": "primary_regime_map", "margin": margin,
                   "q": list(EXPECTED_Q), "beta_N": list(EXPECTED_BETA),
                   "mu": list(EXPECTED_MU), "modes": list(MODES),
                   "case_count": len(selected), "contrast_pairs": ids,
                   "category_counts": dict(category_counts),
                   "x_encoding": "Equal-width cells for the nine explicitly labeled tested mu settings"})
    return record


def render_figures(analysis_json_path, output_dir, style_path=None,
                   packages=None, all_margins=False):
    """Generate the complete primary scientific figure set from main analysis."""
    source = Path(analysis_json_path).resolve()
    output = Path(output_dir).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    indexed = _validate_main_analysis(payload)
    style, style_source = _load_style(style_path)
    output.mkdir(parents=True, exist_ok=True)
    matplotlib, plt, np = _load_plotting(output, packages)
    actual_font = _font_name(matplotlib, style.get("font", "Arial"))
    plt.rcParams.update({"font.family": actual_font, "font.size": 8.5,
                         "axes.labelsize": 8.5, "axes.titlesize": 9,
                         "text.color": "#24242A", "axes.labelcolor": "#24242A",
                         "xtick.color": "#24242A", "ytick.color": "#24242A",
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "svg.fonttype": "none", "axes.unicode_minus": True,
                         "hatch.linewidth": .45})
    domains = _global_domains(indexed)
    figures = [_effect_figure(plt, np, indexed, style, beta, domains, output)
               for beta in EXPECTED_BETA]
    margins = [.01, .02, .05] if all_margins else [.02]
    for margin in margins:
        figures.append(_regime_figure(plt, payload.get("primary_classifications", []), style, margin, output))
    endpoint_ids = {row["id"] for row in indexed.values()}
    plotted_ids = {ident for fig in figures if fig["figure_type"] == "primary_effects"
                   for ident in fig["contrast_ids"]}
    if endpoint_ids != plotted_ids:
        raise AssertionError("Incomplete primary endpoint figure coverage")
    manifest = {
        "protocol_version": "2.0", "dataset_role": "main",
        "source_analysis": source.name,
        "source_analysis_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_provenance": payload.get("provenance", {}),
        "style": {"id": style["id"], "source": style_source.name,
                  "sha256": hashlib.sha256(style_source.read_bytes()).hexdigest(),
                  "requested_font": style.get("font", "Arial"), "actual_font": actual_font,
                  "palette": style["colors"]},
        "software": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "units": "All effect estimates and bands are displayed in percentage points",
        "uncertainty": "Simultaneous 95% Monte Carlo bands from the joint 792-contrast primary family",
        "not_empirical_confidence_intervals": True,
        "global_y_domains_pp": {key: list(value) for key, value in domains.items()},
        "coverage": {"primary_endpoint_estimates": len(endpoint_ids),
                     "all_648_primary_endpoint_estimates_plotted": endpoint_ids == plotted_ids,
                     "cases_per_regime_map": 324, "q_count": 3, "beta_N_count": 4,
                     "mu_count": 9, "active_mechanisms": list(MODES)},
        "figures": figures,
    }
    target = output / "figure_manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, help="Main analysis_results.json")
    parser.add_argument("--output", required=True, help="PNG/SVG output directory")
    parser.add_argument("--style", help="Selected Graphite and plum style JSON")
    parser.add_argument("--packages", help="Optional directory containing Matplotlib and its dependencies")
    parser.add_argument("--all-margins", action="store_true", help="Also show the prespecified .01 and .05 maps")
    args = parser.parse_args()
    manifest = render_figures(args.analysis, args.output, args.style, args.packages, args.all_margins)
    print(json.dumps({"figure_count": len(manifest["figures"]),
                      "primary_endpoint_estimates": manifest["coverage"]["primary_endpoint_estimates"],
                      "output": str(Path(args.output).resolve())}, indent=2))


if __name__ == "__main__":
    main()
