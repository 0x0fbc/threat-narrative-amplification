"""Frozen-registry graph-block analysis for protocol 2.0 main-study results.

This module does not generate cascades or alter simulation code. Each contrast
first averages its two actor draws within a graph-label block. Bootstrap draws
resample whole paired block vectors and use the original standard errors.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import platform
import time

import numpy as np

ANALYSIS_VERSION = "2.0.0"
ROW_KEYS = {"run_id", "scenario_id", "module", "graph_id", "draw", "metrics"}


def scientific_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pairs_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def strict_json_loads(text):
    value = json.loads(text, object_pairs_hook=_pairs_no_duplicates,
                       parse_constant=_invalid_constant)
    _check_finite_tree(value)
    return value


def _check_finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _check_finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _check_finite_tree(item)


def _positive_integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def validate_registry(plan, execution):
    """Validate frozen scenario/contrast identities without seeing outcomes."""
    if plan.get("protocol_version") != execution.get("protocol_version"):
        raise ValueError("Protocol versions disagree")
    scenarios = execution.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("Execution plan needs physical scenarios")
    by_id = {}
    nominal = 0
    for scenario in scenarios:
        ident = scenario.get("id")
        if not isinstance(ident, str) or not ident or ident in by_id:
            raise ValueError("Missing or duplicate physical scenario ID")
        if not isinstance(scenario.get("module"), str):
            raise ValueError("Missing physical scenario module")
        graphs = _positive_integer(scenario.get("graphs"), "graphs", 2)
        draws = _positive_integer(scenario.get("draws"), "draws")
        nominal += graphs * draws
        by_id[ident] = scenario
    if execution.get("nominal_runs") != nominal:
        raise ValueError("Execution-plan run total disagrees with scenario replication")
    if execution.get("physical_scenario_count") != len(scenarios):
        raise ValueError("Execution-plan physical scenario count disagrees")
    metrics = plan.get("metrics")
    if not isinstance(metrics, dict) or not {"R", "B"} <= metrics.keys():
        raise ValueError("Metric registry is missing primary outcomes")
    metric_names = set(metrics.values())
    contrasts = plan.get("contrasts")
    if not isinstance(contrasts, list) or not contrasts:
        raise ValueError("Analysis plan needs contrasts")
    seen, family_counts, family_replication = set(), Counter(), {}
    for contrast in contrasts:
        ident, family = contrast.get("id"), contrast.get("family")
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError("Missing or duplicate contrast ID")
        seen.add(ident)
        if family not in plan.get("families", {}):
            raise ValueError("Unregistered contrast family")
        family_counts[family] += 1
        graphs = _positive_integer(contrast.get("graph_count"), "contrast graph count", 2)
        draws = _positive_integer(contrast.get("draws"), "contrast draws")
        if family in family_replication and family_replication[family] != (graphs, draws):
            raise ValueError("A simultaneous family needs a common complete block vector")
        family_replication[family] = (graphs, draws)
        if contrast.get("metric") not in metric_names:
            raise ValueError("Unregistered contrast metric")
        if not isinstance(contrast.get("condition"), dict):
            raise ValueError("Contrast condition must be a mapping")
        weights = contrast.get("weights")
        if not isinstance(weights, dict):
            raise ValueError("Contrast weights must be a mapping")
        if contrast.get("structurally_zero") is not (not bool(weights)):
            raise ValueError("Structural-zero flag must match an empty frozen weight map")
        for sid, weight in weights.items():
            if sid not in by_id:
                raise ValueError(f"Contrast references unknown scenario: {sid}")
            if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight == 0:
                raise ValueError("Contrast weights must be finite and nonzero")
            if by_id[sid]["graphs"] < graphs or by_id[sid]["draws"] < draws:
                raise ValueError("Contrast requests unavailable replication")
        if not math.isclose(sum(weights.values()), 0, abs_tol=1e-12):
            raise ValueError("Outcome contrast weights must sum to zero")
    if dict(family_counts) != plan["families"]:
        raise ValueError("Analysis family counts do not match the frozen registry")
    if plan.get("total_contrasts_including_structural_zeros") != len(contrasts):
        raise ValueError("Analysis total contrast count disagrees")
    inference = plan.get("inference", {})
    _positive_integer(inference.get("bootstrap_replicates"), "bootstrap replicates")
    coverage = inference.get("coverage")
    if not isinstance(coverage, Real) or not 0 < coverage < 1:
        raise ValueError("Invalid simultaneous coverage")
    stream = inference.get("bootstrap_stream", {})
    entropy, codes = stream.get("master_entropy"), stream.get("family_codes")
    if not isinstance(entropy, list) or not entropy or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in entropy):
        raise ValueError("Missing frozen bootstrap master entropy")
    if not isinstance(codes, dict) or not set(plan["families"]) <= codes.keys():
        raise ValueError("Missing frozen bootstrap family code")
    if any(isinstance(codes[f], bool) or not isinstance(codes[f], int) or codes[f] < 0 for f in plan["families"]):
        raise ValueError("Invalid bootstrap family code")
    if len({codes[f] for f in plan["families"]}) != len(plan["families"]):
        raise ValueError("Bootstrap families need distinct stream codes")
    return by_id


def collect_records(execution, records, metric_names, family="main"):
    """Return scenario arrays [graph, draw, metric], rejecting missing rows."""
    scenarios = {s["id"]: s for s in execution["scenarios"]}
    metric_names = tuple(metric_names)
    arrays = {sid: np.full((s["graphs"], s["draws"], len(metric_names)), np.nan)
              for sid, s in scenarios.items()}
    seen = set()
    for row in records:
        if not isinstance(row, dict) or set(row) != ROW_KEYS:
            raise ValueError("Result-row schema mismatch")
        sid = row["scenario_id"]
        if sid not in scenarios:
            raise ValueError(f"Unknown result scenario: {sid}")
        scenario = scenarios[sid]
        gid, draw = row["graph_id"], row["draw"]
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (gid, draw)):
            raise ValueError("Graph and draw IDs must be integers")
        if not 0 <= gid < scenario["graphs"] or not 0 <= draw < scenario["draws"]:
            raise ValueError("Result replication index outside execution plan")
        ident = f"{family}/{sid}/g{gid:02d}/b{draw}"
        if row["run_id"] != ident or row["module"] != scenario["module"]:
            raise ValueError("Result identity or module disagrees with execution plan")
        if ident in seen:
            raise ValueError(f"Duplicate result run ID: {ident}")
        seen.add(ident)
        values = row["metrics"]
        if not isinstance(values, dict):
            raise ValueError("Result metrics must be a mapping")
        _check_finite_tree(values)
        for column, metric in enumerate(metric_names):
            value = values.get(metric)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Missing or nonnumeric outcome: {metric}")
            if not 0 <= value <= 1:
                raise ValueError(f"Outcome outside [0,1]: {metric}")
            arrays[sid][gid, draw, column] = value
    expected = sum(s["graphs"] * s["draws"] for s in scenarios.values())
    if len(seen) != expected or any(np.isnan(a).any() for a in arrays.values()):
        raise ValueError(f"Missing result rows: expected {expected}, found {len(seen)}")
    return arrays


def load_results(path, execution, metric_names, family="main"):
    """Read JSONL twice to verify the canonical scientific hash with bounded memory."""
    path = Path(path)
    offsets = {}
    with path.open("rb") as file:
        def rows():
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.strip():
                    raise ValueError("Blank line in scientific result inventory")
                row = strict_json_loads(line)
                ident = row.get("run_id") if isinstance(row, dict) else None
                if ident in offsets:
                    raise ValueError(f"Duplicate result run ID: {ident}")
                if not isinstance(ident, str):
                    raise ValueError("Result row lacks a run ID")
                offsets[ident] = offset
                yield row
        arrays = collect_records(execution, rows(), metric_names, family)
        digest = hashlib.sha256()
        for ident in sorted(offsets):
            file.seek(offsets[ident])
            row = strict_json_loads(file.readline())
            digest.update((scientific_json(row) + "\n").encode())
    return arrays, digest.hexdigest(), len(offsets)


def build_family_blocks(plan, arrays, metric_names):
    """Apply frozen weights after graphwise actor-draw averaging."""
    columns = {name: i for i, name in enumerate(metric_names)}
    grouped = defaultdict(list)
    for contrast in plan["contrasts"]:
        grouped[contrast["family"]].append(contrast)
    result = {}
    for family, contrasts in grouped.items():
        n = contrasts[0]["graph_count"]
        matrix = np.zeros((n, len(contrasts)), dtype=np.float64)
        for column, contrast in enumerate(contrasts):
            for sid, weight in contrast["weights"].items():
                matrix[:, column] += weight * arrays[sid][:n, :contrast["draws"], columns[contrast["metric"]]].mean(axis=1)
        result[family] = (contrasts, matrix)
    return result


def bootstrap_family(contrasts, matrix, replicates, coverage, rng, chunk_size=256):
    """Original-SE max-deviation simultaneous bands from complete block draws."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(contrasts) or matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid complete-block contrast matrix")
    replicates = _positive_integer(replicates, "bootstrap replicates")
    chunk_size = _positive_integer(chunk_size, "bootstrap chunk size")
    n, p = matrix.shape
    means = matrix.mean(axis=0)
    se = matrix.std(axis=0, ddof=1) / math.sqrt(n)
    constant = np.all(matrix == matrix[0, :], axis=0)
    se[constant] = 0.0
    structural = np.array([bool(c["structurally_zero"]) for c in contrasts])
    if np.any(structural & np.any(matrix != 0, axis=0)):
        raise ValueError("A frozen structural-zero contrast has nonzero block values")
    valid = (~structural) & (se > 0) & np.isfinite(se)
    critical = None
    if np.any(valid):
        standardized = (matrix[:, valid] - means[valid]) / se[valid]
        maxima = np.empty(replicates, dtype=np.float64)
        for start in range(0, replicates, chunk_size):
            size = min(chunk_size, replicates - start)
            indices = rng.integers(0, n, size=(size, n))
            counts = np.zeros((size, n), dtype=np.float64)
            for r in range(size):
                counts[r] = np.bincount(indices[r], minlength=n)
            deviations = (counts / n) @ standardized
            maxima[start:start + size] = np.max(np.abs(deviations), axis=1)
        critical = float(np.quantile(maxima, coverage, method="higher"))
    results = []
    for index, contrast in enumerate(contrasts):
        status = "structural_zero" if structural[index] else ("estimated" if valid[index] else "not_estimable")
        estimate = float(means[index])
        if structural[index]:
            lower = upper = estimate = 0.0
        elif valid[index]:
            half_width = critical * float(se[index])
            lower, upper = estimate - half_width, estimate + half_width
        else:
            lower = upper = None
        results.append(dict(contrast, estimate=estimate, standard_error=float(se[index]),
                            lower=lower, upper=upper, status=status,
                            critical_value=critical if valid[index] else None))
    summary = {
        "graph_count": n, "contrast_count": p, "estimated_count": int(valid.sum()),
        "structural_zero_count": int(structural.sum()),
        "not_estimable_count": int((~structural & ~valid).sum()),
        "coverage": float(coverage), "coverage_scope": "simultaneous within this family only",
        "bootstrap_replicates": replicates, "critical_value": critical,
        "quantile_method": "higher", "standardization": "original graph-block mean standard error",
        "resampling": "complete paired graph-label blocks",
    }
    return results, summary


def classify_primary(plan, results):
    """Join the primary R/B endpoint pair and apply all prespecified margins."""
    primary_metrics = {plan["metrics"]["R"]: "R", plan["metrics"]["B"]: "B"}
    cases = {}
    for result in results:
        if result["family"] != "primary" or result["kind"] != "endpoint_threat_effect":
            continue
        if result["metric"] not in primary_metrics:
            raise ValueError("Primary endpoint has an unexpected outcome")
        key = scientific_json(result["condition"])
        label = primary_metrics[result["metric"]]
        pair = cases.setdefault(key, {})
        if label in pair:
            raise ValueError("Duplicate primary endpoint outcome within one case")
        pair[label] = result
    if any(set(pair) != {"R", "B"} for pair in cases.values()):
        raise ValueError("Incomplete primary R/B endpoint pair")
    rules = plan["regime_rules"]
    margins = [rules["main_margin"]] + list(rules["sensitivity_margins"])
    if len(set(margins)) != len(margins) or any(not isinstance(m, Real) or not 0 < m < 1 for m in margins):
        raise ValueError("Invalid regime margins")
    out = []
    for key, pair in sorted(cases.items()):
        r, b = pair["R"], pair["B"]
        r_known = r["lower"] is not None and r["upper"] is not None
        b_known = b["lower"] is not None and b["upper"] is not None
        for margin in margins:
            material = bool(r["lower"] > margin) if r_known else None
            no_increase = bool(b["upper"] < margin) if b_known else None
            out.append({
                "condition": json.loads(key), "margin": float(margin),
                "R_contrast_id": r["id"], "B_contrast_id": b["id"],
                "R_estimate": r["estimate"], "R_lower": r["lower"], "R_upper": r["upper"], "R_status": r["status"],
                "B_estimate": b["estimate"], "B_lower": b["lower"], "B_upper": b["upper"], "B_status": b["status"],
                "classification_status": "estimable" if r_known and b_known else "not_estimable",
                "material_amplification": material,
                "no_material_net_belief_increase": no_increase,
                "dissociation": bool(material and no_increase) if r_known and b_known else None,
                "approximately_unchanged_belief": bool(b["lower"] >= -margin and b["upper"] <= margin) if b_known else None,
                "belief_decrease": bool(b["upper"] < 0) if b_known else None,
            })
    return out


def validate_main_context(plan, execution, run_manifest, freeze, analysis_path, execution_path, source_root):
    """Require an unmodified, completed main run and the two frozen plans."""
    config = run_manifest.get("configuration", {})
    if run_manifest.get("status") != "complete" or config.get("family") != "main" or config.get("main_study_results") is not True:
        raise ValueError("Analysis requires a completed main-study manifest, never pilot data")
    if config.get("graph_limit") is not None or config.get("draw_limit") is not None:
        raise ValueError("A truncated run cannot be analyzed as the frozen main study")
    if run_manifest.get("completed_executions") != execution["nominal_runs"] or config.get("planned_executions") != execution["nominal_runs"]:
        raise ValueError("Main-run manifest inventory disagrees with frozen replication")
    design_hash = hashlib.sha256(scientific_json(execution).encode()).hexdigest()
    if config.get("design_sha256") != design_hash:
        raise ValueError("Main-run physical design does not match execution plan")
    if freeze.get("protocol_version") != plan["protocol_version"]:
        raise ValueError("Production freeze protocol mismatch")
    if freeze.get("analysis_plan_sha256") != sha256_file(analysis_path) or freeze.get("execution_plan_sha256") != sha256_file(execution_path):
        raise ValueError("A prospective registry changed after production freeze")
    if config.get("source_hashes") != freeze.get("source_hashes"):
        raise ValueError("Run source hashes disagree with the production freeze")
    for relative, digest in freeze.get("source_hashes", {}).items():
        candidate = Path(source_root) / relative
        if Path(relative).name != relative or not candidate.is_file() or sha256_file(candidate) != digest:
            raise ValueError(f"Frozen simulation source changed: {relative}")


def analyze_files(analysis_plan, execution_plan, results_path, output_dir=None,
                  run_manifest=None, freeze_manifest=None, chunk_size=256):
    analysis_plan, execution_plan, results_path = map(Path, (analysis_plan, execution_plan, results_path))
    source_root = execution_plan.parent
    run_manifest = Path(run_manifest) if run_manifest else results_path.parent / "run_manifest.json"
    freeze_manifest = Path(freeze_manifest) if freeze_manifest else source_root / "production_freeze.json"
    plan = strict_json_loads(analysis_plan.read_text(encoding="utf-8"))
    execution = strict_json_loads(execution_plan.read_text(encoding="utf-8"))
    run = strict_json_loads(run_manifest.read_text(encoding="utf-8"))
    freeze = strict_json_loads(freeze_manifest.read_text(encoding="utf-8"))
    validate_registry(plan, execution)
    validate_main_context(plan, execution, run, freeze, analysis_plan, execution_plan, source_root)
    start = time.perf_counter()
    metric_names = tuple(dict.fromkeys(plan["metrics"].values()))
    arrays, scientific_hash, count = load_results(results_path, execution, metric_names)
    if scientific_hash != run.get("scientific_results_sha256"):
        raise ValueError("Scientific result hash disagrees with the completed main manifest")
    blocks = build_family_blocks(plan, arrays, metric_names)
    results, families = [], {}
    inference = plan["inference"]
    stream = inference["bootstrap_stream"]
    for family in plan["families"]:
        contrasts, matrix = blocks[family]
        key = list(stream["master_entropy"]) + [stream["family_codes"][family]]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        estimates, summary = bootstrap_family(contrasts, matrix,
            inference["bootstrap_replicates"], inference["coverage"], rng, chunk_size)
        summary["bootstrap_stream_key"] = key
        results.extend(estimates)
        families[family] = summary
    classifications = classify_primary(plan, results)
    margins = [plan["regime_rules"]["main_margin"]] + plan["regime_rules"]["sensitivity_margins"]
    class_summary = {}
    for margin in margins:
        rows = [row for row in classifications if row["margin"] == margin]
        class_summary[str(margin)] = {
            "cases": len(rows), "dissociation": sum(row["dissociation"] is True for row in rows),
            "not_estimable": sum(row["classification_status"] == "not_estimable" for row in rows),
            "approximately_unchanged_belief": sum(row["approximately_unchanged_belief"] is True for row in rows),
            "belief_decrease": sum(row["belief_decrease"] is True for row in rows),
        }
    payload = {
        "analysis_version": ANALYSIS_VERSION, "protocol_version": plan["protocol_version"],
        "dataset_role": "main", "status": "complete", "main_execution_count": count,
        "interpretation": inference["interpretation"], "coverage_scope": inference["coverage_scope"],
        "inference": inference, "metrics": plan["metrics"], "families": families,
        "contrast_count": len(results), "contrasts": results,
        "primary_case_count": len(classifications) // len(margins),
        "primary_classifications": classifications, "primary_classification_summary": class_summary,
        "provenance": {
            "analysis_plan_path": str(analysis_plan.resolve()), "analysis_plan_sha256": sha256_file(analysis_plan),
            "execution_plan_path": str(execution_plan.resolve()), "execution_plan_sha256": sha256_file(execution_plan),
            "results_path": str(results_path.resolve()), "results_file_sha256": sha256_file(results_path),
            "scientific_results_sha256": scientific_hash,
            "run_manifest_sha256": sha256_file(run_manifest), "production_freeze_sha256": sha256_file(freeze_manifest),
            "simulation_source_hashes": run["configuration"]["source_hashes"],
            "analysis_source_sha256": sha256_file(__file__),
            "python": platform.python_version(), "numpy": np.__version__,
            "bootstrap_algorithm": type(np.random.default_rng().bit_generator).__name__,
        },
        "elapsed_seconds": time.perf_counter() - start,
    }
    destination = Path(output_dir) if output_dir else results_path.parent / "analysis"
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / "analysis_results.json"
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-plan", type=Path, required=True)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-manifest", type=Path)
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()
    payload = analyze_files(args.analysis_plan, args.execution_plan, args.results, args.output,
                            args.run_manifest, args.freeze_manifest, args.chunk_size)
    print(json.dumps({key: payload[key] for key in ("dataset_role", "contrast_count", "primary_case_count", "primary_classification_summary", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    cli()
