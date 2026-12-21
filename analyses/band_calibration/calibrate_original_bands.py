"""Plan B post hoc (1C): coverage of the manuscript's original simulation bands (report only).

Portable port of the earlier band-calibration diagnostic. Everything is located relative to the
replication package root (the nearest ancestor holding work/study_v2 and
work/manuscript/statistics); nothing outside the package is read.

The 30 x 792 primary block matrix is built exactly as analyze("original") builds it in the
frozen package (frozen block_matrix on work/study_v2/main/results.jsonl), but without calling
analyze(), which writes inside the package.

Modes (each draws synthetic 30-block data sets from a STAND-IN population, builds both
simultaneous bands with 5,000 inner resamples and records whether all 792 stand-in-population
means lie inside):

  resample          30 blocks drawn with replacement from the observed 30 original blocks
                    (double bootstrap; truth = observed original column mean). seed 11220401.
  gaussian          rows from a normal law with the observed original mean and covariance.
                    seed 11220401.
  pooled90_resample 30 blocks drawn with replacement from the 90-block matrix stacked from the
                    original, confirmation_91 and confirmation_92 block matrices (truth = the
                    90-block column mean). seed 11220402. This is a stand-in population used
                    only to ask whether the repeated-row ties of a 30-block resample drive the
                    resample coverage. It is NEVER a pooled parameter estimate, and the
                    three samples are not combined for inference anywhere.

Two kinds of checks live in this directory:
  * FAST unit tests (seconds; tests/test_band_calibration.py): critical values, zero-denominator
    handling, portable paths, deterministic seeding on small synthetic matrices.
  * FULL coverage runs (1,000 replications x 5,000 resamples, ~15-20 min per mode on one core):
    this script with --mode, then --combine. They are not run by the unit tests.

Usage (from anywhere; use python -B or PYTHONDONTWRITEBYTECODE=1 so no bytecode is written
into the frozen work/ tree):
    python -B calibrate_original_bands.py --mode resample
    python -B calibrate_original_bands.py --mode gaussian
    python -B calibrate_original_bands.py --mode pooled90_resample
    python -B calibrate_original_bands.py --combine
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bands  # noqa: E402  (byte-identical copy of the shared band module, hashed below)


def find_package_root(start=HERE):
    for candidate in (start, *start.parents):
        if (candidate / "work" / "study_v2").is_dir() and (candidate / "work" / "manuscript" / "statistics").is_dir():
            return candidate
    raise FileNotFoundError("replication package root (work/study_v2 and work/manuscript/statistics) not found above " + str(start))


ROOT = find_package_root()
STATS = ROOT / "work" / "manuscript" / "statistics"
STUDY = ROOT / "work" / "study_v2"
RESULTS = STUDY / "main" / "results.jsonl"
PLAN = STUDY / "prospective_analysis_plan.json"
OUT = HERE / "results"
DATASETS = ("original_sensitivity", "confirmation_91", "confirmation_92")   # stack order of the 90-block stand-in
RESULT_FILES = {"original_sensitivity": RESULTS, "confirmation_91": STATS / "confirmation_91" / "results.jsonl",
                "confirmation_92": STATS / "confirmation_92" / "results.jsonl"}

CALIBRATION_SEED = 11220401        # resample and gaussian (amendment 1C)
POOLED_SEED = 11220402             # pooled90_resample (amendment 1C)
REPLICATIONS = 1000
REPLICATES = 5000
BLOCKS = 30
MODES = ("resample", "gaussian")
POOLED_MODE = "pooled90_resample"
ALL_MODES = MODES + (POOLED_MODE,)
STREAM_TAG = {"resample": 0, "gaussian": 1, POOLED_MODE: 2}   # third SeedSequence word; 0/1 reproduce bands.calibrate_on_matrix


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hashes():
    """SHA-256 of the two code files and the two inputs every output must record."""
    return {"bands.py": sha256(HERE / "bands.py"),
            "calibrate_original_bands.py": sha256(Path(__file__).resolve()),
            "results.jsonl": sha256(RESULTS),
            "prospective_analysis_plan.json": sha256(PLAN)}


def load_frozen():
    spec = importlib.util.spec_from_file_location("frozen_analyze_confirmation", STATS / "analyze_confirmation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def primary_contrasts():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    contrasts = [c for c in plan["contrasts"] if c["family"] == "primary"]
    if len(contrasts) != 792:
        raise ValueError(f"expected 792 primary contrasts, got {len(contrasts)}")
    return contrasts


def load_original_matrix():
    """Return (X, bootstrap_seed, meta) for the primary family of the original study."""
    frozen = load_frozen()
    amendment = json.loads((STATS / "amendment.json").read_text(encoding="utf-8"))
    seed = amendment["bootstrap"]["original_paired_seed"]
    contrasts = primary_contrasts()
    X, m1_rows, all_rows = frozen.block_matrix(RESULTS, contrasts)
    return X, seed, {"primary_contrasts": len(contrasts), "m1_rows": m1_rows, "all_rows": all_rows}


def load_pooled90():
    """Stack the original, confirmation_91 and confirmation_92 block matrices (90 x 792).

    Each is rebuilt from its own results.jsonl with the frozen block_matrix and must equal the
    archived primary_block_matrix.npy bit for bit. Returns (P, meta); the matrix is a stand-in
    population only.
    """
    frozen = load_frozen()
    contrasts = primary_contrasts()
    parts, meta = [], {}
    for name in DATASETS:
        X, m1_rows, all_rows = frozen.block_matrix(RESULT_FILES[name], contrasts)
        saved = STATS / name / "primary_block_matrix.npy"
        same = bool(np.array_equal(X, np.load(saved)))
        if X.shape != (BLOCKS, 792) or not same:
            raise ValueError(f"{name}: rebuilt block matrix {X.shape} does not equal the archived npy (equal={same})")
        parts.append(X)
        meta[name] = {"shape": list(X.shape), "m1_rows": m1_rows, "all_rows": all_rows,
                      "results_jsonl_sha256": sha256(RESULT_FILES[name]),
                      "primary_block_matrix_npy_sha256": sha256(saved),
                      "rebuilt_equals_archived_npy": same}
    return np.vstack(parts), meta


def calibrate_population(population, replications, seed, stream, draw=BLOCKS, replicates=REPLICATES,
                         coverage=0.95, label="resample"):
    """Coverage of the bands for `draw`-block samples drawn with replacement from `population`.

    Truth is the population column mean. Constant contrasts in a synthetic sample are left out
    of that sample's check (as in bands.calibrate_on_matrix). With population = a matrix with
    `draw` rows and stream = 0 this reproduces bands.calibrate_on_matrix(mode="resample")
    exactly. Also records how many distinct population rows each synthetic sample contains
    (the ties that the stand-in is meant to probe).
    """
    P = np.asarray(population, dtype=float)
    n_pop, p = P.shape
    truth = P.mean(axis=0)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7919, stream]))
    hits = {name: 0 for name in bands.METHODS}
    finite = {name: 0 for name in bands.METHODS}
    distinct = np.zeros(replications, dtype=int)
    for r in range(replications):
        index = rng.integers(0, n_pop, size=draw)
        distinct[r] = len(np.unique(index))
        result = bands.max_deviation_bands(P[index], seed=[seed, r], replicates=replicates, coverage=coverage)
        ok = result["valid"]
        for name in bands.METHODS:
            band = result[name]
            if not band["finite"]:
                continue
            finite[name] += 1
            hits[name] += bool(np.all((band["lower"][ok] <= truth[ok]) & (truth[ok] <= band["upper"][ok])))
    return {"units": draw, "population_units": n_pop, "contrasts": p, "mode": label,
            "replications": replications, "replicates": replicates, "nominal": coverage,
            "coverage": {name: hits[name] / replications for name in bands.METHODS},
            "finite_fraction": {name: finite[name] / replications for name in bands.METHODS},
            "monte_carlo_se": math.sqrt(coverage * (1 - coverage) / replications),
            "distinct_population_rows_per_sample": {"mean": float(distinct.mean()), "min": int(distinct.min()),
                                                    "max": int(distinct.max())}}


def run_mode(mode, replications=REPLICATIONS, replicates=REPLICATES, out_dir=OUT, verbose=True):
    start = time.perf_counter()
    if mode in MODES:
        X, _, meta = load_original_matrix()
        result = bands.calibrate_on_matrix(X, replications=replications, seed=CALIBRATION_SEED, mode=mode,
                                           replicates=replicates)
        if mode == "resample":   # tie diagnostic is not returned by bands.calibrate_on_matrix; replay its draws
            rng = np.random.default_rng(np.random.SeedSequence([CALIBRATION_SEED, 7919, 0]))
            d = np.array([len(np.unique(rng.integers(0, BLOCKS, size=BLOCKS))) for _ in range(replications)])
            result["distinct_population_rows_per_sample"] = {"mean": float(d.mean()), "min": int(d.min()),
                                                             "max": int(d.max())}
            # bands.calibrate_on_matrix draws this same integers(0, n, size=n) stream (its inner
            # bootstrap uses separate seeds), so the replay matches its synthetic samples; a unit test checks this.
        seed = CALIBRATION_SEED
        population = {"description": "observed original 30 x 792 block matrix", "shape": list(X.shape)}
    elif mode == POOLED_MODE:
        P, pooled_meta = load_pooled90()
        result = calibrate_population(P, replications, POOLED_SEED, STREAM_TAG[mode], replicates=replicates,
                                      label=mode)
        seed = POOLED_SEED
        population = {"description": "STAND-IN population: 90 observed blocks stacked from original, "
                                     "confirmation_91 and confirmation_92 (not pooled parameter estimates)",
                      "shape": list(P.shape), "stack_order": list(DATASETS), "datasets": pooled_meta}
    else:
        raise ValueError(mode)
    result["seconds"] = time.perf_counter() - start
    result["observed_coverage_se"] = {name: float(np.sqrt(p * (1 - p) / replications))
                                      for name, p in result["coverage"].items()}
    result["coverage_given_finite"] = {
        name: (result["coverage"][name] / result["finite_fraction"][name]
               if result["finite_fraction"][name] > 0 else None) for name in bands.METHODS}
    result["calibration_seed"] = seed
    result["stand_in_population"] = population
    result["code_sha256"] = code_hashes()
    result["environment"] = {"python": platform.python_version(), "numpy": np.__version__,
                             "cpu_affinity": sorted(os.sched_getaffinity(0))}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"calibration_{mode}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(json.dumps(result, indent=2))
    return result


def _load_mode(mode, out_dir):
    return json.loads((Path(out_dir) / f"calibration_{mode}.json").read_text(encoding="utf-8"))


def _consistent_hashes(results):
    current = code_hashes()
    for r in results:
        if r["code_sha256"] != current:
            raise ValueError(f"mode {r['mode']} was run with different code/input hashes than are on disk now")
    return current


def combine(out_dir=OUT):
    X, seed, meta = load_original_matrix()
    ref = bands.max_deviation_bands(X, seed=seed, replicates=REPLICATES)
    runs = {m: _load_mode(m, out_dir) for m in MODES}
    hashes = _consistent_hashes(runs.values())
    payload = {
        "description": "Coverage of the original fixed-SE and studentized simultaneous bands when the observed "
                       "30 x 792 block matrix is the population (report only; stand-in population, not the simulator)",
        "matrix_shape": list(X.shape),
        "valid_contrasts": int(ref["valid"].sum()),
        "results_jsonl_sha256": hashes["results.jsonl"],
        "prospective_analysis_plan_sha256": hashes["prospective_analysis_plan.json"],
        "code_sha256": hashes,
        "bootstrap_seed_original": seed,
        "critical_values_reproduced": {"fixed_SE": ref["fixed_SE"]["critical"],
                                       "studentized": ref["studentized"]["critical"]},
        "calibration_seed": CALIBRATION_SEED,
        "replications": REPLICATIONS,
        "bootstrap_replicates": REPLICATES,
        "modes": runs,
    }
    (Path(out_dir) / "original_band_calibration.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "modes"}, indent=2))

    if (Path(out_dir) / f"calibration_{POOLED_MODE}.json").exists():
        pooled = _load_mode(POOLED_MODE, out_dir)
        _consistent_hashes([pooled])
        standin = {
            "label": "STAND-IN population diagnostic. The 90 observed blocks (original, confirmation_91, "
                     "confirmation_92) form an empirical population from which synthetic 30-block samples are drawn "
                     "with replacement, to test whether repeated-row ties in the 30-block resample drive its coverage. "
                     "These are NOT pooled parameter estimates and no inference is pooled across samples.",
            "population_shape": pooled["stand_in_population"]["shape"],
            "datasets": pooled["stand_in_population"]["datasets"],
            "code_sha256": hashes,
            "calibration_seed": POOLED_SEED,
            "replications": REPLICATIONS,
            "bootstrap_replicates": REPLICATES,
            "draw_blocks": BLOCKS,
            "pooled90_resample": pooled,
            "reference_resample_30block": {"coverage": runs["resample"]["coverage"],
                                           "finite_fraction": runs["resample"]["finite_fraction"],
                                           "distinct_population_rows_per_sample":
                                               runs["resample"].get("distinct_population_rows_per_sample")},
            "reference_gaussian_30block": {"coverage": runs["gaussian"]["coverage"]},
        }
        (Path(out_dir) / "pooled90_standin_calibration.json").write_text(json.dumps(standin, indent=2) + "\n",
                                                                        encoding="utf-8")
        print(json.dumps({"pooled90_coverage": pooled["coverage"],
                          "resample30_coverage": runs["resample"]["coverage"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=ALL_MODES)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.combine:
        combine()
    elif args.mode:
        run_mode(args.mode)
    else:
        parser.error("give --mode or --combine")
