THREAT BELIEF AND NARRATIVE AMPLIFICATION
Research implementation version 2.0
Ryanne R. L. Fairchild

PURPOSE

This package implements the revised prospective protocol: threat-related
amplification and claim belief on two-community networks. It separates the
weight of relays in belief from their direct influence on amplification.
It includes the fixed-total-reinforcement comparison, degree-preserving
mixing chains, skepticism, seed controls, and one-factor scenario checks.

The agents and coefficients are synthetic. These results do not estimate
psychological effect sizes or establish predictive accuracy for people.
Forecasting and mechanism classification are future research, not implemented
claims of this study. Earlier exploratory outputs are not pooled with these
new study runs.

WHAT IS INCLUDED

  model.py             Corrected equations and synchronous/asynchronous models
  networks.py          SBM, exact diagnostics, and nested degree control
  population.py        Independently keyed graph and actor random streams
  design.py            1,520 physical parameter scenarios and declared aliases
  runner.py            Pilot/main execution, manifests, and safe resume checks
  analysis_plan.py     The prespecified weighted-contrast registry
  verify_pilot.py      End-to-end implementation acceptance checks
  test_*.py            Structural, numerical, graph, registry, and resume tests
  MATHEMATICAL_CHECKS.md  Proof notes and their conditions
  prospective_execution_plan.json  62,560 planned new study executions
  prospective_analysis_plan.json   Frozen contrasts and bootstrap settings
  production_freeze.json           Pre-outcome code/configuration record
  production_graph_preflight.json  All 20 main degree-control chains
  pilot/               6,080 implementation simulations and acceptance report
  pilot_repeat/        Identical repeat, kept separate from main study
  main/                New study records and their completion manifest
  analysis/            Analysis and figure programs, results, and source matrix

Refer to each run_manifest.json for its actual completion status and digest.
The full main design uses 30 graph-label blocks for M1-M3, the first 20
matching blocks for M4-M10, and the first 10 for M11-M12, with two actor
draws per graph block. These repeated rows are not independent observations.

REPRODUCE

Use Python 3.11 or later and the pinned NumPy dependency. Exact verified
runtime versions and source hashes are in the run and release manifests.
From this package directory:

  python -m pip install -r requirements.txt
  python -m unittest discover -s . -p "test_*.py" -v

Run the complete standard implementation pilot in a new output directory:

  python runner.py --family pilot --graphs 2 --draws 2 --output rerun_pilot
  python runner.py --family pilot --graphs 2 --draws 2 --output rerun_repeat
  python verify_pilot.py rerun_pilot --repeat rerun_repeat

Run the prespecified main study into a fresh directory:

  python runner.py --family main --output rerun_main

Resume an interrupted run by repeating its command with --resume. Resume
requires exactly matching source, runtime, and configuration, rejects
duplicate/unexpected rows, and merges provenance rather than discarding it.
If the final record was interrupted during writing, inspect the incomplete
file before resuming; corrupt records are not silently removed.

The full analysis command is:

  python analysis/analyze.py --analysis-plan prospective_analysis_plan.json --execution-plan prospective_execution_plan.json --results main/results.jsonl --output analysis/results

Install requirements_figures.txt to regenerate the selected graphite-and-plum
figures. Figure scripts document their own command-line options. Supplied
plots use actual main-study records; the earlier style illustrations used
invented data and are not research results.

MODEL AND NUMERICS

Source cue: E = beta_E * e + beta_Q * q. q is nonnegative support from an
endorsing source; signed e carries counterevidence. The earlier 2*q-1
expression is not used in this version.

Agents keep their priors until exposed. Later relays recompute an anchored
score rather than repeatedly accumulating the originating evidence. Agents
continue updating belief after amplifying. Each broadcasts once.

Activation compares the sharing score to the log-odds of its persistent
threshold. This implements the strict inequality without converting a
rounded probability back into a decision. Numerical saturation is reported,
not silently clipped. S = c(D) + w*f is computed with
w = alpha_B*beta_N + alpha_N, preserving the fixed-w equivalence stably.

The synchronous model is the study schedule. The asynchronous reference
checks terminal closure only; its timing and belief at first amplification
cannot be substituted for synchronous quantities.

INTERPRETATION AND PROVENANCE

The declared reuse rules remove inactive conditions. Other separately
labeled parameter scenarios may have the same effective cue and are still
executed. Pilot runs, repeat checks, numerical validations, and graph-only
preflight do not contribute to main-study estimates.

Monte Carlo uncertainty is computed over graph-label blocks, preserving
paired comparisons. The 95% simultaneous bands apply within each declared
family. Other zero-variance estimates are flagged not estimable unless a
deterministic identity was verified in advance. The primary materiality
margin is 0.02; 0.01 and 0.05 are prespecified sensitivity margins.

Degree-control graphs preserve each actor's degree and reach the nearest
source-parity-compatible cross-edge count, with downward tie-breaking.
The nested swap procedure is not a uniform sampler of constrained graphs.
