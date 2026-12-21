Threat-Driven Narrative Amplification and Belief on Modular Networks
Replication Archive (Supplementary File S1)

Directory layout
----------------
- work/                 Archived main study (62,560 runs) and fresh M1
                        confirmations (Streams 91 and 92, 25,920 runs each).
                        Treated as read-only by all scripts under analyses/.
- analyses/             Extraction, replay, joint coefficient sensitivity,
                        studentized figure generation, stand-in coverage
                        calibration (analyses/band_calibration/), machine-
                        readable results (analyses/results/), and test suites.
- outputs/              Bibliography file (Threat_Belief_Manuscript_References.bib).
- requirements-core.txt Core simulation/analysis dependency (Python 3.12.14,
                        NumPy 2.3.5; see Runtime_versions.json).
- requirements-journal-figures.txt
                        Separate plotting environment for studentized figures
                        (Matplotlib 3.10.7).
- SHA256SUMS.txt        SHA-256 checksums for all files in this archive.

Integrity check
---------------
From the archive root:

    sha256sum --check --strict SHA256SUMS.txt

Automated tests (176 tests total)
---------------------------------
Run with -B (or PYTHONDONTWRITEBYTECODE=1) so no bytecode is written:

    python -B -m unittest discover -s work/study_v2 -p "test_*.py"
    python -B -m unittest discover -s work/study_v2/analysis -p "test_*.py"
    python -B -m unittest discover -s work/manuscript/statistics -p "test_*.py"
    python -B -m unittest discover -s analyses/tests -p "test_*.py"
    python -B -m unittest discover -s analyses/band_calibration/tests -p "test_*.py"

Reproducing analysis outputs and figures
----------------------------------------
Install core dependencies (`pip install -r requirements-core.txt`) and run from
the archive root:

    python -B analyses/extract_saved_summaries.py
    python -B analyses/extract_m4_and_controls_diffs.py
    python -B analyses/replay_combined_anchors.py
    python -B analyses/extract_criterion_endpoints.py
    python -B analyses/extract_graph_diagnostics.py
    python -B analyses/extract_unified_bonferroni.py
    python -B analyses/run_joint_sensitivity.py --part all

Stand-in primary-band coverage diagnostics:

    python -B analyses/band_calibration/calibrate_original_bands.py --mode resample
    python -B analyses/band_calibration/calibrate_original_bands.py --mode gaussian
    python -B analyses/band_calibration/calibrate_original_bands.py --mode pooled90_resample
    python -B analyses/band_calibration/calibrate_original_bands.py --combine

Studentized figures (using the figure environment, `pip install -r requirements-journal-figures.txt`):

    python -B analyses/generate_studentized_figures.py --out-dir ./figures_out --dpi 600
