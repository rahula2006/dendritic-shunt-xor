# Dendritic XOR: two-branch neuron model with voltage-gated shunt recruitment

Code, parameters, result files, figures and Online Resource 1 for the article
*Shunt Recruitment by Summed Dendritic Voltage Can Compute XOR in a Two-Branch Neuron Model: Tests of Architecture, Learning and Transfer to Human Cortical Parameters*
(Rahul Haridas, *Journal of Computational Neuroscience*, submitted). The study is computational; it contains no new experimental recordings.

## Layout
| Folder | Content |
|---|---|
| `src/` | Model (`dendritic_xor_model.py`), shared helpers (`common.py`), per-neuron search and multiprocessing workers |
| `scripts/` | One script per analysis phase (`phase2` to `phase10`), `phase11_final_figures.py` (superseded), `make_figures.py`, `run_all.py` |
| `tests/` | Unit tests (7) |
| `data/` | Allen Institute human electrophysiology features (see `data/README.md` for the terms of use) |
| `results/` | All result tables (CSV), analysis figures (PNG and PDF), `phase_log.txt`, `execution_log.md` |
| `figures/` | Final figures of the article (Fig. 1 to 14) and of Online Resource 1 (Fig. S1 to S6): vector EPS and 600-dpi PNG; `figure_checks.json` |
| `supplementary/` | Online Resource 1 (`ESM_1.pdf`, `ESM_1.docx`), its index files and helper code |
| `original/` | Unmodified original analysis code |
| `notebooks/` | `reproduce_all_results.ipynb`: runs the tests, all phases, the expected-file check and the comparison with the article |

Every script starts with a docstring that lists what it produces, its input and output files, and the command to run it.
Scripts can be started from any directory: each one finds the repository root from its own location.

## Environment
Python 3.10 or later. The article's results were produced with Python 3.11.16, NumPy 1.26.4, SciPy 1.17.1, pandas 3.0.6 and Matplotlib 3.11.1 (pinned in `requirements.txt`; see `results/execution_log.md`).
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # add requirements-dev.txt for pytest and Jupyter
```
No other package is needed: the Sobol indices are computed in `phase10_experiments.py`, and AllenSDK is needed only to download the Allen data again.

## Test
```
python -m pytest -q tests          # 7 tests, a few seconds
python supplementary/code/independent_reference_implementation.py   # independent re-implementation of Eqs. 3 to 7
```

## Reproduce
```
python scripts/run_all.py quick            # pilot (smaller samples; for checking the installation only)
python scripts/run_all.py full             # all phases with the sample sizes of the article
python scripts/run_all.py full phase7      # one phase
python scripts/make_figures.py             # redraw Fig. 1-14 and Fig. S1-S6 into figures/
```
Random draws use fixed seeds written in the scripts (`numpy.random.default_rng(seed)`), so the tables reproduce exactly on the same package versions; small differences can appear with other versions.

## Figure and table reproduction map
Times are the sums of the logged full-run steps of the writing scripts on the author's Windows computer (12 logical processors); phases 4 to 10 use several cores where noted in the scripts. The full run of all phases is logged at about 3.9 hours.

**Figures** (plot code: `scripts/make_figures.py`)

| Item | Data files (results/) | Written by (scripts/) | Logged full-run time of the writing script(s) |
|---|---|---|---|
| Fig. 1 | none: drawn or simulated directly in `make_figures.py` with `src/dendritic_xor_model.py` | make_figures.py | about 5 s |
| Fig. 2 | none: drawn or simulated directly in `make_figures.py` with `src/dendritic_xor_model.py` | make_figures.py | about 5 s |
| Fig. 3 | architecture_control_results.csv, post_correction_architecture_controls.csv | phase2_core_mechanism.py, phase8_post_correction.py | 47 min |
| Fig. 4 | parameter_sweep_fine_results.csv, parameter_sweep_results.csv | phase3_parameter_robustness.py | 18 min |
| Fig. 5 | coincidence_window.csv, input_onset_jitter_equal_conditions.csv | phase5_jitter.py | 8 min |
| Fig. 6 | success_vs_update_fraction_k.csv, timing_kernel_mapping.csv | phase9_remaining.py | 12 min |
| Fig. 7 | none: drawn or simulated directly in `make_figures.py` with `src/dendritic_xor_model.py` | make_figures.py | about 5 s |
| Fig. 8 | jitter_margin_dependence.csv, jitter_results.csv | phase5_jitter.py | 8 min |
| Fig. 9 | capture_volume_results.csv | phase6_capture_volume.py | 25 min |
| Fig. 10 | allen_human_ephys_features.csv | data/ (Allen Institute download) | n/a |
| Fig. 11 | corrected_model_results.csv, per_neuron_tuned_search.csv | phase7_allen.py, phase9_remaining.py | 15 min |
| Fig. 12 | E1_cap_summary.csv | phase10_experiments.py | 88 min |
| Fig. 13 | allen_human_ephys_features.csv | data/ (Allen Institute download) | n/a |
| Fig. 14 | post_correction_sweep.csv | phase8_post_correction.py | 19 min |
| Fig. S1 | E4_sobol_indices.csv | phase10_experiments.py | 88 min |
| Fig. S2 | E7_noisy_input.csv | phase10_experiments.py | 88 min |
| Fig. S3 | parameter_heterogeneity_mc.csv | phase3_parameter_robustness.py | 18 min |
| Fig. S4 | none: drawn or simulated directly in `make_figures.py` with `src/dendritic_xor_model.py` | make_figures.py | about 5 s |
| Fig. S5 | parameter_sweep_fine_results.csv | phase3_parameter_robustness.py | 18 min |
| Fig. S6 | E5_equal_conditions_summary.csv | phase10_experiments.py | 88 min |

**Tables**

| Table | Content | Script(s) | Result files |
|---|---|---|---|
| 1, 2, 3 | Truth table, analysis map, parameter table | none (definitions; Table 3 values are in `src/dendritic_xor_model.py` and `scripts/phase8_post_correction.py`) | none |
| 4 | Starting boxes | phase6_capture_volume.py (25 min) | capture_volume_part1.csv |
| 5 | Architecture controls | phase2_core_mechanism.py (28 min); phase8_post_correction.py (19 min) | architecture_control_results.csv, post_correction_architecture_controls.csv |
| 6 | Gradual rule, altered settings | phase4_learning_rules.py (35 min) | learning_gradual_sensitivity_summary.csv |
| 7 | Equal-conditions comparison | phase10_experiments.py (88 min) | E5_equal_conditions_summary.csv |
| 8 | Human medians substituted | phase7_allen.py (2 min) | allen_median_diagnosis.csv |
| 9 | Corrected-regime summary | phase8_post_correction.py, with default-regime counterparts from phases 3 to 5 | post_correction_*.csv, parameter_heterogeneity_mc.csv, input_onset_jitter_equal_conditions.csv |
| S1 to S11 | Online Resource 1 tables | phase10_experiments.py and the phases listed in the index | see `supplementary/SUPPLEMENTARY_INDEX.csv` (item, CSV source file, image file) |

## Licence, data terms and citation
Code: MIT licence (`LICENSE`). The Allen Institute data are not covered by it (`data/README.md`). Citation: `CITATION.cff`; add the Zenodo DOI after the first release.
