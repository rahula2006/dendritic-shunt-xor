# Changes made for submission
- Layout: model and helpers in `src/`, analysis scripts in `scripts/`, final figures in `figures/`; every script resolves paths from the repository root and can be run from any directory.
- Every `.py` file has a header docstring (what it produces, inputs, outputs, run command). Unused imports and dead variables removed; no model equation, parameter value or result changed.
- `run_all.py`: phases run in numeric order, argument checks, archive named `results_archive.zip`. Notebook: `notebooks/reproduce_all_results.ipynb` adapted to the new layout.
- Tests: 7 tests; comparison with the original code now at 1e-12 mV (measured 7e-15 mV) and skipped, not passed, if the original file is absent.
- `phase7_allen.py`: the audit log line is computed from the data. `requirements.txt` and `environment.yml` pinned to the versions of the article run.
- Added LICENSE (MIT), CITATION.cff, .gitignore, data/README.md, `make_figures.py` and the Reproduction Map in README.md.
