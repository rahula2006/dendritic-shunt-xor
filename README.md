# Dendritic shunt recruitment XOR: code and data

Code and data for "Shunt Recruitment by Summed Dendritic Voltage Can Compute XOR in a Two-Branch Neuron Model: Tests of Architecture, Learning and Transfer to Human Cortical Parameters" (Rahul Haridas). This is a computational model; it does not show that biological neurons compute XOR this way.

## Directory map
| Path | Content |
|---|---|
| `src/` | Model and shared functions |
| `scripts/` | Analysis phases, figure scripts, reference implementation |
| `scripts/revision_controls.py` | **Revision controls** (lumped, cable-like, point-neuron architectures) |
| `scripts/complete_not_run.py` | **Input-strength and corrected-architecture runs** |
| `data/input_strength.csv` | **Input-strength results** |
| `data/corrected_architectures.csv` | **Corrected-regime architecture results** (see also `post_correction_architecture_controls.csv`) |
| `data/` | All result CSVs/JSON, run log, supplementary index, Allen ephys features |
| `supplementary/` | Supplementary figures S1-S6 and their data |
| `figures/` | Figure files |
| `tests/`, `original/` | Unit tests and the original code they compare against |

## Run (from the repository root)
    pip install -r requirements.txt
    python scripts/revision_controls.py          # writes revision_controls_results.json
    python scripts/complete_not_run.py .         # writes input_strength.csv, corrected_architectures.csv, complete_not_run_results.json
    python scripts/run_all.py quick              # or: full ; writes to results/
    pip install -r requirements-dev.txt && python -m pytest -q tests
    python scripts/independent_reference_implementation.py

To redraw figures from the released data (the scripts read `results/`):

    mkdir -p results && cp data/*.csv results/
    python scripts/make_figures.py . figures_new
    mkdir -p figures && python scripts/make_fig3_architectures.py   # Fig. 3 from the reported counts

Notes: `quick` runs use fewer draws and will not match the reported numbers. `SUPPLEMENTARY_INDEX.csv` uses the original `results/` paths and does not list the later input-strength and architecture controls. `README_analysis.md` is the earlier detailed description.
