# reservoir-proxy-leakage-eval

Code, leakage tests and run outputs for a leakage-controlled comparison of a 3-D convolutional network (CNN) and tree ensembles for one-step prediction of pressure and saturation increments in black-oil reservoir models (SPE9 and Norne).

Paper: *Leakage-controlled benchmarking of 3-D CNN and tree-ensemble proxies for one-step reservoir dynamics* (title as submitted; see the article for the final version).
Archived release: Zenodo DOI `10.5281/zenodo.XXXXXXX` (to be filled in after the first release).

## What this repository contains

```
code/      all scripts (keep them in one folder: they import each other)
results/   metrics, paired tests, run configurations and manifests of the runs reported in the paper
data/      README only: where the simulation inputs come from
```

### code/

| File | Purpose |
|---|---|
| `cnn_dynamic_spe9.py` | Main pipeline (code version 3.3): data handling, spatial / space-time / leave-one-scenario-out protocols, CNN, tree and ridge baselines, metrics, cluster bootstrap, conformal intervals |
| `test_no_leakage.py` | Leakage test suite (support disjointness, every sample tested once, future perturbation, and related checks) |
| `build_dataset.py` | Converts OPM Flow output into the `.npz` file used by the pipeline |
| `build_norne.py` | Builds the Norne dataset |
| `make_spe9_scenarios.py` | Generates the 13 SPE9 operating scenarios (Section 6.6) |
| `make_spe9_layouts.py`, `run_layouts.sh`, `run_xlayout.py`, `xlayout_summary.py` | New well layouts (Section 6.14) |
| `time_inference.py` | Inference and training time (Section 6.15) |
| `run_seed.py` | Repeats a finished run with another seed, taking all other settings from its `config.json` (Section 6.12) |
| `run_rollout_ext.py` | Roll-out extension (Section 6.4) |

Run every script from inside `code/`.

## Environment

The reported results were produced on a CPU (Windows 11) with Python 3.13.2, NumPy 2.2.3 and PyTorch 2.9.1 (CPU build); scikit-learn is also required. Exact floating-point values may differ across hardware. The simulations behind Section 6.6 and Section 6.14 were produced with OPM Flow 2026.04.

```
pip install -r requirements.txt
```

## Data

The SPE9 input deck is the public one from the OPM data repository, https://github.com/OPM/opm-data. Download `SPE9.DATA`, `PERMVALUES.DATA`, `TOPSVALUES.DATA` and `SPE9.GRDECL` from there and place them in the folder where you run the scripts. OPM data are distributed under the Open Database Licence (ODbL 1.0), see https://opm-project.org/?page_id=559. They are not copied into this repository.

## Reproducing the runs

Two training budgets are used for most experiments (Table 4.1 of the paper):

| Budget | CNN members | Max. epochs (patience) | Base width | Patches per epoch |
|---|---|---|---|---|
| `--fast` | 3 | 25 (5) | 8 | 8,000 |
| `--medium` | 5 | 40 (8) | 16 | 20,000 |

The largest budget (5 members, 100 epochs, width 32, 40,000 patches per epoch, eight-fold test-time augmentation) is used in Sections 6.11 and 6.12.

Examples (see the header of each script for all options):

```
# repeat a finished run with another seed
python run_seed.py --config <run>/config.json --seed 43 --out <new_output_folder>

# roll-out extension of a finished run
python run_rollout_ext.py --src <run> --horizon 20 --starts 12

# leakage tests
python test_no_leakage.py
```

The main command line of `cnn_dynamic_spe9.py` (protocol, budget, output folder) is documented in the header of the script.

The runs reported in the paper were made with code versions 3.0 to 3.3. Versions after 3.0 add options and outputs and keep the earlier defaults. Every run stores a manifest (hash of the script and the data file, package versions and full configuration), so the exact code version of each run can be checked.

## Results

`results/<run>/` holds, for each run reported in the paper, the metrics (`metrics_dynamic.csv`), the paired tests (`paired_tests.csv`), the configuration (`config.json`) and the manifest. Leave-one-scenario-out runs add `loso_by_scenario.csv` and `loso_paired_by_scenario.csv`; roll-out runs add `rollout_rmse.csv`. Model weights and checkpoints are not included.

## Citation

Please cite the paper and the archived release (Zenodo DOI above). A `CITATION.cff` file can be added after publication.

## Licence

Code: MIT (see `LICENSE`). Simulation inputs: see the Data section.
