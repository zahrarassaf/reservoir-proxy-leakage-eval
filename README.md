# reservoir-proxy-leakage-eval

Code, leakage tests and run outputs for a leakage-controlled comparison of a 3-D convolutional network (CNN) and tree ensembles for one-step prediction of pressure and saturation increments in black-oil reservoir models (SPE9 and Norne).

Paper: *Leakage-controlled benchmarking of 3-D CNN and tree-ensemble proxies for one-step reservoir dynamics* (title as submitted; see the article for the final version).
Archived release: the version of record is archived on Zenodo; the DOI is given in the Data availability statement of the paper and on the Releases page of this repository.

## What this repository contains

```
code/      all scripts (keep them in one folder: they import each other)
results/   metrics, paired tests, run configurations and manifests of the runs reported in the paper (map below)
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

The SPE9 input deck is the public one from the OPM data repository, https://github.com/OPM/opm-data. Download `SPE9.DATA`, `PERMVALUES.DATA`, `TOPSVALUES.DATA` and `SPE9.GRDECL` from there and place them in the folder where you run the scripts. OPM data are distributed under the Open Database Licence (ODbL 1.0), see https://opm-project.org/?page_id=559. They are not copied into this repository. The Norne model (`NORNE_ATW2013.DATA`) is taken from the same OPM data repository. Generated `.npz` datasets are produced by `code/build_dataset.py` and `code/build_norne.py` and are not included because of their size.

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

`results/<run>/` holds, for each run reported in the paper, the metrics (`metrics_dynamic.csv`), the paired tests (`paired_tests.csv`), the channel results (`results_channels.csv`), the configuration (`config.json`) and the manifest (`manifest.json`). Leave-one-scenario-out runs add `loso_by_scenario.csv` and `loso_paired_by_scenario.csv`; roll-out runs add `rollout_rmse.csv`. Model weights and checkpoints are not included.

### Folder map

Each folder holds csv and json files only (no model weights). Layout: `<run>/<protocol>/` (`spatial`, `spatial_temporal`, `random`, `loso`, ...) with `config.json` and `manifest.json` next to the protocol folder, at the level of `<run>/`. Exceptions are noted below. Section numbers refer to the paper.

| Folder | What it is | Section |
|---|---|---|
| `outputs_full415` | Main run, spatial protocol, largest budget (5 members, 100 epochs, width 32, 8-fold TTA) | 6.1 to 6.5, 6.11 |
| `outputs_dynamic` | Space–time run (fast budget; the `spatial_temporal` folder is the one used) | 6.4 |
| `outputs_gpu` | Spatial and space–time runs, main configuration | 6.4, 6.11 |
| `outputs_rollout20` | Roll-out extension, 20 steps | 6.4 |
| `outputs_loso13` | Leave-one-scenario-out over 13 SPE9 scenarios | 6.6 |
| `outputs_norne` | Norne, first run (not the table in the paper; kept for completeness) | 6.7 |
| `outputs_norne2` | Norne, without well rates (main Norne table) | 6.7 |
| `outputs_norne_w` | Norne, with well rates, fast budget | 6.7 |
| `outputs_norne_w_medium` | Norne, with well rates, medium budget | 6.11 |
| `outputs_dynamic_medium` | Medium budget (5 members, 40 epochs, width 16). `random` is the random-split table | 6.8, 6.11 |
| `outputs_medium_spatial` | Medium budget, spatial protocol (same numbers as `outputs_dynamic_medium/spatial`) | 6.11 |
| `outputs_medium_final` | Despite the name, a fast-budget run (3 members, 25 epochs, width 8, 100,000 scored samples). `spatial_temporal` is the reduced run cited in 6.11 | 6.11 |
| `outputs_seed43`, `outputs_seed44` | Repeats of the spatial run with other seeds | 6.12 |
| `outputs_st_seed42` to `outputs_st_seed46` | Space–time repeats with five seeds | 6.12 |
| `outputs_separation/sweep/buf1` to `buf5` | Buffer sweep (buffer width 1 to 5), one seed, flat folders | 6.12 |
| `outputs_separation/budget/` | `fast_spatial`, `medium_spatial`, `fast_spatial_temporal`: budget comparison on identical samples | 6.12 |
| `outputs_separation/analysis/` | Summary tables computed from the sweep and budget runs: `budget_summary.csv`, `sweep_summary.csv`, `paired_buffer.csv`, `distance_profile.csv`, `coverage_by_distance.csv` | 6.12 |
| `outputs_geology` | Leave-one-geology-out | 6.13 |
| `outputs_xlayout_*` | New well layouts (flat csv files plus `manifest.json`) | 6.14 |

`run_registry.csv`, if present, lists every run with its protocol, code version, seed and budget.

### Notes

- Budgets: `--fast` = 3 members, 25 epochs, width 8; `--medium` = 5 members, 40 epochs, width 16; large = 5 members, 100 epochs, width 32.
- The sweep folders were renamed `buf1` to `buf5` from their original run names; the original name (for example `buf5_cap3_s42`) appears in the `run` column of `distance_profile.csv`.
- Runs were made with code versions 3.0 to 3.3; the manifest of each run records the script hash.

## Citation

Please cite the paper and the archived release (Zenodo record linked from the Releases page). A `CITATION.cff` file can be added after publication.

## Licence

Code: MIT (see `LICENSE`). Simulation inputs: see the Data section.
