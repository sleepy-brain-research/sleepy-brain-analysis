# Perivascular MRI Markers and Functional Connectivity After Partial Sleep Deprivation Across Age Groups

Python code for the main statistical analyses and Figures 1–4 of the Stockholm Sleepy Brain Study reanalysis. The original MRI dataset is available on [OpenNeuro (ds000201, version 1.0.3)](https://openneuro.org/datasets/ds000201/versions/1.0.3).

| Script | What it produces |
| --- | --- |
| [Main_analyses.py](Main_analyses.py) | PVS, DTI-ALPS, global functional connectivity, run-level quality control, and integrated analyses from derived study tables. It also writes the plotting inputs for Figures 1–3. |
| [main_figures.py](main_figures.py) | Figures 1–4 in PNG and PDF, plus summary tables for Figures 2 and 4. |

The repository includes [aggregate model estimates for Figure 4](data/figure4_network_pair_model_sensitivity.csv), not participant-level data. The scripts do not preprocess MRI scans or refit the Figure 4 network-pair models. See the accompanying manuscript's Data and Code Availability statement for information about access to derived study tables.

## Set up

From the repository root, using Python 3.12:

```sh
python -m pip install -r requirements.txt
```

## Recreate Figure 4 without private inputs

```sh
python main_figures.py --figure 4 --out outputs/figures
```

This redraws the heatmap from 140 saved estimates (28 Yeo-7 network pairs across five model specifications). The core, baseline-adjusted, and global signal variability models used 69 participants; the two motion-adjusted models used 68. Replotting does not refit the models or alter the cohort.

## Recreate Figures 1–3 from saved plotting tables

If you have the derived study tables, place the files below in the local, Git-ignored `private_inputs/` folder.

| Figure | Files |
| --- | --- |
| 1 | `participants.csv`, `pvs_paired_sessions.csv`, `alps_qc_approved.csv` |
| 2 | `participants.csv`, `fc_metrics.csv` |
| 3 | `figure3_global_fc_change_by_age.csv` |

The script also accepts `participants(1).csv` and `pvs_paired_sessions(1).csv`.

```sh
python main_figures.py --data-dir private_inputs --out outputs/figures
```

This generates all four figures. Add `--figure 1`, `--figure 2`, or `--figure 3` to run a single figure.

## Run the main analyses and then recreate the figures

Place the following derived inputs in `private_inputs/`:

| Input group | Files |
| --- | --- |
| Study and ALPS QC | `sleep.xlsx`, `session_condition_mapping.xlsx`, `dwi_alps_qc_table.xlsx` |
| FC and run QC | `fc_subject_session_metrics_augmented.csv`, `run_level_motion_global_qc.csv` |
| PVS, session 1 | `total_pvs_volumes_detailed.csv`, `regional_pvs_analysis(1).csv` |
| PVS, session 2 | `total_pvs_volumes_detailed(1).csv`, `regional_pvs_analysis.csv` |

```sh
python Main_analyses.py --data-dir private_inputs --out outputs/tables
python main_figures.py --data-dir private_inputs --plot-inputs outputs/tables/private_plot_inputs --out outputs/figures
```

The analysis script creates five plotting tables for Figures 1–3. The figure script uses those tables and the saved estimates for Figure 4. If you have a local copy of the Figure 4 estimate file under `--data-dir`, it takes precedence over the bundled copy. No R installation is needed.

Functional connectivity changes are partial sleep deprivation (PSD) minus normal sleep. The rest run did not include ratings; the sleepiness run included sleepiness ratings in both sessions.
