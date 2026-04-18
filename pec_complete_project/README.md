# PEC-LGBM+FT Complete Project

This project packages a reproducible **Planner-Executor-Critic (PEC)** workflow
built around **LightGBM** and an **FT-style tabular Transformer**.

## What is included

- A runnable pilot implementation on the public **India gridded coal-mine methane**
  dataset (`gridded_ind_emissions.csv`)
- Reproducible project layout with configs, source modules, scripts, and outputs
- Precomputed pilot results in Excel and CSV
- Section IV experimental protocol text for the paper
- Extension templates for DsDPM66, conveyor anomaly, and mine-production datasets

## Important scope note

The included **working implementation** is for the directly available public pilot
dataset. The other target paper datasets are represented by adapter templates and
manifest files, because their raw files were not bundled into this package.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_india_pilot.sh
```

## Main experiment flow

1. Load and feature-engineer the India methane pilot dataset
2. Split into train / validation / test
3. Train a LightGBM **Planner**
4. Build a spatial contextual risk prior for the **Critic**
5. Train an FT-style tabular **Specialist**
6. Route uncertain Planner cases to the Specialist
7. Apply Critic validation using confidence and contextual risk
8. Export metrics, predictions, and workbook artifacts

## Precomputed outputs

- `results/pec_complete_project_results.xlsx`
- `outputs/precomputed/pec_india_results.xlsx`
- `outputs/precomputed/pec_india_test_predictions.csv`

## Project tree

- `src/data/india_pilot.py` — active pilot dataset adapter
- `src/models/planner_lgbm.py` — Planner model builder
- `src/models/specialist_ft.py` — FT-style Specialist
- `src/models/critic.py` — routing and validation logic
- `src/training/fit_pec.py` — end-to-end PEC run script
- `paper/section_iv_experimental_protocol.tex` — Section IV draft
