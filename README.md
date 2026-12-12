# Limits of CO2-based forecasting and ventilation inference in buildings

Code, analysis plans, result tables, per-sample predictions and figure scripts for the article of the same title by Sergio Trilles, Francisco Ramos and Carlos González (Universitat Jaume I; Universitat Oberta de Catalunya), submitted to *Building and Environment*.

The study asks two questions about indoor CO2 records. The first is how much of the accuracy of a forecasting model can be reproduced by training it on surrogate records that keep only the power spectrum, or the spectrum and the marginal distribution, of the real ones. The second is what a regression on the CO2 mass balance can recover about ventilation when occupancy, room volume or airflow are unknown, and how the answer depends on the estimator.

## Layout

| Path | Content |
|---|---|
| `code/` | All analysis scripts, numbered in the order they were written. `load.py`, `prep.py`, `fc.py`, `ext.py`, `aal.py` and `oe7.py` are shared modules |
| `reports/07*_protocol.md` | Analysis plans written before each confirmatory analysis, with their deviation logs |
| `reports/03_*`, `08_*`, `10*` | Data audit, theoretical framework and result reports |
| `results/` | Every result table, the per-sample predictions (`*.csv.gz`) and run logs |
| `figures/` | Figures produced by the figure scripts, including earlier versions |
| `manuscript/final/tables/`, `supp_tables/` | LaTeX tables generated from `results/` by the table scripts |
| `data/README.md` | Where to download the six public datasets and where to place them |

The manuscript text itself is not part of this repository.

## Requirements

Python 3.10 and the packages in `requirements.txt` (`pip install -r requirements.txt`; `torch` is the CPU build). The recurrent-network experiments in `07_confirm_forecast.py`, `12_ext_forecast.py`, `16_capacity_sweep.py`, `20_aal_forecast.py` and `44_transfer_extra.py` are the slow steps; `44_transfer_extra.py` was run on a GPU.

## Reproducing

Scripts are run from inside `code/` and read and write through relative paths. After placing the data as described in `data/README.md`:

```
cd code
python 01_audit.py; python 03_explore_stats.py; python 04_explore_events.py
python 05_forecast_prelim.py; python 06_ident_prelim.py
python 07_confirm_ident.py; python 08_sim_estimator.py
python 07_confirm_forecast.py
python 09_analyze_confirm.py; python 09b_by_school.py
python 11_ext_audit.py ../data/external/upc_14621677/ieq-dataset.csv
python 12_ext_forecast.py; python 13_ext_identifiability.py; python 14_ext_analyze.py
python 15_robustness.py; python 16_capacity_sweep.py; python 17_sweep_analyze.py; python 18_ext_vs_ridge_site.py
python 19_aal_audit.py ../data/external/aalborg_10673763/dataset__2023_02_27__2023_12_31.csv
python 20_aal_forecast.py; python 21_aal_identifiability.py; python 22_aal_analyze.py
```

Scripts `23` to `55` add the SDU, ROBOD and Aalto analyses, the closed-loop simulation, the estimator comparison (including output error), the meta-analytic synthesis, and the tables and figures of the article; each states its inputs and outputs in its docstring, and they can be run in numerical order. Because `results/` is included, the table and figure scripts (`26`, `28`, `33`, `36`, `40`, `49`, `50`, `51`, `55`) can be run without repeating the experiments.

Seeds are fixed in the scripts. Recurrent-network results can differ in the third decimal across BLAS and thread configurations. Some logs in `results/` contain warnings and tracebacks from interrupted or resumed runs and are kept as they were produced, with the local user path replaced.

## Analysis plans

The plans in `reports/07*_protocol.md` were written before the corresponding analyses were run, but they were not registered with a third party, so this cannot be verified independently. Deviations are logged in the same files, and post hoc analyses are labelled as such in the reports. Some scripts and reports cite internal review notes of earlier drafts (`reports/21_chatgpt_review.md`, `reports/23_chatgpt_review_v6.md`), which were produced with a language model and are not included; the analyses they motivated are post hoc and are reported as such.

## Data

The six datasets are public and are not redistributed here; see `data/README.md`.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep the licences given by their authors.

## Citation

See `CITATION.cff`. Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25120399 (all versions: https://doi.org/10.5281/zenodo.25120398).
