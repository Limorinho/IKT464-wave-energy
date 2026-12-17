# Estimating Wave Energy Potential in Norwegian Waters

UiA IKT464 project (7.5 ECTS, autumn 2026). Supervisors: Turgay Celik and Zhiyu Jiang.

The project estimates the **theoretical wave power** (kW per metre of wave crest) at sea from
**Sentinel-1 radar images**, using the **NORA3 wave hindcast** as labels and a **wave buoy** as an
independent check. It covers three open-sea regions off Norway from 2020 to 2025. All steps are Python
scripts and can be rerun from the raw sources.

![Pipeline](figures/pipeline_simple.png)

## Contents

- [Setup](#setup)
- [Data sources](#data-sources)
- [Running the pipeline](#running-the-pipeline)
- [Repository layout](#repository-layout)
- [Current results](#current-results)
- [Notes and known issues](#notes-and-known-issues)

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync            # install the pinned dependencies (uv.lock)
uv run pytest      # unit tests: wave power, radar spectrum, statistics, seam detection
```

Downloading Sentinel-1 data needs a free account on the
[Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu). Copy `.env.example` to `.env`
(git-ignored) and fill in your user name and password. NORA3 and the buoy data need no account.

Training the CNN needs a CUDA GPU. Everything else runs on a CPU.

## Data sources

| Data | Provider | Access | Used for |
|---|---|---|---|
| NORA3 wave hindcast (WAM, 3 km, hourly) | MET Norway | THREDDS / OPeNDAP, no account | Labels: wave height, period, wind, wave power |
| Sentinel-1 IW GRDH (VV + VH), 2020–2025 | ESA / Copernicus | CDSE catalogue and download, free account | Model input: radar patches |
| E39 buoy D, Breisundet | Statens vegvesen, via MET Norway | THREDDS / OPeNDAP, no account | Checking NORA3 against measurements |

Credit lines for figures and products:
- "Based on data from the Norwegian Meteorological Institute"
- "Contains modified Copernicus Sentinel data [2020–2025]"

The pipeline icons are from Font Awesome Free (CC BY 4.0).

The three study regions are set in `config/sites.yaml`:

| Region | Centre | Depth |
|---|---|---|
| `south_sn2` (Sørlige Nordsjø II) | 56.80° N, 4.90° E | ~60 m |
| `west_stad` (offshore Stad) | 62.20° N, 4.60° E | ~200 m |
| `north_lofoten` (offshore Lofoten) | 68.50° N, 12.50° E | ~140 m |

## Running the pipeline

Run all commands from the repository root. The stages follow the pipeline figure, and each stage reads
the output of the stage before it, so run them in the order below. The long-running download steps are
resumable: if one stops (server outage, rate limit), rerun the same command and it continues where it
stopped. Scripts marked with † import from other scripts and need `PYTHONPATH=scripts`.

Settings come from `config/sites.yaml`: the regions (`regions:`), the dataset period, polarisations and
patch geometry (`dataset:`, name `v2`), the NORA3 address and variables (`nora3:`), and the Breisundet site
used for the first checks (`sites:` and `period:`, January 2024). All dataset outputs go to
`data/processed/dataset_v2/`; all figures go to `figures/`.

Approximate run times on the project server (128 CPU cores, one GPU): stage 2 about 8 h and stage 3 about
16 h (both limited by the data servers, not the CPU); everything else minutes, except the CNN (about
15 min per run on a GPU slice).

### 1. First checks at the Breisundet buoy (January 2024)

These steps check the data sources on one site and month. Later stages do not depend on them.

```bash
uv run python scripts/fetch_nora3.py           # NORA3 point series at the buoy, wave power
uv run python scripts/compare_buoy.py          # NORA3 vs buoy: bias, RMSE, correlation
uv run python scripts/fetch_sentinel1.py --list   # list the Sentinel-1 scenes (no login)
uv run python scripts/fetch_sentinel1.py       # download the configured scene (needs .env)
uv run python scripts/sar_vs_nora3.py          # one radar image next to the NORA3 wave map
uv run python scripts/sar_batch.py             # the same for every pass in the month
```

### 2. NORA3 label cache and wave resource (2020–2025)

```bash
uv run python scripts/nora3_timeseries.py      # hourly NORA3 at the 27 label cells -> data/raw/nora3_cells/
uv run python scripts/region_map.py            # map of the study regions
uv run python scripts/extracted_energy.py      # wave height -> wave power -> yearly energy
```

`nora3_timeseries.py` sends about 6,600 requests to thredds.met.no and pauses between them, because the
server limits request rates. Its cache is used for all labels in stage 3.

### 3. Dataset: radar processing and patches

```bash
uv run python scripts/build_dataset.py         # search, calibrate, denoise, project, cut 3x3 patches (needs .env)
uv run python scripts/dataset_overview.py      # counts and example patches
uv run python scripts/make_features.py         # 20 patch features + detections (ships, seams, wind floor)
```

`build_dataset.py` reads only small windows of each image directly from the Copernicus servers; it
logs in once and reuses the token. Use `--regions` or `--limit N` for a small test run.

### 4. EDA and verification (decides what is removed)

```bash
uv run python scripts/eda_verify.py            # distributions, CMOD5.N physics check, alignment
uv run python scripts/heatmaps.py              # Hs–Te occurrence and feature–label correlations
uv run python scripts/seam_examples.py         # sub-swath seam figure
uv run python scripts/eda_outliers.py          # outlier screen -> qc.parquet (exclude = artefacts only)
uv run python scripts/eda_outlier_scatter.py   # brightness vs wind with outliers coloured by type
```

### 5. ML-ready data

```bash
uv run python scripts/make_ml_ready.py         # remove artefacts, split by week, normalisation stats
```

Output: `ml_ready.parquet` (one row per kept patch, with its split) and `norm_stats.json`. Every model
reads only these files.

### 6. Models

```bash
uv run python scripts/xgb_baseline.py                           # linear model + XGBoost
uv run python scripts/train_mlp.py                              # MLP, average of 5 seeds
uv run python scripts/train_cnn.py --variant image --epochs 30  # ResNet-18 on the patches (GPU)
```

Each model writes its test and validation predictions to `predictions/<model>.parquet` and
`predictions/<model>_val.parquet`; the CNN weights go to `models/cnn_image.pt`. The reported CNN results
use `--variant image` with the default settings (seed 0). `train_cnn.py --variant context` (adds region and
season as inputs) is an optional extension that is not part of the reported results; if it is run,
the evaluation scripts include it automatically. `train_cnn.py --predict-only` rewrites the predictions
from saved weights.

### 7. Evaluation

```bash
uv run python scripts/compare_models.py                    # all models on the same test weeks, kW/m correction
uv run python scripts/metrics.py                           # all metrics, 95% CI, paired tests, LaTeX tables
uv run python scripts/three_day_means.py                   # 3-day mean wave power vs NORA3 (test weeks)
uv run python scripts/qc_sensitivity.py                    # results with stricter / lenient / no cleaning rules
PYTHONPATH=scripts uv run python scripts/model_checks.py   # features vs model, shuffled labels, leave-one-region-out †
PYTHONPATH=scripts uv run python scripts/audit_checks.py   # extraction and leakage audit †
```

`compare_models.py` must run before `metrics.py` and `three_day_means.py`.

### 8. Validation against the Breisundet buoy (2020–2024)

Applies the trained models (stage 6) to patches next to the buoy, a site they were not trained on.
Run the stages in order; each saves its output to `data/processed/buoy_validation/`.

```bash
for s in scenes landmask build buoy nora3 evaluate; do
  PYTHONPATH=scripts uv run python scripts/buoy_validation.py $s
done
```

### Other scripts

`linear_baseline.py` is the first linear check (patch means and NORA3 wind alone).
`pipeline_diagram.py` and `pipeline_simple.py` draw the pipeline figures.

## Repository layout

```
config/sites.yaml            regions, periods, data-source URLs, dataset settings
src/wave_energy/             library code
  config.py                    paths and config loading
  nora3.py, nora3_cache.py     NORA3 access (OPeNDAP) and the label cache
  sentinel1.py                 CDSE search/download, calibration, noise removal, map projection
  sar_compare.py               single-scene radar vs NORA3 comparison (stage 1)
  dataset.py, regions.py       patch geometry, labels, week-based split
  features.py                  20 patch features, ship (CFAR) and sub-swath seam detection
  wave_power.py                deep-water and finite-depth wave power
  buoy.py, stats.py            buoy data and agreement statistics
  ml.py                        shared model helpers (data loading, scores, kW/m correction)
scripts/                     one script per pipeline step (see above); each has a docstring with usage and outputs
tests/                       unit tests (uv run pytest)
data/raw/                    downloaded data (git-ignored); data/raw/nora3_cells/ = label cache
data/processed/dataset_v2/   patches (*.npz per image), index.parquet, features.parquet, qc.parquet,
                             ml_ready.parquet, norm_stats.json, model results (*.json), predictions/, models/
data/processed/buoy_validation/   buoy validation (stage 8)
figures/                     all figures; figures/tables/ = LaTeX tables from metrics.py and qc_sensitivity.py
```

`data/` is git-ignored except for empty placeholder folders: everything in it is rebuilt by the scripts
(stages 2 and 3 download it again), except the supervisor file noted below.

## Current results

Dataset v2 has 34,267 patches of 5.12 × 5.12 km from 4,404 Sentinel-1 images (4,129 satellite passes). The EDA
stage removes 2,880 artefacts: 1,623 repeated frames, 932 ships or platforms (CFAR detector) and 325
sub-swath seams. That leaves 31,387 patches, split by whole calendar weeks into 18,799 training, 6,216
validation and 6,372 test patches.

Results on the test weeks (kW/m after the bias correction):

| Model | R² of ln(wave power) | RMSE [kW/m] |
|---|---|---|
| Climatology (region and month, no image) | 0.31 | 66.4 |
| Linear, 3 patch averages | 0.45 | 54.8 |
| XGBoost, 20 features | 0.80 | 29.4 |
| MLP, 20 features | 0.81 | 40.8 |
| CNN (ResNet-18), image only | 0.84 | 33.8 |

Run `scripts/metrics.py` for the full set, with 95% intervals and paired tests. Run `scripts/qc_sensitivity.py`
to check that the results do not depend on the cleaning thresholds. The numbers above are from 20 Nov 2026 and
change when the pipeline is rerun.

## Notes and known issues

- **Theoretical resource only.** Wave power is the energy carried by the waves, not what a device can
  capture. The "extracted" energy in `extracted_energy.py` uses **assumed** capture width ratios
  (10–30%) as a placeholder.
- **Labels come from NORA3**, so the models can only be as accurate as NORA3. At the sheltered Breisundet
  buoy, NORA3 overestimates the wave energy by about 45%.
- **Converting back to kW/m.** The models predict ln P, and exp(prediction) underestimates the mean wave
  power by 16–19%. `compare_models.py` multiplies each model's kW/m predictions by a ratio-of-means factor
  estimated on the validation weeks (1.15–1.23 for XGBoost, the MLP and the CNN). On the test weeks this puts
  the mean within 0–4% of NORA3. The smearing estimate (Duan 1983) is reported too, but it overcorrects,
  because the errors are much larger in calm seas. Results in kW/m are in `model_comparison.json` and
  `figures/bias_correction_v2.png`.
- **NORA3 server address.** On 11 Nov 2026 the NORA3 wave folder on thredds.met.no returned "not
  found". The local cache has all the data the pipeline needs. Check the address in `config/sites.yaml`
  before downloading again.
- **CDSE limits.** Too many logins lock the account. The pipeline logs in once and reuses the token,
  which is cached in the git-ignored `.cdse_token.json`.
- **Supervisor data.** `data/raw/supervisor/metOcean_SN2_2005.nc` is the only copy of a file shared by
  the supervisors. Do not delete it.
