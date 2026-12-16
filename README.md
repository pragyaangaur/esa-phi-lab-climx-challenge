# ESA Φ-lab ClimX Challenge: an extreme-aware climate emulator

This repository holds the solution of Pragyaan Gaur for [ClimX: Extreme-aware climate model emulation](https://www.kaggle.com/competitions/climx-main-track), the main track of the ClimX challenge hosted on Kaggle by the Image and Signal Processing Group of the Universitat de València, with prizes from ESA Φ-lab. The task is to emulate daily surface fields of the NorESM2-MM Earth system model for the held-out SSP2-4.5 scenario (2015 to 2100) from its forcings alone. The official code turns the daily fields into 15 annual climate extreme indices, and the score is the region-wise normalised Nash-Sutcliffe efficiency (nNSE) of those index maps over AR6 land regions.

The emulator is statistical and runs on a laptop with 16 GB of RAM. It predicts a warming curve from the forcings, fits a forced daily mean for every land cell, and adds real weather from training years at a similar warming level. The temperature residuals are mapped through per-cell quantile curves that shift with warming. The indices are computed for every realization with an exact numba reimplementation of the official index code, and the final prediction is their unweighted mean over 1,000 realizations.

## Status

The competition closed on 15 December 2026. This repository is a finished research record and is not under active development. The final Kaggle submissions were v3 (public score 0.0982, 9th on the public leaderboard when it was submitted) and v2 (public score 0.0959). The code is released under the competition rules, which allowed publishing it after the deadline.

Some limits are worth knowing before you reuse it. The pipeline needs about 130 GB of disk for the full-resolution data and runs as a sequence of scripts, not as one command. It outputs only the variables that the 15 indices need (`tas`, `tasmax`, `tasmin` and `pr`). The competition data are not included.

## Results

Validation is leave-one-scenario-out (LOSO) on the three training SSPs. The model is fitted on the historical run plus two SSPs and scored on the third, with the official metric restricted to the 27,871 scored land cells. Full-resolution LOSO has tracked the public leaderboard closely: the public gain from v1 to v2 (+0.023) equals the LOSO gain.

| Model | ssp126 | ssp370 | ssp585 | LOSO mean | Public score |
| --- | --- | --- | --- | --- | --- |
| v1: harmonic forced mean plus resampled training weather | 0.017 | 0.158 | 0.186 | 0.120 | 0.0731 |
| v2: warming-level analog draws, SSP offset, systematic resampling | 0.039 | 0.176 | 0.214 | 0.143 | 0.0959 |
| **v3: v2 plus quantile-shift mapping of temperature residuals** | **0.0402** | **0.1776** | **0.2157** | **0.1445** | **0.0982** |
| v3 with fast and slow warming regressors (`fs`) | 0.0404 | 0.1788 | 0.2098 | 0.1430 | 0.0936 |

LOSO scores use 200 realizations and the public scores use 1,000. v3 is the final model. The complete record of experiments, including the many variants that did not help, is in [`docs/results.md`](docs/results.md), and the raw outputs are in [`logs/`](logs).

## Method (v3)

1. **Warming curve.** The global mean temperature G(year) is a two-timescale impulse response (15 and 100 years) to the effective greenhouse forcing and to the global SO2 emissions. The fit uses the historical run from 1950 and the training SSPs, and a constant for SSP years absorbs the step at 2015 that the forcings do not explain. The time constants were chosen on held-out GMT error.
2. **Forced daily mean.** For every land cell and variable, the daily mean is a regression on three seasonal harmonics multiplied by [1, G]. Precipitation residuals are ratios to this mean, and temperature residuals are differences.
3. **Analog draws.** Each target year draws residual years from the training pool with Gaussian weights on the distance between their warming levels (bandwidth 0.75 K). The 1,000 draws per target year are taken by systematic resampling, and the same draws are used for every cell, variable and index.
4. **Quantile-shift mapping.** For every cell, month and temperature variable, 17 residual quantiles are fitted as linear functions of G on 6 warming bins of the pool. Each source day is mapped from its own year's quantile curve to the target year's curve. Precipitation keeps the analog year's ratios.
5. **Indices and averaging.** The 15 indices are computed on every realization with `src/fast_indices.py`, which matches `indices_xclim.py` of the official repository exactly on every count index and to float32 rounding on Rx5day, R95p and SDII. The submission is the unweighted mean over realizations, as the rules require.

Ocean cells are never scored, but they must be finite. They are filled from a coarse lite-grid run of v1.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/common.py` | Data loading, official index code and official metric loaded from the reference repository |
| `src/emulator_v1.py` | Warming model, harmonic design and the first lite-grid emulator |
| `src/emulator_full.py` | Full-resolution emulator (`FullEmulator`) with the v2 and v3 settings and every experimental option |
| `src/fast_indices.py` | Numba implementation of the 15 indices and of the emulation kernels |
| `src/full_score.py` | Official rnNSE restricted to the scored land cells |
| `src/forcing_pcs.py`, `src/spatial.py` | Aerosol-map principal components and spatial smoothing over land, used only in experiments |
| `scripts/` | Data download and extraction, truth building, validation, experiments and submission builders |
| `logs/` | Outputs of every validation and experiment run |
| `docs/results.md` | Experiment record with all scores |

## Setup

The code was run with Python 3.13 on macOS. Create an environment and install the dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Clone the official ClimX repository into `reference_repo/`. The index code and the metric are imported from it:

```bash
git clone https://github.com/IPL-UV/ClimX reference_repo
```

The lite Kaggle dataset provides the forcings and the lite fields. Download it into `data/kaggle/` with the Kaggle CLI (`kaggle competitions download -c climx-main-track`) and unzip it there. `sample_submission.parquet` should sit in `data/kaggle/`, and the lite NetCDF files in `data/kaggle/archive/`. The full-resolution data come from the [ClimX Hugging Face dataset](https://huggingface.co/datasets/isp-uv-es/ClimX). The competition data are not included in this repository, because the rules forbid redistributing them.

## Reproducing the submission

Every script takes the source folder as its first argument and should be run with `python -I`, which keeps the scripts folder off the import path.

```bash
# 1. Download the full-resolution files and keep only the scored land cells (about 64 GB on disk)
scripts/download_full.sh

# 2. Optional: cell-major copies that make reads about 4 times faster (another 64 GB)
.venv/bin/python -I scripts/transpose_full.py

# 3. 1961-1990 percentile thresholds and the truth indices of the training SSPs
.venv/bin/python -I scripts/build_full_truth.py src

# 4. Leave-one-scenario-out validation of v3 with 200 realizations
.venv/bin/python -I scripts/loso_full.py src 200 ssp370,ssp126,ssp585 2000 v3

# 5. Lite v1 prediction for the ocean cells, then the SSP2-4.5 submission with 1,000 realizations
.venv/bin/python -I scripts/make_submission.py src 100 submissions/v1_lite_r100.parquet
.venv/bin/python -I scripts/make_submission_full.py src 1000 submissions/v3_full_r1000.parquet v3
```

On a 10-core laptop with 16 GB of RAM, one LOSO fold takes about 23 minutes and the submission about 75 minutes. Random draws use fixed seeds. Both validation and submission scripts also accept a v3 variant as `v3x:NAME:{json}`, where the JSON holds `FullEmulator` options, for example `v3x:v3fs:{"extra": ["noA", "fs"]}`.

The fast experiment loop is `scripts/exp_draws.py`. It runs on every third land cell, fits once per fold and scores several draw schemes against each other:

```bash
.venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 0.75s dummy=1 h0=100 extra=noA qmap=1
```

## Licence

This code is released under the MIT licence (see [`LICENSE`](LICENSE)). The official ClimX repository, which this code imports for the index code and the metric, is also MIT-licensed by the Image Processing Lab of the Universitat de València.
