# ClimX experiment log

All scores below are local leave-one-scenario-out (LOSO) scores on the lite 12×18 grid. Both truth and prediction are upscaled to 192×288 with nearest neighbour, then scored with the official `rnNSE.py`. Indices come from the official `indices_xclim.py` (xclim 0.59.1), with the historical run as the percentile base, the same way the starter notebook does it. Each LOSO fold trains on historical plus the other two SSPs.

The lite grid is a 16×16 block average of the full grid, so its daily weather is smoother than the full-resolution truth. Lite scores are a guide for choosing between methods. They are not a forecast of the leaderboard.

## Pipeline (17 October 2026)

| File | Role |
| --- | --- |
| `src/common.py` | Loads lite data, wraps the official index code and the official metric, caches truth indices in `cache/` |
| `src/emulator_v1.py` | Emulator v1 |
| `scripts/loso.py` | LOSO runner. Usage: `.venv/bin/python -I scripts/loso.py src N_REAL ssp370,ssp126,ssp585 [scale_sd=1]` |
| `scripts/make_submission.py` | Fits on all training data and writes the ssp245 parquet |
| `scripts/g_variants.py` | Compares warming-model variants by held-out GMT error |
| `logs/` | Raw outputs of every run |

Sanity checks pass. Truth against itself scores 1.0, and the per-cell truth mean scores 0.0.

## Emulator v1

The forcings are turned into a global warming curve G(year) with a two-timescale impulse response. The forced daily mean of each variable in each cell is a seasonal harmonic regression on G and the global SO2 series. A realization adds the residual weather of a randomly drawn training year to the forced mean. Precipitation uses a ratio in place of a difference. The 15 indices are computed per realization and then averaged with equal weights.

## Results

| Run | ssp370 | ssp126 | ssp585 | Mean |
| --- | --- | --- | --- | --- |
| v1, 10 realizations, old warming model | 0.189 | | | |
| v1, 50 realizations, old warming model | 0.221 | −0.036 | 0.250 | 0.145 |
| v1, 50 realizations, lagged-aerosol warming model | **0.222** | **0.036** | **0.248** | **0.169** |
| Same, plus residual spread scaled with G | 0.221 | 0.032 | 0.251 | 0.168 |

Per-index scores for the best run are in `logs/loso_v1g_50.log`.

## Full resolution (18 October 2026)

Week 2 moved everything to the 27,871 scored land cells at full resolution.

| File | Role |
| --- | --- |
| `src/fast_indices.py` | Numba version of the 15 indices on (cells, days) arrays, and the fused realization kernel `emulate_block` |
| `scripts/check_fast_indices.py` | Compares it with the official xclim code on random cells |
| `src/full_score.py` | The official rnNSE restricted to land cells. `scripts/check_full_score.py` shows it gives the same number as `rnNSE.score` |
| `scripts/build_full_truth.py` | Writes `cache/full_thresholds.npz` (1961–1990 percentiles from xclim's own `percentile_doy`) and `cache/truth_full_<scen>.npz` |
| `scripts/transpose_full.py` | Writes cell-major copies of the data to `data/full_land_T/` (64 GB), which made reading a block of cells about 4 times faster |
| `src/emulator_full.py` | Emulator v1 ported to full resolution, fitted per chunk of 2,000 cells |
| `scripts/loso_full.py`, `scripts/make_submission_full.py` | LOSO runner and ssp245 submission writer |

The numba indices match xclim on 300 random cells × 86 years of ssp370. All 12 count indices are identical. Rx5day, R95p and SDII differ only by float32 rounding, at most 4e-7 relative. The truth cache passes the sanity checks: truth against itself scores 1.0 and the per-cell truth mean scores 0.0. The four truth caches take about 10 minutes to build, and a LOSO fold with 100 realizations takes about 8 minutes.

| Run | ssp370 | ssp126 | ssp585 | Mean |
| --- | --- | --- | --- | --- |
| v1 full res, 100 realizations | **0.158** | **0.017** | **0.186** | **0.120** |

| Index | ssp370 | ssp126 | ssp585 |
| --- | --- | --- | --- |
| TXx | 0.283 | −0.020 | 0.362 |
| TNn | 0.186 | −0.030 | 0.269 |
| SU | 0.301 | −0.019 | 0.378 |
| TR | 0.380 | 0.019 | 0.449 |
| FD | 0.118 | −0.054 | 0.117 |
| ID | 0.153 | 0.000 | 0.201 |
| WSDI | 0.447 | −0.028 | 0.549 |
| CSDI | −0.009 | −0.028 | −0.017 |
| GSL | 0.593 | 0.528 | 0.589 |
| Rx5day | −0.015 | −0.018 | −0.018 |
| CDD | −0.013 | −0.016 | −0.019 |
| CWD | −0.018 | −0.015 | −0.021 |
| R95p | −0.006 | −0.022 | −0.009 |
| R10mm | −0.007 | −0.020 | −0.010 |
| SDII | −0.023 | −0.023 | −0.032 |

Full-resolution scores are lower than the lite ones (0.169), most likely because weather at a single full-resolution cell is noisier than a 16×16 block average, which leaves less predictable trend per cell. The raw log is `logs/loso_full_v1_100.log`. Every precipitation index is still slightly negative in every fold, so a small bias remains there. The ssp126 temperature indices are all near or below zero, apart from GSL, which suggests the warming curve or the per-cell regression is still a little off for weak warming. SSP2-4.5 lies between ssp126 and ssp370.

## Emulator v2 (18 October 2026, week 3)

Experiments ran on every third land cell with `scripts/exp_draws.py`. That script fits once per fold and scores several draw schemes, so it needs about 5 minutes for the ssp126 and ssp370 folds together. The logs are `logs/exp_*.log`, and the numbers below are the mean of those two folds with 50 realizations unless a row says otherwise.

| Change | Two-fold mean | Kept |
| --- | --- | --- |
| v1 (uniform draws) | 0.0825 | |
| Analog draws: residual years weighted by closeness of their warming level, bandwidth 0.1 / 0.25 / 0.5 / 0.75 / 1.0 / 1.5 K | 0.0707 / 0.0857 / 0.0896 / **0.0909** / 0.0879 / 0.0862 | 0.75 K |
| SSP offset in the warming model, fitted from 1950 | **0.0964** | yes |
| Plus a per-cell SSP offset | 0.0936 | no |
| Plus G² terms / 3 SO2-map PCs / both | 0.0928 / 0.0905 / 0.0906 | no |
| Systematic resampling of the draws | **0.1000** | yes |
| Drop the global SO2 term from the forced mean | **0.1027** | yes |
| Smoothed actual GMT for training years (11 / 21 years) | 0.1019 / 0.1021 | no |
| Shrink the precipitation forced change (λ 0 / 0.5) | 0.1025 / 0.1028 | no |
| Shrink the temperature forced change (λ 0.5) | 0.0951 | no |
| Best setup with 200 realizations | 0.1083 | |

What we learned:

1. Variability and tails change with warming. Drawing residual weather from years at a similar warming level (analog draws) fixes much of the index bias, FD in particular. A narrow bandwidth leaves too few distinct source years and hurts.
2. The warming curve still mattered most for weak warming. All three SSP runs start 0.1–0.2 K warmer than the forcings predict, likely because the historical run contains volcanic cooling that the forcings do not include. An SSP offset term fixes that. With it, held-out GMT error falls from 0.113 K to 0.087 K, and ssp126 improves without hurting ssp370.
3. Extra regressors overfit with only three scenarios. G², aerosol PCs, a per-cell offset and even the global SO2 term all made things worse.
4. Precipitation needs realizations, not a different trend. Shrinking the precipitation trend did nothing. Going from 50 to 200 realizations moved every precipitation index up by about 0.005.
5. The shared starting state of the SSP runs gives correlated anomalies only in 2015, so it is not worth modelling.
6. Even a perfect forced prediction scores about −0.006 per index, because the truth's own 86-year mean is noisy.

Full-resolution LOSO with 200 realizations (`logs/loso_full_v2_200.log`), using `emulator_full.make_v2`:

| Run | ssp370 | ssp126 | ssp585 | Mean |
| --- | --- | --- | --- | --- |
| v1 full res, 100 realizations | 0.158 | 0.017 | 0.186 | 0.120 |
| v2 full res, 200 realizations | **0.176** | **0.039** | **0.214** | **0.143** |

Every fold improved, including ssp585, which was never used for tuning.

## v2 sweep (18 October 2026)

All rows are on the same two folds, a third of the cells, and 50 systematic realizations with the v2 settings, unless noted. The base score is 0.1027. The logs are `logs/queue_week3.log`, `logs/exp_oracle_g.log` and `logs/exp_deanom.log`.

| Change | Two-fold mean |
| --- | --- |
| Bandwidth 0.5 / 0.75 / 1.0 K | 0.1029 / 0.1027 / 0.1010 |
| Analog draws also matched on global SO2 (bandwidth 1 / 0.5 / 0.25 SD) | 0.1019 / 0.0964 / 0.0814 |
| 2 / 4 seasonal harmonics | 0.1025 / 0.1029 |
| Warming time constants 15/200 / 8/200 years | 0.1027 / 0.1019 |
| 200 / 1,000 realizations | 0.1083 / 0.1093 |
| Oracle: the true smoothed GMT of the held-out run as the warming curve (diagnostic only) | 0.1064 |
| Remove 0.5 / 1 of each source year's annual-mean residual | 0.0956 / 0.0779 |

Findings:

1. v2 sits on a plateau. No knob moved the score by more than 0.002.
2. A perfect warming curve is worth only 0.004, so the warming model is no longer the bottleneck. TNn on ssp126 stays negative even with the true curve, which means its error is in the local response.
3. Going from 200 to 1,000 realizations adds 0.001, so the realization noise is nearly gone.
4. Matching analogs on aerosol level hurts because it removes too many good source years. Removing source-year anomalies hurts precipitation badly, because the wet-year and dry-year variance matters.
5. Two checks found nothing to exploit. The SSP runs share no year-to-year GMT signal (correlations −0.14 to 0.00), so there is no common solar or volcanic term. Cells where an index is constant apart from the 364-day year 2100 already score 0.58–0.77, because v2 reproduces that year exactly.
6. The worst regions are West Antarctica, southern South America, Greenland, northern Europe, and northwestern and western North America. Removing per-cell bias would still add about 0.017 on ssp370. About 0.006 of that is unavoidable noise in the truth's own mean. Most of the rest is probably sampling noise of the finite pool of analog years.

## Emulator v3: quantile-shift mapping (18 October 2026)

v3 is v2 plus a per-cell, per-month quantile-shift model for the temperature residuals (`fast_indices.fit_quantile_shift` and `emulate_block_q`). For each cell, month and temperature variable, 17 residual quantiles (0.5% to 99.5%) are fitted as linear functions of the warming level. The pool years are split into 6 warming bins for the fit. Each source day is mapped from its own year's quantile curve to the target year's curve. Precipitation is unchanged. With zero slopes the kernel reproduces v2 exactly, and it runs 1.4 times slower than v2's kernel.

| Two-fold subsample, 50 realizations | Mean |
| --- | --- |
| v2, bandwidth 0.75 K | 0.1027 |
| v3, bandwidth 0.5 / 0.75 / 1.5 K / uniform | 0.1036 / **0.1044** / 0.1008 / 0.0996 |

Wider bandwidths do not pay off even with the mapping, mainly because precipitation needs close analogs. Mapping wet-day precipitation intensity the same way (log ratios, option `qmap_pr`) gave 0.1046 against 0.1044. That is within noise, and it slows the fit, so v3 leaves precipitation alone (`logs/exp_qmap_pr.log`).

A candidate v4 tried to make the fitted distribution model strong enough to allow wider draws. It used quadratic-in-warming quantile curves fitted on 8 warming bins (`q_deg=2 q_bins=8`, `logs/exp_v4.log`). It scored 0.1035 at 0.75 K, 0.1028 at 1.0 K and 0.1004 at 1.5 K, all below v3's 0.1044. Linear curves on 8 bins match v3 (0.1044). The extra curvature fits noise, and close analogs remain necessary, so this v4 candidate is dropped.

A candidate v5 smoothed the warming slopes of v3's quantile fits over neighbouring land cells (`src/spatial.py`, Gaussian σ of 1.5 or 3 grid cells, option `q_smooth`). The all-cell fits are cached per fold in `cache/qfit_*.npz`. It scored 0.1043 (σ 1.5) and 0.1041 (σ 3) at 0.75 K, and 0.1035 and 0.1032 at 1.0 K, against v3's 0.1044 (`logs/exp_v5.log`). It is also dropped. The per-cell quantile slopes are not noisy enough for smoothing to help, which suggests the remaining per-cell error comes from the weather of the particular analog years rather than from the fitted curves.

| Full-res LOSO, 200 realizations | ssp370 | ssp126 | ssp585 | Mean |
| --- | --- | --- | --- | --- |
| v2 | 0.1760 | 0.0390 | 0.2144 | 0.1431 |
| v3 | **0.1776** | **0.0402** | **0.2157** | **0.1445** |

The gain is small but present in every fold, mostly in FD (+0.014 on ssp370, +0.011 on ssp126) and ID. The log is `logs/loso_full_v3_200.log`. `submissions/v3_full_r1000.parquet` is the SSP2-4.5 file from v3.

## Overnight options (19 October 2026)

Each option was scored against v3 on the same folds with 50 realizations. Option 1 needs neighbouring cells, so it ran on all cells; the others ran on every third cell. `TRACKER.md` has the timeline.

| Option | Result | Against v3 |
| --- | --- | --- |
| 1. Borrow weather from neighbouring cells, offset radius 1 / 2 / 3 cells (`scripts/exp_nb.py`, `logs/exp_nb.log`) | 0.0963 / 0.0887 / 0.0756 | 0.1036 on all cells |
| 2. Block bootstrap, 12 / 4 blocks a year (`logs/exp_blocks.log`) | 0.1022 / 0.1040 | 0.1044 |
| 3. Day shifts of up to 5 / 15 days (`logs/exp_shifts.log`) | 0.1022 / 0.1000 | 0.1044 |
| 4. Extra 0.1% and 99.9% quantiles in the quantile-shift fit (`logs/exp_tails.log`) | 0.1044 | 0.1044 |

None of them helped. A neighbour's precipitation ratios do not transfer to another cell, and every way of breaking up a source year (blocks, shifts) costs more seasonal realism than it buys in extra samples. The pool of real analog years used whole, as in v3, is the best weather source found so far.

## Kaggle submissions

| Date | Ref | File | Local LOSO mean | Public |
| --- | --- | --- | --- | --- |
| 17 Oct 2026 | 57311770 | `submissions/v1_lite_r100.parquet` | 0.169 (lite) | **−0.451** |
| 18 Oct 2026 | 57349810 | `submissions/v1_full_r100.parquet` | 0.120 (full res) | **0.0731** |
| 18 Oct 2026 | 57354447 | `submissions/v2_full_r1000.parquet` | 0.143 (full res, 200 realizations) | **0.0959** |
| 19 Oct 2026 | 57378268 | `submissions/v3_full_r1000.parquet` | 0.1445 (full res, 200 realizations) | **0.0982** |
| 20 Oct 2026 | 57425284 | `submissions/v3fs_full_r1000.parquet` | 0.1430 (full res, 200 realizations) | 0.0936 |

The public score is far below the local one, and almost the same as the official baselines. The likely cause is the lite grid itself. Each lite cell is the average over a 16×16 block of full cells, and the truth is scored on every full cell. Inside one block, mountains and coasts make the real index values differ by many degrees or days from the block average. That gap is a fixed bias in every cell. The truth only varies by about a degree or a few days from year to year, so the bias pushes R² far below zero. Lite predictions cannot score well on the leaderboard, no matter how good the method is. The leaderboard leaders must be using full-resolution data, and so must we. The submission limit appears to be 2 per day (Kaggle reported 1 remaining after this one).

The full-resolution v1 submission scored 0.0731, which ranked 18th of about 72 teams on 18 October (top 0.125). This confirms that full resolution was the problem with the lite submission. The public score sits below the LOSO mean of 0.120 but well above the ssp126 fold (0.017), which fits SSP2-4.5 being a weak-warming scenario between ssp126 and ssp370. Gains for weak warming (the ssp126 fold) should therefore matter most on the leaderboard.

The v2 submission (1,000 realizations) scored 0.0959, ranking 8th on 18 October, where 0.0998 was 7th and 0.125 was 1st. The public gain over v1 (+0.023) matches the LOSO gain (+0.023), so LOSO on full-resolution land cells tracks the leaderboard well.

## What we learned

1. Realization count matters. Leftover noise in the mean costs about 1/N in R² for every index. Going from 10 to 50 realizations lifted ssp370 from 0.189 to 0.221, and the final file uses 100.
2. The warming curve is the biggest risk. The first warming model chose its time constants by in-sample fit, and it overshot ssp126 warming by about 0.6 K in 2100. That bias alone made ssp126 negative. Selecting the model by held-out GMT error (lagged aerosols, taus 15 and 100 years) brought held-out GMT error down from 0.21 K to 0.11 K and moved ssp126 from −0.036 to +0.036.
3. Temperature indices carry the score. SU, TR, WSDI, GSL and TXx reach 0.4 to 0.7 on ssp370. CSDI stays at about 0.
4. Precipitation indices sit between −0.04 and +0.01. That is consistent with no forced signal plus leftover noise and a small bias. They are not catastrophic like the official baselines, which reach −900 on CDD.
5. Scaling the residual spread with warming made no difference, so it is off.

## Next steps

1. Move to full resolution. This is where the real score is, and it needs either a 171 GB download or Kaggle notebooks using the mirrored dataset `dtdoww/climx-full-resolution-data`.
2. Use more realizations, and check how far the precipitation indices recover toward 0.
3. Use local aerosol predictors in place of the global SO2 series.
4. Add precipitation changes in wet-day frequency and intensity, and keep them only if LOSO improves.
5. Look at CSDI and TNn, the weakest temperature indices.

## Last-stand ideas (19–20 October 2026)

The five open ideas from `HANDOFF.md` were scored against v3 on the two-fold, every-third-cell subsample with 50 realizations, where v3 scores 0.1044 (reproduced in the same queue). `TRACKER.md` has the timeline, and the logs are `logs/last_*.log`.

| Idea | Run | Two-fold mean | ssp126 / ssp370 |
| --- | --- | --- | --- |
| v3 baseline | | 0.1044 | 0.0352 / 0.1736 |
| 1. Fast versus slow warming | `fs`: the WarmingModel's fast terms (tau 15) and the rest as two forced-mean regressors (`extra=noA+fs`) | **0.1052** | 0.0354 / 0.1750 |
| | `lag30`: extra regressor G minus its 30-year exponential lag (`extra=noA+lag30`) | 0.0847 | −0.0029 / 0.1723 |
| 2. Analog matching on warming rate | rate bandwidth 2 / 1 / 0.5 SD of the pool's dG/dt (`0.75sr2` etc.) | 0.1043 / 0.1038 / 0.1000 | 0.0346 / 0.1739 at 2 SD |
| 3. Fold weights aimed at SSP2-4.5 | `scripts/reweight_logs.py` over every past log | no change | |
| 4. Wet-day frequency | all-day pr ratios mapped through quantile-shift curves (`pr_mode=2`) | 0.1003 | 0.0315 / 0.1691 |
| 5. Weather generator for temperature | `wg=1`: Gaussian copula VAR(1) per cell and month, empirical marginals | 0.0876 | 0.0190 / 0.1562 |
| | `wg=2`: real low-frequency part (31 / 11-day running mean) plus synthetic VAR(1) high-frequency part | 0.0946 / 0.0967 | 0.0269 / 0.1664 at 11 days |

`fs` was the only candidate, so it ran a full-res LOSO with 200 realizations (`logs/loso_full_v3fs_200.log`):

| Full-res LOSO, 200 realizations | ssp370 | ssp126 | ssp585 | Mean | 0.6 × ssp126 + 0.4 × ssp370 |
| --- | --- | --- | --- | --- | --- |
| v3 | 0.1776 | 0.0402 | **0.2157** | **0.1445** | 0.0952 |
| v3 + fs | **0.1788** | **0.0404** | 0.2098 | 0.1430 | **0.0958** |

What we learned:

1. The fast/slow split helps a little on the folds that bracket SSP2-4.5 and loses 0.006 on ssp585, most in TR (−0.027) and SU (−0.014), then WSDI and ID. Its fitted slow GHG term is negative (fast 0.71, slow −0.28 K per W m⁻²), so the split is not cleanly physical, and it extrapolates badly to the strongest warming. It is not a clear win over v3.
2. The 30-year lag version shows what goes wrong with a pattern-effect regressor. On ssp126 the model meets high warming with a small disequilibrium, a combination absent from training, and every index falls, precipitation included.
3. Rate matching removes good source years in the same way SO2 matching did. ssp126, the stabilising run it was meant to help, lost the most.
4. The precipitation frequency indices (CDD, CWD, R10mm) did not move under frequency mapping, while the intensity indices lost about 0.02. Wet-day frequency carries no usable signal, and a linear-in-G map of the heavy wet tail adds bias.
5. Synthetic daily temperature weather loses to real analog years, even when only the part above about 11 days is synthetic. TXx suffers most (ssp370 0.192 for the pure generator against 0.306), then FD, ID and CSDI. A VAR(1) does not reproduce the persistence and the shape of annual extremes. The kernel (`fast_indices._emulate_block_x`, `wg=3` passes real weather through and reproduces v3 exactly) is kept in case it is useful later.
6. Idea 3: the public scores of v1, v2 and v3 match 0.58–0.60 × ssp126 + 0.40–0.42 × ssp370 of their full-res LOSO folds. Under weights of 0.6 or 0.7 on ssp126, every v3 setting chosen so far still ranks first.

The `fs` file was submitted on 20 October (ref 57425284) and scored **0.0936** public against v3's 0.0982. That is a loss of 0.0046, far more than the +0.0006 that the 0.6 / 0.4 fold weights predicted. On the public board SSP2-4.5 behaved more like the ssp585 fold, where `fs` lost 0.006. Extra warming regressors have now failed on held-out data every time, and v3 stays the final model.
