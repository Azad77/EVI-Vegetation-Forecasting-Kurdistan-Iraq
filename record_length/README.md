# How long a satellite record does deep learning need?

One-month-ahead EVI forecasts for the Kurdistan Region of Iraq, trained on the most recent 5, 10, 15, 20 or 24 years of
monthly MODIS EVI (MOD13A3 v6.1) and ERA5-Land climate.

## Main result

Skill is 1 − MSE / MSE of the seasonal average of the same training years (0 = no better than the seasonal average).
Means over four governorates and all seeds, models trained on one governorate:

| Test period | Model | 5 years | 10 years | 15 years | 20 years | 24 years |
|---|---|---|---|---|---|---|
| 2021–2024 | Transformer | 0.56 | 0.73 | 0.74 | 0.75 | – |
| | CNN-BiLSTM-GRU | 0.53 | 0.71 | 0.67 | 0.77 | – |
| | Random forest | −0.50 | 0.17 | 0.37 | 0.51 | – |
| | Ridge regression | −0.14 | 0.30 | 0.38 | 0.45 | – |
| 2025–2026 | Transformer | 0.26 | 0.47 | 0.48 | 0.52 | 0.54 |
| | CNN-BiLSTM-GRU | 0.30 | 0.32 | 0.62 | 0.63 | 0.61 |
| | Random forest | −0.38 | 0.13 | 0.21 | 0.27 | 0.28 |
| | Ridge regression | −0.91 | 0.14 | 0.18 | 0.25 | 0.40 |

About ten years gives most of the benefit. The 2025–2026 test has only 23 months, so its confidence intervals are wide
(`results/summary/bootstrap_manuscript.csv`).

## Protocol

- Input: the 24 previous months of EVI, precipitation, temperature, and sine and cosine of the month. Target: EVI of the next month.
- Test: rolling origin for 2021–2024 (trained up to the previous December), then January 2025 to November 2026 (trained up to December 2024).
- Scalers and climatology use the training years only.
- All record lengths get the same number of weight updates. This number was chosen on 2018–2020 only: 500 for one governorate, 2000 for the 74 grid cells.
- Seeds: 5 (networks, one governorate), 3 (networks on grid cells, and random forest).

## Files

| Path | Content |
|---|---|
| `data/modis_evi_climate_2000_2026.csv` | monthly data of 4 governorates and 74 grid cells of 0.25° (`cLON_LAT` = cell centre). `evi_median` MODIS EVI, `valid_pixels` number of 1 km pixels, `era_*` ERA5-Land, `chirps_mm` CHIRPS, `tc_*` TerraClimate (to 2024). Only EVI and `era_*` are used by the models |
| `src/export_gee.py` | Google Earth Engine export (set your own project ID) |
| `src/record_length.py` | the main experiment: all models, record lengths and ablations |
| `src/summarize.py`, `src/bootstrap.py` | tables and confidence intervals |
| `src/s2_agreement.py` | comparison of MODIS with Sentinel-2 |
| `src/fig3_record_length.py`, `src/fig1_2_4.py` | figures |
| `results/raw/` | every forecast. `gov` = trained on one governorate, `cells` = on 74 grid cells. `dev` = 2018–2020; `2025` = January 2025 to November 2026 |
| `results/ablation/` | Transformer without position encoding (`nopos`) or without climate inputs (`noclimate`) |
| `position_encoding_check/` | the earlier Sentinel-2 test, with and without position encoding |

## Re-running (from the repository root)

```bash
pip install -r record_length/requirements.txt
python record_length/src/summarize.py record_length/results/raw record_length/results/summary   # tables from the stored forecasts (seconds)
python record_length/src/bootstrap.py record_length/results/raw record_length/results/summary
bash record_length/run_all.sh        # everything (CPU, several hours); writes to record_length/results_rerun/
```

Figures 1, 2 and 4:

```bash
python record_length/src/fig1_2_4.py record_length/data/modis_evi_climate_2000_2026.csv record_length/results/raw shapefiles record_length/figures/base_map.png record_length/figures
```

Position-encoding check (needs TensorFlow):

```bash
export EVI_CSV=data/evi_climate_kurdistan_2016_2024.csv
python record_length/position_encoding_check/exp_transformer.py Erbil OUT_DIR   # repeat for Duhok, Sulaymaniyah, Halabja
python record_length/position_encoding_check/summarize.py OUT_DIR
```

Networks were trained with JAX on a CPU. On the same machine, the four runs that were repeated gave identical forecasts; other hardware or library
versions may give slightly different values.
