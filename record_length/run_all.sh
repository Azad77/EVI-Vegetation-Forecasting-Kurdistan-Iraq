#!/usr/bin/env bash
# Re-runs the record-length study from the monthly data (CPU, several hours). Run from the repository root.
# New outputs go to record_length/results_rerun/, so the published results are not overwritten.
set -euo pipefail
S=record_length/src; D=record_length/data/modis_evi_climate_2000_2026.csv; O=record_length/results_rerun
mkdir -p $O/raw $O/summary $O/figures $O/ablation/nopos $O/ablation/noclimate
for mode in gov cells; do
  updates=500; [ $mode = cells ] && updates=2000
  for model in transformer cnnlstmgru rf ridge; do
    python $S/record_length.py $mode $model dev $O/raw $D
    for fold in 2021 2022 2023 2024 2025; do python $S/record_length.py $mode $model $fold $O/raw $D $updates; done
  done
done
for variant in nopos noclimate; do
  for fold in 2021 2022 2023 2024 2025; do VARIANT=$variant python $S/record_length.py gov transformer $fold $O/ablation/$variant $D 500; done
done
python $S/summarize.py $O/raw $O/summary
python $S/bootstrap.py $O/raw $O/summary
python $S/s2_agreement.py $D data/evi_climate_kurdistan_2016_2024.csv $O/summary/tableS1_modis_vs_sentinel2.csv
python $S/fig3_record_length.py $O/summary $O/figures/Fig3_record_length.png
