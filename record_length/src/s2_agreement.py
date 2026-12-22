"""Table S1: agreement of monthly governorate EVI from MODIS and Sentinel-2, 2016-2024. Usage: s2_agreement.py MODIS_CSV S2_CSV OUT_CSV"""
import sys
import pandas as pd

modis = pd.read_csv(sys.argv[1], parse_dates=['date'])
s2 = pd.read_csv(sys.argv[2])
s2['date'] = pd.to_datetime(s2['date'], format='mixed').dt.to_period('M').dt.to_timestamp()
both = s2.merge(modis, left_on=['region', 'date'], right_on=['unit', 'date'], suffixes=('_s2', '_modis')).dropna(subset=['evi_median_s2', 'evi_median_modis'])
rows = []
for region, g in both.groupby('region'):
    a, b = g.evi_median_modis, g.evi_median_s2
    month = g.date.dt.month
    anomaly_r = (a - a.groupby(month).transform('mean')).corr(b - b.groupby(month).transform('mean'))
    rows.append(dict(region=region, months=len(g), r=a.corr(b), r_anomaly=anomaly_r, mean_difference=(a - b).mean(), rmse=((a - b) ** 2).mean() ** 0.5))
table = pd.DataFrame(rows).round(3)
table.to_csv(sys.argv[3], index=False)
print(table)
