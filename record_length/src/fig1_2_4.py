"""Manuscript figures 1 (study area + grid cells), 2 (MODIS EVI series and anomalies), 4 (forecasts against observations).
Usage: fig_manuscript.py DATA_CSV RESULTS_DIR SHAPEFILE_DIR OLD_FIG1_PNG OUT_DIR"""
import sys,glob,numpy as np,pandas as pd,geopandas as gpd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from shapely.geometry import box
csv,res,shp,old,out=sys.argv[1:6]
G=['Duhok','Erbil','Sulaymaniyah','Halabja']; F=dict(Erbil='Erbil',Duhok='Duhok',Sulaymaniyah='Sulaimaniyah',Halabja='Halabja')
plt.rcParams.update({'font.size':8.5,'font.family':'DejaVu Sans','axes.edgecolor':'#999','axes.spines.top':False,'axes.spines.right':False})
m=pd.read_csv(csv,parse_dates=['date']); m=m[m.date>='2000-02-01']
# Fig 1: grid cells drawn over the study-area map (map frame: 42.5E at x=455.5, 46.5E at x=2582.5; 37.5N at y=40, 34.5N at y=2009 px)
im=plt.imread(old); h,w=im.shape[:2]; fx=lambda lon:455.5+(lon-42.5)*(2582.5-455.5)/4; fy=lambda lat:40+(37.5-lat)*(2009-40)/3
reg=gpd.GeoSeries([gpd.read_file(f'{shp}/{f}_Province.shp').to_crs(4326).union_all() for f in F.values()]).union_all()
f=plt.figure(figsize=(6,6*h/w)); a=f.add_axes([0,0,1,1]); a.imshow(im); a.axis('off'); n=0
for u in m.unit.unique():
    if u in G: continue
    x,y=map(float,u[1:].split('_')); c=box(x-.125,y-.125,x+.125,y+.125).intersection(reg); n+=1
    for p in getattr(c,'geoms',[c]): xs,ys=np.array(p.exterior.coords).T[:2]; a.plot(fx(xs),fy(ys),color='#333',lw=.7)
a.set_xlim(0,w); a.set_ylim(h,0); f.savefig(f'{out}/Fig1_study_area.png',dpi=400); print(n,'cells')
# Fig 2
f,ax=plt.subplots(4,2,figsize=(7.2,7),sharex=True,sharey='col',gridspec_kw=dict(width_ratios=[1.25,1]))
for i,g in enumerate(G):
    d=m[m.unit==g].set_index('date').evi_median; an=d-d.groupby(d.index.month).transform('mean'); yr=an.rolling(12,center=True).mean()
    ax[i,0].plot(d.index,d,color='#2f7d4f',lw=1); ax[i,0].set_ylabel('EVI')
    ax[i,1].bar(an.index,an,width=31,color=np.where(an>0,'#2a78b5','#c8553d')); ax[i,1].plot(yr.index,yr,color='#222',lw=1.4); ax[i,1].set_ylabel('EVI anomaly')
    for j in (0,1):
        a=ax[i,j]; a.grid(axis='y',color='#e8e8e8',lw=.6); a.set_axisbelow(True); a.axvspan(pd.Timestamp('2021-01-01'),pd.Timestamp('2025-01-01'),color='#f0d9a8',alpha=.45,lw=0,zorder=0); a.axvspan(pd.Timestamp('2025-01-01'),pd.Timestamp('2026-12-01'),color='#cfc4e6',alpha=.6,lw=0,zorder=0)
        a.set_title(f"({'abcdefgh'[2*i+j]}) {g}",loc='left',fontsize=9)
f.tight_layout(); f.savefig(f'{out}/Fig2_series.png',dpi=400)
# Fig 4
r=pd.concat(pd.read_csv(p,parse_dates=['date']) for p in glob.glob(res+'/L_gov_*_20??.csv')); r=r[r.years==20]
f,ax=plt.subplots(4,1,figsize=(7.2,7.6),sharex=True)
for i,g in enumerate(G):
    a=ax[i]; q=r[r.region==g]; o=q.groupby('date')[['obs','clim']].first(); a.plot(o.index,o.obs,color='#111',lw=1.8,label='Observed',zorder=5); a.plot(o.index,o.clim,color='#999',lw=1.2,ls='--',label='Climatology (20 years)')
    for k,n,c in (('transformer','Transformer','#257de0'),('cnnlstmgru','CNN-BiLSTM-GRU','#f47230')):
        s=q[q.model==k].groupby('date').pred.agg(['mean','min','max']); a.fill_between(s.index,s['min'],s['max'],color=c,alpha=.18,lw=0); a.plot(s.index,s['mean'],color=c,lw=1.4,label=n)
    a.axvline(pd.Timestamp('2024-12-16'),color='#777',lw=.8,ls=':'); a.set_ylabel('EVI'); a.grid(axis='y',color='#e8e8e8',lw=.6); a.set_title(f"({'abcd'[i]}) {g}",loc='left',fontsize=9)
h_,l=ax[0].get_legend_handles_labels(); f.legend(h_,l,ncol=4,loc='upper center',frameon=False); f.tight_layout(rect=(0,0,1,.97)); f.savefig(f'{out}/Fig4_forecasts.png',dpi=400)
