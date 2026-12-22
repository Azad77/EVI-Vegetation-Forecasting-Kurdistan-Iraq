"""Confidence intervals and paired error comparisons used in the manuscript (quarter-block bootstrap, 3000 draws; seed-mean squared errors pooled over governorates).
Usage: bootstrap.py RAW_DIR OUT_DIR"""
import pandas as pd,numpy as np,glob,sys
D=sys.argv[1]; k=['mode','model','years']
d=pd.concat(pd.read_csv(f,parse_dates=['date']) for f in glob.glob(D+'/L_*_20??.csv')); d['e']=(d.obs-d.pred)**2; d['ec']=(d.obs-d.clim)**2
w=d.groupby(k+['region','date'])[['e','ec']].mean().groupby(k+['date']).mean().reset_index(); w['q']=w.date.dt.to_period('Q'); rng=np.random.default_rng(1); out=[]
for per,x in (('2021-2024',w[w.date<'2025']),('2025-2026',w[w.date>='2025'])):
    qs=x.q.unique(); B=rng.integers(0,len(qs),(3000,len(qs))); Q={a:g.groupby('q')[['e','ec']].sum().reindex(qs).values for a,g in x.groupby(k)}
    def cmp(name,a,b,col=0):
        z=1-Q[a][B,0].sum(1)/Q[b][B,col].sum(1); lo,hi=np.quantile(z,[.025,.975]); out.append(dict(period=per,what=name,est=round(1-Q[a][:,0].sum()/Q[b][:,col].sum(),3),lo=round(lo,3),hi=round(hi,3)))
    for a in Q: cmp('skill '+' '.join(map(str,a)),a,a,1)
    for mo in ('gov','cells'):
        for m in ('transformer','cnnlstmgru','rf','ridge'):
            for a,b in ((10,5),(20,5),(20,10)): cmp(f'{mo} {m} {a}y vs {b}y',(mo,m,a),(mo,m,b))
        for y in (5,10,20):
            for m in ('transformer','cnnlstmgru'):
                for r in ('rf','ridge'): cmp(f'{mo} {y}y {m} vs {r}',(mo,m,y),(mo,r,y))
    for m in ('transformer','cnnlstmgru','rf','ridge'):
        for y in (5,20): cmp(f'{m} {y}y cells vs gov',('cells',m,y),('gov',m,y))
o=pd.DataFrame(out); o.to_csv(sys.argv[2]+'/bootstrap_manuscript.csv',index=False); print(o.to_string())
