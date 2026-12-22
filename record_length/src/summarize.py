"""Summary of the final folds. Usage: summarize.py RAW_DIR OUT_DIR. skill = 1 - MSE/MSE(climatology of the same training years); skill_ref uses the 20-year climatology for all."""
import pandas as pd,numpy as np,glob,sys
D=sys.argv[1]; d=pd.concat(pd.read_csv(f,parse_dates=['date']) for f in glob.glob(D+'/L_*_20??.csv')); d=d[d.date>='2021-01-01']
ref=d[d.years==20].groupby(['region','date']).clim.first().rename('ref'); d=d.join(ref,on=['region','date']); d['period']=np.where(d.date<'2025','2021-2024','2025-2026')
for c in('pred','clim','ref'): d['e_'+c]=(d.obs-d[c])**2
k=['mode','model','years']
def tab(x):
    g=x.groupby(k+['region','seed']); s=g[['e_pred','e_clim','e_ref']].sum(); r=pd.DataFrame(dict(skill=1-s.e_pred/s.e_clim,skill_ref=1-s.e_pred/s.e_ref,R2=1-s.e_pred/g.obs.apply(lambda o:((o-o.mean())**2).sum()),clim_R2=1-s.e_clim/g.obs.apply(lambda o:((o-o.mean())**2).sum())))
    return r.groupby(k).mean()
pd.set_option('display.width',200)
for p,x in list(d.groupby('period'))+[('all',d)]:
    t=tab(x); print('==',p); print(t.unstack('years').round(2).to_string()); t.round(4).to_csv(f'{sys.argv[2]}/summary_{p}.csv')
# bootstrap by quarter on seed-mean squared error (all regions together)
w=d.groupby(k+['region','date'])[['e_pred','e_clim','e_ref']].mean().groupby(k+['date']).mean().reset_index(); w['q']=w.date.dt.to_period('Q'); rng=np.random.default_rng(1)
for p,x in list(w.groupby(w.date<'2025')):
    print('== CI', '2021-2024' if p else '2025-2026'); qs=x.q.unique(); B=rng.integers(0,len(qs),(3000,len(qs))); Q={}
    for key,g in x.groupby(k): Q[key]=g.groupby('q')[['e_pred','e_clim']].sum().reindex(qs).values
    for key,v in Q.items():
        b=1-v[B,0].sum(1)/v[B,1].sum(1); print(*key,round(1-v[:,0].sum()/v[:,1].sum(),2),np.quantile(b,[.025,.975]).round(2))
    for mo in {a[0:2] for a in Q}:
        a,c=Q.get((*mo,20)),Q.get((*mo,5))
        if a is not None and c is not None: b=1-a[B,0].sum(1)/c[B,0].sum(1); print(' 20 vs 5 yr error reduction',*mo,round(1-a[:,0].sum()/c[:,0].sum(),2),np.quantile(b,[.025,.975]).round(2))
