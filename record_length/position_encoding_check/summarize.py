import pandas as pd,numpy as np,glob,sys
d=pd.concat(map(pd.read_csv,sorted(glob.glob(sys.argv[1]+'/A_*.csv'))))
def f(g):
    s=((g.obs-g.obs.mean())**2).sum(); e=((g.obs-g.pred)**2).sum(); c=((g.obs-g.clim)**2).sum()
    return pd.Series(dict(R2=1-e/s,MAE=(g.obs-g.pred).abs().mean(),MSESS=1-e/c))
m=d.groupby(['model','region','seed'],sort=False).apply(f,include_groups=False).reset_index()
s=m.groupby(['model','seed'],sort=False)[['R2','MAE','MSESS']].mean().groupby('model',sort=False)
t=pd.concat([s.mean().add_suffix('_mean'),s.std().add_suffix('_sd')],axis=1); t['runs_neg_R2']=m[m.R2<0].groupby('model').size(); t=t.fillna({'runs_neg_R2':0})
print(t.round(3).to_string()); print(m.pivot_table(index='model',columns='region',values='R2',sort=False).round(3)); t.round(4).to_csv(sys.argv[1]+'/A_summary.csv')
