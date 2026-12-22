"""Experiment A: why the Transformer had negative R2. Original split (test Aug 2023-Dec 2024), 100 epochs, 5 seeds."""
import sys; from exp_common import *; from functools import partial
r,out=sys.argv[1:3]; T0=pd.Timestamp('2023-08-01'); p=prep(load()[r],T0); te=p['dates']>=T0; rows=[]
V={'Transformer (published)':{}, 'Transformer +PE':dict(pe=True),'Transformer +PE +last-token':dict(pe=True,last=True),
   'CNN-Transformer (published)':dict(cnn=True),'CNN-Transformer +PE':dict(cnn=True,pe=True),'CNN-Transformer +PE +last-token':dict(cnn=True,pe=True,last=True)}
for n,k in V.items():
    for s in range(5):
        q=fit_predict(partial(transformer,**k),p['X'][~te],p['y'][~te],p['X'][te],s)*p['sd']+p['mu']
        rows+= [dict(model=n,region=r,seed=s,date=d,obs=o,pred=a,clim=c) for d,o,a,c in zip(p['dates'][te],p['obs'][te],q,p['clim'][te])]
pd.DataFrame(rows).to_csv(f'{out}/A_{r}.csv',index=False); print('done',r)
