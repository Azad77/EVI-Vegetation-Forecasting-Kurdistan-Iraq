"""How many years of record does deep learning need? One-month-ahead EVI, MODIS 2000-2026 + ERA5-Land.
Usage: record_length.py MODE MODEL FOLD OUT_DIR DATA_CSV [UPDATES]   (UPDATES: networks only, not for dev)
MODE: gov (one model per governorate) | cells (one model on all 74 cells)
FOLD: dev (train <=2017, test 2018-2020; used ONLY to choose the number of updates) or a test year 2021..2024 or 2025 (= Jan 2025-Nov 2026, final test)
All record lengths get the SAME number of weight updates, so differences come from data, not longer training.
The environment variable VARIANT selects an ablation of the Transformer.
Scalers and climatology use the training years of each record length only."""
import os, sys, numpy as np, pandas as pd
VAR=os.environ.get("VARIANT","full")   # full | nopos (no positional encoding, average pooling) | noclimate (EVI + month only)
SEQ=24; G=['Erbil','Duhok','Sulaymaniyah','Halabja']; H=32; BATCH=32; LR=1e-3; DR=0.2
CK=[250,500,1000,2000,4000]
def load(path):
    d=pd.read_csv(path,parse_dates=['date']); d=d[d.date>='2000-02-01']
    A=np.stack([d.pivot(index='date',columns='unit',values=c).values for c in('evi_median','era_precip_mm','era_temp_c')],-1)  # T,U,3
    p=d.pivot(index='date',columns='unit',values='evi_median'); return A.transpose(1,0,2),list(p.columns),p.index
def fold(f): return dict(dev=('2018-01-01','2021-01-01',[5,10,15])).get(f) or ((f'{f}-01-01','2026-12-01',[5,10,15,20,24]) if f=='2025' else (f'{f}-01-01',f'{int(f)+1}-01-01',[5,10,15,20]))
def make(A,dates,u,L,T0,T1):
    """windows for unit u with an L-year training record ending before T0"""
    a=A[u]; i0=dates.get_loc(T0); s=max(0,i0-12*L); m=dates.month.values
    mu,sd=a[s:i0].mean(0),a[s:i0].std(0); z=(a-mu)/sd
    F=np.column_stack([z,np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12)]).astype('float32')
    F[:,1:3]*=(VAR!='noclimate'); clim=np.array([a[s:i0,0][m[s:i0]==k].mean() for k in range(1,13)])
    tr=np.arange(s+SEQ,i0); te=np.arange(i0,dates.searchsorted(pd.Timestamp(T1)))
    W=lambda idx:np.stack([F[t-SEQ:t] for t in idx])
    return dict(Xtr=W(tr),ytr=z[tr,0].astype('float32'),Xte=W(te),te=te,mu=mu[0],sd=sd[0],obs=a[te,0],clim=clim[m[te]-1])
def main():
    mode,model,f,out,path=sys.argv[1:6]; A,units,dates=load(path); T0,T1,Ls=fold(f); gi=[units.index(g) for g in G]; ci=[i for i,u in enumerate(units) if u not in G]; rows=[]
    T0=pd.Timestamp(T0)
    def add(L,seed,upd,g,D,p): rows.extend(dict(mode=mode,model=model,years=L,seed=seed,updates=upd,region=g,date=dates[t],obs=o,pred=q,clim=c) for t,o,q,c in zip(D['te'],D['obs'],p,D['clim']))
    evalD={(L,g):make(A,dates,units.index(g),L,T0,T1) for L in Ls for g in G}
    if model in('ridge','rf'):
        from sklearn.linear_model import RidgeCV; from sklearn.ensemble import RandomForestRegressor
        fl=lambda X:X.reshape(len(X),-1)
        for L in Ls:
            C=[make(A,dates,u,L,T0,T1) for u in ci] if mode=='cells' else None
            for g in G:
                if mode=='cells':
                    if g==G[0]: X=np.concatenate([fl(c['Xtr']) for c in C]); y=np.concatenate([c['ytr'] for c in C]); fits=None
                else: X,y=fl(evalD[L,g]['Xtr']),evalD[L,g]['ytr']; fits=None
                if fits is None or mode=='gov':
                    if not(mode=='cells' and g!=G[0]):
                        fits_=[RidgeCV(np.logspace(-2,5,29)).fit(X,y)] if model=='ridge' else [RandomForestRegressor(200,min_samples_leaf=3,max_features=.33,random_state=s,n_jobs=1,max_samples=min(1.,20000/len(X)) if len(X)>20000 else None).fit(X,y) for s in range(3)]
                D=evalD[L,g]
                for s,m in enumerate(fits_): add(L,s,0,g,D,m.predict(fl(D['Xte']))*D['sd']+D['mu'])
    else: deep(mode,model,f,Ls,A,dates,units,ci,T0,T1,evalD,add)
    pd.DataFrame(rows).to_csv(f'{out}/L_{mode}_{model}_{f}.csv',index=False); print('done',mode,model,f)
def deep(mode,model,f,Ls,A,dates,units,ci,T0,T1,evalD,add):
    import jax, jax.numpy as jnp, optax
    from jax import lax, random as jr
    def dense(k,i,o,g=1.): return dict(w=jr.normal(k,(i,o))*g*np.sqrt(2/(i+o)),b=jnp.zeros(o))
    ap=lambda p,x:x@p['w']+p['b']
    ln=lambda p,x:(x-x.mean(-1,keepdims=True))/jnp.sqrt(x.var(-1,keepdims=True)+1e-5)*p['g']+p['h']
    lnp=lambda d:dict(g=jnp.ones(d),h=jnp.zeros(d))
    def drop(k,x,on): return jnp.where(on,x*jr.bernoulli(k,1-DR,x.shape)/(1-DR),x)
    pos=np.arange(SEQ)[:,None]/10000**(2*(np.arange(H)//2)/H); PE=jnp.array(np.where(np.arange(H)%2==0,np.sin(pos),np.cos(pos)),'float32')
    def init(k):
        ks=jr.split(k,12)
        if model=='transformer': return dict(e=dense(ks[0],5,H),q=dense(ks[1],H,H),k=dense(ks[2],H,H),v=dense(ks[3],H,H),o=dense(ks[4],H,H),n1=lnp(H),n2=lnp(H),f1=dense(ks[5],H,2*H),f2=dense(ks[6],2*H,H),out=dense(ks[7],H,1))
        l=lambda k,i:(lambda d:dict(w=d['w'],b=d['b'].at[H:2*H].set(1.)))(dense(k,i+H,4*H))
        return dict(c=dense(ks[0],15,H),n=lnp(H),fw=l(ks[1],H),bw=l(ks[2],H),gz=dense(ks[3],3*H,2*H),gh=dense(ks[4],3*H,H),out=dense(ks[5],H,1))
    def lstm(p,x,rev):
        def st(c,xt):
            h,s=c; i,fg,o,g=jnp.split(ap(p,jnp.concatenate([xt,h],-1)),4,-1); s=jax.nn.sigmoid(fg)*s+jax.nn.sigmoid(i)*jnp.tanh(g); h=jax.nn.sigmoid(o)*jnp.tanh(s); return (h,s),h
        z=jnp.zeros((x.shape[0],H)); return lax.scan(st,(z,z),x.swapaxes(0,1),reverse=rev)[1].swapaxes(0,1)
    def net(p,x,k,on):
        k1,k2=jr.split(k)
        if model=='transformer':
            x=ap(p['e'],x)+(0. if VAR=="nopos" else PE); hd=lambda n:ap(p[n],x).reshape(*x.shape[:2],4,H//4)
            a=jax.nn.softmax(jnp.einsum('bqhd,bkhd->bhqk',hd('q'),hd('k'))/np.sqrt(H/4),-1); y=ap(p['o'],jnp.einsum('bhqk,bkhd->bqhd',a,hd('v')).reshape(x.shape))
            x=ln(p['n1'],x+drop(k1,y,on)); x=ln(p['n2'],x+drop(k2,ap(p['f2'],jax.nn.relu(ap(p['f1'],x))),on)); return ap(p['out'],x.mean(1) if VAR=='nopos' else x[:,-1])[:,0]
        xp=jnp.pad(x,((0,0),(1,1),(0,0))); x=ln(p['n'],jax.nn.relu(ap(p['c'],jnp.concatenate([xp[:,:-2],xp[:,1:-1],xp[:,2:]],-1))))
        x=drop(k1,jnp.concatenate([lstm(p['fw'],x,False),lstm(p['bw'],x,True)],-1),on)
        def st(h,xt):
            z,r=jnp.split(jax.nn.sigmoid(ap(p['gz'],jnp.concatenate([xt,h],-1))),2,-1); g=jnp.tanh(ap(p['gh'],jnp.concatenate([xt,r*h],-1))); h=(1-z)*h+z*g; return h,None
        h=lax.scan(st,jnp.zeros((x.shape[0],H)),x.swapaxes(0,1))[0]; return ap(p['out'],drop(k2,h,on))[:,0]
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(LR))
    def loss(p,x,y,k): return jnp.mean((net(p,x,k,True)-y)**2)
    def step(X,Y,n,c,k):   # c=(params,opt state); X: N,24,5 ; n = valid rows
        p,o=c; ka,kb=jr.split(k); i=jr.randint(ka,(BATCH,),0,n); g=jax.grad(loss)(p,X[i],Y[i],kb); u,o=opt.update(g,o,p); return optax.apply_updates(p,u),o
    # runs = every (record length, governorate or pooled, seed); trained together
    if mode=='gov': runs=[(L,g) for L in Ls for g in G]; tr=[(evalD[r]['Xtr'],evalD[r]['ytr']) for r in runs]; S=5
    else:
        runs=[(L,None) for L in Ls]; tr=[]; S=3
        for L in Ls: C=[make(A,dates,u,L,T0,T1) for u in ci]; tr.append((np.concatenate([c['Xtr'] for c in C]),np.concatenate([c['ytr'] for c in C])))
    N=max(len(y) for _,y in tr); X=jnp.array(np.stack([np.pad(x,((0,N-len(x)),(0,0),(0,0))) for x,_ in tr])); Y=jnp.array(np.stack([np.pad(y,(0,N-len(y))) for _,y in tr])); n=jnp.array([len(y) for _,y in tr])
    P=jax.vmap(init)(jr.split(jr.PRNGKey(0),S)); st=jax.vmap(lambda p:(p,opt.init(p)))(P); R=len(runs); st=jax.tree.map(lambda a:jnp.broadcast_to(a,(R,)+a.shape),st)
    vs=jax.vmap(jax.vmap(step,(None,None,None,0,0)),(0,0,0,0,0))
    @jax.jit
    def many(st,key,m): return lax.scan(lambda s,k:(vs(X,Y,n,s,jr.split(k,(R,S))),None),st,jr.split(key,m.shape[0]))[0]
    pr=jax.jit(jax.vmap(lambda p,x:net(p,x,jr.PRNGKey(0),False),(0,None))); done=0; stop=CK if f=='dev' else [int(sys.argv[6])]
    for c in stop:
        while done<c: st=many(st,jr.PRNGKey(1000+done),jnp.zeros(250)); done+=250
        for r,(L,g0) in enumerate(runs):
            pp=jax.tree.map(lambda a:a[r],st[0])
            for g in ([g0] if g0 else G):
                D=evalD[L,g]
                for s,q in enumerate(np.array(pr(pp,jnp.array(D['Xte'])))): add(L,s,c,g,D,q*D['sd']+D['mu'])
if __name__=='__main__': main()
