"""Shared code. Data QC and feature construction identical to leakage_free/src/common.py (v2.0.0)."""
import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
CSV=os.environ['EVI_CSV']; REGIONS=['Erbil','Duhok','Sulaymaniyah','Halabja']; SEQ=24; NF=5
def load():
    df=pd.read_csv(CSV); df['date']=pd.to_datetime(df['date'],format='mixed'); out={}
    for r in REGIONS:
        s=df[df.region==r].sort_values('date').set_index('date'); e=s.evi_median.copy()
        e[(s.valid_pixels<50)|(e<-0.1)|(e>0.8)|s.valid_pixels.isna()]=np.nan
        out[r]=pd.DataFrame({'evi':e,'precip':s.precip_mm.interpolate(limit_direction='both'),'temp':s.temp_c.interpolate(limit_direction='both')})
    return out
def prep(d,first_test):
    """All statistics (gap-fill climatology, scalers) use months before first_test only."""
    d=d.copy(); n=len(d); tr=np.asarray(d.index<first_test)
    clim=d.evi[tr].groupby(d.index.month[tr]).mean(); miss=d.evi.isna()
    d.loc[miss,'evi']=[clim.get(m,np.nan) for m in d.index.month[miss]]; d['evi']=d.evi.interpolate(limit_direction='both')
    clim=d.evi[tr].groupby(d.index.month[tr]).mean(); raw=d.evi.values.copy(); st={}
    for c in d.columns: st[c]=(d[c][tr].mean(),d[c][tr].std(ddof=0)); d[c]=(d[c]-st[c][0])/st[c][1]
    m=d.index.month.values
    F=np.column_stack([d.evi,d.precip,d.temp,np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12)])
    X=np.array([F[i:i+SEQ] for i in range(n-SEQ)]).astype('float32'); y=F[SEQ:,0].astype('float32')
    return dict(X=X,y=y,dates=d.index[SEQ:],mu=st['evi'][0],sd=st['evi'][1],obs=raw[SEQ:],clim=np.array([clim[k] for k in d.index[SEQ:].month]),prev=raw[SEQ-12:n-12])
def sincos(L,d):
    p=np.arange(L)[:,None]; i=np.arange(d)[None,:]; a=p/np.power(10000,(2*(i//2))/d)
    return np.where(i%2==0,np.sin(a),np.cos(a)).astype('float32')[None]
class AddPE(layers.Layer):
    def call(self,x): return x+tf.constant(sincos(x.shape[1],x.shape[2]))
def transformer(pe=False,last=False,cnn=False,dm=64,h=4):
    inp=layers.Input((SEQ,NF)); x=inp; drop=0.2 if cnn else 0.1
    if cnn: x=layers.Conv1D(64,3,padding='same',activation='relu')(x); x=layers.BatchNormalization()(x)
    x=layers.Dense(dm)(x)
    if pe: x=AddPE()(x)
    a=layers.MultiHeadAttention(h,dm//h)(x,x); x=layers.LayerNormalization(epsilon=1e-6)(x+a)
    if not cnn:  # as in the published code: the CNN variant has no feed-forward sublayer
        f=layers.Dense(dm)(layers.Dense(dm*2,activation='relu')(x)); x=layers.LayerNormalization(epsilon=1e-6)(x+f)
    x=layers.Dropout(drop)(x); x=x[:,-1,:] if last else layers.GlobalAveragePooling1D()(x)
    return Model(inp,layers.Dense(1)(x))
def cnn_bilstm_gru(u=64,dr=.3):
    inp=layers.Input((SEQ,NF)); x=layers.BatchNormalization()(layers.Conv1D(64,3,activation='relu',padding='same')(inp))
    x=layers.Dropout(dr)(layers.Bidirectional(layers.LSTM(u,return_sequences=True))(x)); x=layers.Dropout(dr)(layers.GRU(u//2)(x))
    return Model(inp,layers.Dense(1)(x))
def bilstm_gru(u=64,dr=.3):
    inp=layers.Input((SEQ,NF)); x=layers.Dropout(dr)(layers.Bidirectional(layers.LSTM(u,return_sequences=True))(inp))
    x=layers.Dropout(dr)(layers.GRU(u)(x)); return Model(inp,layers.Dense(1)(x))
def fit_predict(build,Xtr,ytr,Xte,seed,lr=5e-4,epochs=100,steps=None):
    keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed); m=build(); m.compile(keras.optimizers.Adam(lr),'mse')
    if steps: epochs=max(1,round(steps/np.ceil(len(Xtr)/16)))
    m.fit(Xtr,ytr,epochs=epochs,batch_size=16,verbose=0,shuffle=True); return m.predict(Xte,verbose=0).ravel()
