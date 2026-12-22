"""Figure 3. Usage: fig3_record_length.py SUMMARY_DIR OUT_PNG"""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
D,out=sys.argv[1:3]; M=[('transformer','Transformer','#257de0','o'),('cnnlstmgru','CNN-BiLSTM-GRU','#f47230','s'),('rf','Random forest','#00b894','^'),('ridge','Ridge regression','#f2a600','D')]
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.edgecolor':'#999','axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(2,2,figsize=(7.2,5.8),sharey=True,sharex=True)
for i,p in enumerate(['2021-2024','2025-2026']):
    t=pd.read_csv(f'{D}/summary_{p}.csv')
    for j,(m,ti) in enumerate([('gov','Trained on one governorate'),('cells','Trained on 74 grid cells')]):
        a=ax[i,j]; a.axhline(0,color='#555',lw=1,ls='--'); a.grid(axis='y',color='#e6e6e6',lw=.7); a.set_axisbelow(True)
        for k,n,c,mk in M:
            x=t[(t['mode']==m)&(t.model==k)].sort_values('years'); a.plot(x.years,x.skill,color=c,marker=mk,ms=6,lw=2,label=n,mec='white',mew=.8)
        a.set_title(f"({'abcd'[2*i+j]}) {ti}, test {p.replace('-','–')}",fontsize=9,loc='left'); a.set_ylim(-1,1); a.set_xticks([5,10,15,20,24])
        if i: a.set_xlabel('Training record (years)')
        if not j: a.set_ylabel('Skill against climatology')
ax[0,0].text(24.3,.03,'climatology',ha='right',fontsize=7.5,color='#555')
h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,ncol=4,loc='upper center',frameon=False); f.tight_layout(rect=(0,0,1,.95)); f.savefig(out,dpi=300)
