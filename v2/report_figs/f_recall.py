from load import *; from style import *
import matplotlib as mpl
g=np.load(F+'val_gate_ceLrtta_w1.0_m0.npz'); fz=np.load(F+'final_top20_val.npz')
gold=np.array([int(val[i]['item_id'][1:]) for i in g['qidx']]); C=g['cands']
r_prior=ranks(C,g['prior0'],gold); r_gate=ranks(C,g['score'],gold)
# final full order: top10 (after stages 6-8), then rest of the final top-20, then the gate order for 21-50
og=np.take_along_axis(C,np.argsort(-g['score'],1,kind='stable'),1)
r_fin=np.full(2000,999)
for i in range(2000):
    seq=list(fz['top10'][i]); seq+= [x for x in fz['item'][i] if x not in seq]; seq+=[x for x in og[i] if x not in seq]
    if gold[i] in seq: r_fin[i]=seq.index(gold[i])
K=np.arange(1,51)
cur=lambda r:np.array([(r<k).mean() for k in K])
fig,ax=plt.subplots(figsize=(3.4,3.0))
ax.axhline(0.9375,color=INK2,lw=1,ls=(0,(3,2)))
ax.text(50,0.9375+0.006,'gold among the 50 candidates (0.938)',ha='right',va='bottom',fontsize=7,color=INK2)
ax.axvline(10,color=GRAY,lw=0.8)
ser=[('Stages 1–4: BM25 + bi-encoders + base CE fusion',r_prior,GRAY),('+ large cross-encoder gate (stage 5)',r_gate,BLUE),('+ listwise, time and share steps (6–8)',r_fin,ORANGE)]
for nm,r,c in ser: ax.plot(K,cur(r),color=c,label=nm,solid_capstyle='round')
for nm,r,c in ser:
    v=(r<10).mean(); ax.plot([10],[v],'o',ms=4.5,color=c,mec='white',mew=1.2,zorder=5)
ax.annotate(f'R@10: {(r_prior<10).mean():.3f} → {(r_gate<10).mean():.3f} → {(r_fin<10).mean():.3f}',xy=(10,(r_fin<10).mean()),xytext=(14,0.6),fontsize=7,
    arrowprops=dict(arrowstyle='-',color=INK2,lw=0.7))
ax.set_xscale('log'); ax.set_xticks([1,2,5,10,20,50]); ax.set_xticklabels(['1','2','5','10','20','50'])
ax.set_xlim(1,50); ax.set_ylim(0.35,1.0); ax.set_xlabel('k (cut-off rank)'); ax.set_ylabel('Recall@k (2,000 validation queries)')
ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.legend(loc='upper center',bbox_to_anchor=(0.45,-0.2),frameon=False,handlelength=1.5,ncol=1)
save(fig,'fig_val_recall_at_k')
print({nm:[round((r<k).mean(),4) for k in (1,5,10,20,50)] for nm,r,c in ser})
np.savez('/home/user/fig/ranks.npz',prior=r_prior,gate=r_gate,fin=r_fin)
