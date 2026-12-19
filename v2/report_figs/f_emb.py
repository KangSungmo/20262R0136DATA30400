import sys, numpy as np; from style import *
from sklearn.manifold import TSNE
z=np.load(sys.argv[1],allow_pickle=True); pair=sys.argv[2].split(',') if len(sys.argv)>2 else ['raw_mbL','tr_mbL5']
names={'raw_mbL':'Before training (ModernBERT-large)','tr_mbL5':'After training (bi-encoder 1)',
       'raw_mbmL':'Before (ModernBERT-large-msmarco)','tr_mbmL5':'After training (bi-encoder 2)'}
lab=z['label']; cn=list(z['cat_names']); short=[c.split(' > ')[-1] for c in cn]
HL=[cn.index(c) for c in cn if c.endswith('Bathroom Accessories') or c.endswith('Bakeware') or c.endswith('Small Appliances')][:3]
cols=[BLUE,ORANGE,AQUA]
fig,axs=plt.subplots(1,2,figsize=(7.0,3.6),gridspec_kw=dict(wspace=0.06))
stats={}
for ax,m,letter in zip(axs,pair,'ab'):
    Q=z['q_'+m].astype(np.float32); D=z['d_'+m].astype(np.float32); n=len(Q)
    S=Q@D.T; r=(S>np.diag(S)[:,None]).sum(1); stats[m]=((r<10).mean(),(r==0).mean())
    X=np.vstack([Q,D]); Y=TSNE(2,perplexity=30,init='pca',metric='cosine',random_state=0).fit_transform(X)
    yq,yd=Y[:n],Y[n:]
    other=~np.isin(lab,HL)
    ax.scatter(yq[other,0],yq[other,1],s=3,color='#d9d9d9',lw=0,rasterized=True)
    ax.scatter(yd[other,0],yd[other,1],s=4,marker='^',color='#d9d9d9',lw=0,rasterized=True)
    for c,k in zip(cols,HL):
        i=lab==k
        for a,b in zip(yq[i],yd[i]): ax.plot([a[0],b[0]],[a[1],b[1]],color=c,lw=0.35,alpha=0.35,zorder=1)
        ax.scatter(yq[i,0],yq[i,1],s=6,color=c,lw=0,zorder=4,label=f'{short[k]} (reviews)' if ax is axs[0] else None)
        ax.scatter(yd[i,0],yd[i,1],s=11,marker='^',facecolor='white',edgecolor=c,lw=0.7,zorder=3,label=f'{short[k]} (product)' if ax is axs[0] else None)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GRID)
    ax.set_title(f'({letter}) {names.get(m,m)}',fontsize=8.5)
    ax.text(0.02,0.02,f'Recall@10 among the {n:,} gold products: {stats[m][0]:.2f}',transform=ax.transAxes,fontsize=7,color=INK2,bbox=dict(fc='white',ec='none',pad=1))
h,l=axs[0].get_legend_handles_labels()
order=[0,1,2,3,4,5]
fig.legend([h[i] for i in order],[l[i] for i in order],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.06),markerscale=1.6,columnspacing=1.2)
save(fig,'fig_embedding_tsne' + ('' if pair[0]=='raw_mbL' else '_be2'))
print(stats)
