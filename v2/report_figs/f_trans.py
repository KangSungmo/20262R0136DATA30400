from style import *
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
z=np.load('ranks.npz'); a,b=z['prior'],z['fin']
edges=[(0,0,'1'),(1,4,'2–5'),(5,9,'6–10'),(10,19,'11–20'),(20,49,'21–50'),(999,999,'> 50')]
def bn(r): return np.array([next(i for i,(lo,hi,_) in enumerate(edges) if lo<=x<=hi) for x in r])
A,B=bn(a),bn(b); n=len(edges); M=np.zeros((n,n),int)
for i,j in zip(A,B): M[i,j]+=1
cmap=LinearSegmentedColormap.from_list('b',['#ffffff','#cfe2f9','#79aef0','#257de0','#0b3f7f'])
fig,ax=plt.subplots(figsize=(3.4,3.0))
show=np.log1p(M); ax.imshow(show,cmap=cmap,vmin=0,vmax=np.log1p(M.max()))
for i in range(n):
    for j in range(n):
        if M[i,j]: ax.text(j,i,str(M[i,j]),ha='center',va='center',fontsize=7,color='white' if show[i,j]>0.6*show.max() else INK)
lab=[e[2] for e in edges]
ax.set_xticks(range(n)); ax.set_xticklabels(lab,rotation=0,fontsize=6.8); ax.set_yticks(range(n)); ax.set_yticklabels(lab,fontsize=6.8)
ax.set_xlabel('Gold rank after the large models (final, stages 5–8)'); ax.set_ylabel('Gold rank after stages 1–4')
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
ax.add_patch(plt.Rectangle((-0.5,2.5),3,2,fill=False,ec=ORANGE,lw=1.6))
ax.add_patch(plt.Rectangle((2.5,-0.5),2,3,fill=False,ec=INK2,lw=1.2,ls='--'))
up=((A>=3)&(A<=4)&(B<=2)).sum(); down=((A<=2)&(B>=3)).sum()
ax.set_title(f'Into the top-10: {up} (orange) · out: {down} (dashed)',fontsize=8)
ax.tick_params(length=0)
save(fig,'fig_rank_transitions')
print(M, up, down)
