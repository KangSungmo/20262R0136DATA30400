from style import *
import numpy as np
steps=['Previous best system\n(base BE, base CE, listwise)','Two large bi-encoders\n+ large CE gate over 50','+ large listwise reranker','+ review-order averaging\n+ review-time profile','+ review-metadata match\n(train products only)','+ review↔review cross-encoder\n(train products only)']
val=[.7695,.8160,.8240,.8335,.8335,.8335]
kag=[.84751,.87793,.88085,.88306,.89958,.90341]
fig,axs=plt.subplots(1,2,figsize=(7.0,2.8),sharey=True,gridspec_kw=dict(wspace=0.08))
y=np.arange(len(steps))[::-1]
for ax,v,title,col,lim in [(axs[0],val,'(a) Validation R@10 (2,000 queries)',BLUE,(0.755,0.858)),(axs[1],kag,'(b) Kaggle public R@10 (test)',ORANGE,(0.84,0.915))]:
    for i in range(1,len(v)):
        ax.plot([v[i-1],v[i]],[y[i-1],y[i]],color=GRAY,lw=1,zorder=1)
    ax.scatter(v,y,s=34,color=col,edgecolor='white',linewidth=1.2,zorder=3)
    for i,(vi,yi) in enumerate(zip(v,y)):
        d='' if i==0 else (f'  (+{(vi-v[i-1])*100:.2f} pt)' if vi!=v[i-1] else ('  (±0: no val answer is a train product)' if i==4 else '  (±0, same reason)'))
        ax.text(vi+ (lim[1]-lim[0])*0.015, yi, f'{vi:.5f}' if ax is axs[1] else f'{vi:.4f}', va='center',fontsize=7.5,color=INK)
        ax.text(vi+ (lim[1]-lim[0])*0.015 if '±' not in d else vi-(lim[1]-lim[0])*0.015, yi-0.32, d.strip(), ha='left' if '±' not in d else 'right', va='center',fontsize=6.5,color=INK2)
    ax.set_xlim(*lim); ax.set_title(title,fontsize=8.5); ax.grid(axis='y',visible=False)
    ax.tick_params(axis='y',length=0)
axs[0].set_yticks(y); axs[0].set_yticklabels(steps,fontsize=7.3,color=INK); axs[0].set_ylim(-0.7,len(steps)-0.4)
save(fig,'fig_buildup_val_kaggle')
