import json, numpy as np; from style import *
d=json.load(open('/mnt/project-files/claude_outputs/r2r_final/figure_data/r2r_figure_data.json'))
tc=d['training_curve']; sp=d['test_sure_pairs']
fig,axs=plt.subplots(1,2,figsize=(7.0,2.5),gridspec_kw=dict(width_ratios=[1,1.05],wspace=0.95))
ax=axs[0]
ax.plot(tc['eval_step'],tc['eval_top1_of_16'],color=BLUE,marker='o',ms=3.5,mec='white',mew=0.8)
for v,lab in [(tc['tfidf_top1_of_16'],'TF-IDF review similarity'),(tc['chance'],'chance (1 of 16)')]:
    ax.axhline(v,color=INK2,lw=0.9,ls=(0,(3,2))); ax.text(tc['eval_step'][-1],v+0.012,lab,ha='right',va='bottom',fontsize=6.8,color=INK2)
ax.text(4732,tc['eval_top1_of_16'][-1]-0.05,f"{tc['eval_top1_of_16'][-1]:.3f}",ha='right',fontsize=7,color=INK)
ax.set_ylim(0,0.6); ax.set_xlim(0,4900); ax.set_xlabel('training step (1 epoch, 43 min, one H100)')
ax.set_ylabel('right bag ranked first of 16')
ax.set_title('(a) Training, held-out validation bags',fontsize=8.5)
ax=axs[1]
S=sp['signals']
rows=[('Date median (stages 1–8)','date median (already in the pipeline)',GRAY),
      ('Metadata match (stage 9)','metadata match M (stage 9)',BLUE),
      ('Review↔review CE, 3 vs 2 parts','review-review CE, 4 x (3+2) parts',ORANGE),
      ('Review↔review CE, 5 vs 5 (used)','review-review CE, 5+5 (used)',ORANGE),
      ('Metadata + review↔review (final)','M + 0.5 x 5+5 (ratio of the final setting 1.5 : 0.75)',INK)]
y=np.arange(len(rows))[::-1]
for yi,(lab,key,c) in zip(y,rows):
    v=S[key]['pick_first']; ax.barh(yi,v,height=0.58,color=c,alpha=0.6 if '3 vs 2' in lab else 1)
    ax.text(v+0.015,yi,f'{v:.2f}',va='center',fontsize=7)
ax.axvline(sp['chance_first'],color=INK2,lw=0.9,ls=(0,(3,2))); ax.text(sp['chance_first']+0.01,y[0]+0.45,'chance',fontsize=6.8,color=INK2)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows],fontsize=7.2,color=INK); ax.tick_params(axis='y',length=0)
ax.set_xlim(0,1.0); ax.grid(axis='y',visible=False)
ax.set_xlabel(f"share of queries where the signal ranks the product first\namong the train candidates (~{sp['other_train_candidates_mean']+1:.0f} per query)")
ax.set_title(f"(b) Test, label-free proxy ({sp['n_pairs']:,} sure queries)",fontsize=8.5)
save(fig,'fig_r2r_training_and_signals')
