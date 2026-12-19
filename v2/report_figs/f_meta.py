from load import *; from style import *
from collections import defaultdict
rng=np.random.default_rng(0)
A=[];B=[];cats=[]
for q in train:
    rv=q['reviews']
    if len(rv)<5: continue
    p=rng.permutation(len(rv)); a=[rv[i] for i in p[:3]]; b=[rv[i] for i in p[3:5]]
    f=lambda s:(np.mean([np.log1p(r['helpful_vote']) for r in s]), np.median([r['timestamp']/1000/86400/365.25+1970 for r in s]))
    A.append(f(a)); B.append(f(b)); cats.append(q['category_path'])
A=np.array(A);B=np.array(B); cats=np.array(cats)
# wrong partner: another train product of the same leaf category
bycat=defaultdict(list)
for i,c in enumerate(cats): bycat[c].append(i)
W=np.array([rng.choice([j for j in bycat[c] if j!=i]) if len(bycat[c])>1 else i for i,c in enumerate(cats)])
ok=W!=np.arange(len(W))
fig,axs=plt.subplots(1,2,figsize=(7.0,2.75),gridspec_kw=dict(wspace=0.3))
for k,(ax,name,unit) in enumerate([(axs[0],'Helpful votes','mean log(1 + votes)'),(axs[1],'Review dates','median year')]):
    x,y,yw=A[ok,k],B[ok,k],B[W[ok],k]
    r=np.corrcoef(x,y)[0,1]; rw=np.corrcoef(x,yw)[0,1]
    if k==0:
        jit=lambda v:v+rng.uniform(-0.04,0.04,len(v))
        ax.scatter(jit(x),jit(y),s=2,alpha=0.12,color=BLUE,lw=0,rasterized=True)
        lim=(-0.1,4.2)
    else:
        ax.scatter(x,y,s=2,alpha=0.12,color=BLUE,lw=0,rasterized=True); lim=(2004,2024); ax.set_yticks([2005,2010,2015,2020]); ax.set_xticks([2005,2010,2015,2020])
    ax.plot(lim,lim,color=INK2,lw=0.8,ls=(0,(3,2)))
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal')
    ax.set_xlabel(f'3 reviews of a product: {unit}'); ax.set_ylabel(f'other 2 reviews: {unit}')
    ax.set_title(f'({"ab"[k]}) {name}: one point per train product (20,000)',fontsize=8)
    ax.text(0.04,0.96,f'same product   r = {r:.2f}\nother product of the same\nleaf category  r = {rw:.2f}',transform=ax.transAxes,va='top',fontsize=7,
            bbox=dict(boxstyle='round,pad=0.35',fc='white',ec=GRID))
    print(name,round(r,3),round(rw,3),ok.sum())
save(fig,'fig_metadata_fingerprint')
