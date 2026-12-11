import sys, os, numpy as np, json, pickle
sys.argv=['x','--eval_only','1','--limit','300','--out','/tmp/crd/v2_outputs/ce_review_diag_n300','--be_model','none']
src=open('ce_review_diag.py').read().split("# ---- pick agreement")[0]
src=src.replace("BE_S = be_stage()","BE_S = np.load('/tmp/crd/v2_outputs/ce_review_diag_n300/be_sent.npz')['S']")
exec(src)
exec("#"+open("ce_review_diag.py").read().split("# ---- pick agreement")[1].split("rows_ = []")[0])
rng=np.random.default_rng(11); qs=sorted(rng.choice(sorted(dec), 30, replace=False).tolist())
picks={}; out=[]
for qi in qs:
    ns=np.array(by_q[qi]); g=gpos[qi]
    pk={}
    for mname, fn in methods.items():
        X=fn(ns); marg=X[:, g]-np.delete(X, g, 1).max(1); pk[mname]=[int(x) for x in np.argsort(-marg, kind='stable')[:3]]
    pk['CE decisive']=[int(np.where(ns==dec[qi])[0][0])]
    picks[qi]=pk
    rivals=[int(c) for c in C[qi] if c!=gold[qi]][:3]
    gc=cat[int(gold[qi])]
    out.append(f"=== Q{qi}  gold rank in era list {g+1}\nGOLD: {gc['title']} | {gc.get('store')} | {(gc.get('features') or '')[:250]}")
    for c in rivals:
        cc=cat[c]; out.append(f"RIVAL: {cc['title']} | {cc.get('store')} | {(cc.get('features') or '')[:150]}")
    for i,n in enumerate(ns):
        q_,r,j=skeys[n]; out.append(f"  [{i}] r{r}: {SENTS[q_][r][j][:220]}")
open('/tmp/crd/read.txt','w').write('\n'.join(out)); pickle.dump(picks,open('/tmp/crd/picks.pkl','wb'))
print(len(qs), sum(len(by_q[q]) for q in qs))
