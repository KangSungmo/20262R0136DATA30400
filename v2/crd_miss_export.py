import numpy as np, pickle
exec(open('/tmp/crd/union.py').read().split("for k in (1,3):")[0])
W=np.load('/tmp/crd/v2_outputs/lw_lwx/val_scores_k20.npz'); pos={int(q):i for i,q in enumerate(W['qidx'])}
LW=np.array([[dict(zip(W['cands'][pos[int(v_q[qi])]].tolist(),W['listwise'][pos[int(v_q[qi])]].tolist()))[int(c)] for c in C[qi,:20]] for qi in range(NQ)])
zz=lambda X:(X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-9)
B=np.concatenate([zz(NEU[:,:20])+0.5*zz(LW), -100+NEU[:,20:]],1)   # top-20 by base, ranks 21-30 by neutral prior
order=np.argsort(-B,1,kind='stable'); rank=np.array([np.where(C[qi][order[qi]]==gold[qi])[0][0] if gpos[qi]>=0 else 99 for qi in range(NQ)])
miss=[qi for qi in range(NQ) if 10<=rank[qi]<30 and qi in by_q and len(by_q[qi])>=2]
print('misses with gold in 11-30:', len(miss), ' (gold outside top-30:', int((rank==99).sum()),')')
rng=np.random.default_rng(5); qs=sorted(rng.choice(miss, min(40,len(miss)), replace=False).tolist())
out=[]; info={}
for qi in qs:
    ns=np.array(by_q[qi]); g=gpos[qi]; riv=[int(j) for j in order[qi][:3]]
    gc=cat[int(gold[qi])]
    out.append(f"=== Q{qi}  gold base rank {rank[qi]+1}\nGOLD: {gc['title'][:200]} | {gc.get('store')} | {(gc.get('features') or '')[:220]}")
    for j in riv:
        cc=cat[int(C[qi,j])]; out.append(f"TOP{riv.index(j)+1}: {cc['title'][:200]} | {cc.get('store')} | {(cc.get('features') or '')[:150]}")
    for i,n in enumerate(ns):
        q_,r_,s_=skeys[n]; out.append(f"  [{i}] r{r_}: {SENTS[q_][r_][s_][:200]}")
    pk={}
    for mname,X in [('CE',sS[ns]),('BE',BE_S[ns]),('BM25',BM_S[ns])]:
        pk[mname]=[int(x) for x in np.argsort(-(X[:,g]-np.delete(X,g,1).max(1)),kind='stable')[:3]]
    info[qi]=dict(picks=pk, ce=sS[ns][:,[g]+riv], be=BE_S[ns][:,[g]+riv], bm=BM_S[ns][:,[g]+riv], rank=int(rank[qi]))
open('/tmp/crd/miss_read.txt','w').write('\n'.join(out)); pickle.dump(info,open('/tmp/crd/miss_info.pkl','wb'))
print(len(qs), sum(len(by_q[q]) for q in qs))
