"""Inputs for the category-expert heads (moe_train.py), CPU only:
  1) train_cands_top30.npz: top-K candidates of the 18k split-TRAIN queries by the fused base score of union_train.npz
     (the cross-encoder then scores them and saves its pair vectors: cross_rerank.py --save_vec 1)
  2) moe_gate.npz: review text -> top-level category group probabilities (TF-IDF + logistic regression).
     Groups = the top-level categories with >= 1000 train items + 'else'. Split-train rows get 5-fold out-of-fold
     probabilities (so the gate is as unsure on them as on val/test), val/test rows the model fitted on all 18k.
  python moe_prep.py --k 30
"""
import argparse, collections, os, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from common import load_all, load_split, OUT_DIR, review_texts, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--union', default=os.path.join(OUT_DIR, 'union_train.npz'))
p.add_argument('--k', type=int, default=30)
p.add_argument('--min_group', type=int, default=1000)
p.add_argument('--skip_cands', type=int, default=0)
args = p.parse_args()

cat, train, test = load_all()
tr_ids, va_ids = load_split()
item_index = {c['item_id']: i for i, c in enumerate(cat)}

# ---- 1) train candidates ----
if not args.skip_cands:
    u = np.load(args.union)
    base = np.where(u['valid'], u['base'], -np.inf)
    order = np.argsort(-base, 1)[:, :args.k]
    C = np.take_along_axis(u['cands'], order, 1)
    hit = (C == u['gold'][:, None])
    print('train queries', len(C), '| fused gold in top-%d %.4f, in top-10 %.4f' % (args.k, hit.any(1).mean(),
                                                                                  hit[:, :10].any(1).mean()))
    out = os.path.join(OUT_DIR, 'train_cands_top%d.npz' % args.k)
    np.savez(out, split=u['split'], qidx=u['qidx'], cands=C.astype(np.int32))
    print('saved', out)

# ---- 2) category gate ----
top = [q['category_path'].split('>')[0].strip() for q in train]
cnt = collections.Counter(top)
groups = [g for g, n in cnt.most_common() if n >= args.min_group] + ['else']
gid = np.array([groups.index(t) if t in groups else len(groups) - 1 for t in top])
print('groups', [(g, int((gid == i).sum())) for i, g in enumerate(groups)])
txt = lambda q: ' '.join(review_texts(q))
rows_tr = np.array([i for i, q in enumerate(train) if q['query_id'] in tr_ids])
rows_va = np.array([i for i, q in enumerate(train) if q['query_id'] in va_ids])
vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=300000, stop_words='english')
X_all = vec.fit_transform([txt(q) for q in train] + [txt(q) for q in test])
X_train, X_test = X_all[:len(train)], X_all[len(train):]
mk = lambda: LogisticRegression(C=4.0, max_iter=2000)
P_train = np.zeros((len(train), len(groups)), np.float32)
for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(rows_tr, gid[rows_tr])):
    m = mk().fit(X_train[rows_tr[a]], gid[rows_tr[a]])
    P_train[rows_tr[b]] = m.predict_proba(X_train[rows_tr[b]])
    print('gate fold', f, 'acc %.4f' % (P_train[rows_tr[b]].argmax(1) == gid[rows_tr[b]]).mean(), flush=True)
m = mk().fit(X_train[rows_tr], gid[rows_tr])
P_train[rows_va] = m.predict_proba(X_train[rows_va])
P_test = m.predict_proba(X_test).astype(np.float32)
acc_va = (P_train[rows_va].argmax(1) == gid[rows_va]).mean()
print('gate acc: train OOF %.4f | val %.4f' % ((P_train[rows_tr].argmax(1) == gid[rows_tr]).mean(), acc_va))
print('val confusion (rows true, cols pred):')
cm = np.zeros((len(groups), len(groups)), int)
np.add.at(cm, (gid[rows_va], P_train[rows_va].argmax(1)), 1)
for i, g in enumerate(groups):
    print('  %-22s %s' % (g[:22], ' '.join('%5d' % v for v in cm[i])))
# is test drawn with the same category quotas? compare group shares (train true vs test predicted, val pred as yardstick)
share = lambda P: np.bincount(P.argmax(1), minlength=len(groups)) / len(P)
print('group share | train true | val predicted | test predicted')
for i, g in enumerate(groups):
    print('  %-22s %.3f  %.3f  %.3f' % (g[:22], (gid == i).mean(), share(P_train[rows_va])[i], share(P_test)[i]))
np.savez(os.path.join(OUT_DIR, 'moe_gate.npz'), groups=np.array(groups), train_P=P_train, test_P=P_test,
         train_gid=gid)
save_manifest('moe_gate', args, groups=groups, val_acc=float(acc_va))
print('saved', os.path.join(OUT_DIR, 'moe_gate.npz'))
