"""Known-review retrieval: BM25 between a query's reviews and every TRAIN query's reviews.
About 40% of test products are also train products (TA-confirmed; Kaggle: dropping train items
0.376 -> 0.218), and for those we already know five reviews. Saves rev_topk.npz with, for every
train and test query, the top-K most similar train queries (self-matches removed)."""
import os, numpy as np, bm25s, Stemmer
from common import load_all, query_text, OUT_DIR, set_seed

K = int(os.environ.get('REV_K', 50))
set_seed(42)
cat, train, test = load_all()
stem = Stemmer.Stemmer('english')
tok = lambda L: bm25s.tokenize(L, stopwords='en', stemmer=stem, show_progress=False)
ret = bm25s.BM25(k1=1.2, b=0.75)
ret.index(tok([query_text(q) for q in train]), show_progress=False)
out = {}
res, sc = ret.retrieve(tok([query_text(q) for q in train]), k=K + 1, n_threads=os.cpu_count(), show_progress=False)
keep = res != np.arange(len(train))[:, None]                      # drop the query itself
out['train_idx'] = np.array([r[k][:K] for r, k in zip(res, keep)], np.int32)
out['train_score'] = np.array([s[k][:K] for s, k in zip(sc, keep)], np.float32)
res, sc = ret.retrieve(tok([query_text(q) for q in test]), k=K, n_threads=os.cpu_count(), show_progress=False)
out['test_idx'], out['test_score'] = res.astype(np.int32), sc.astype(np.float32)
np.savez(os.path.join(OUT_DIR, 'rev_topk.npz'), **out)
print('saved rev_topk.npz')
