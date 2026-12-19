"""Stage 1a: BM25 (bm25s) top-K candidates for every train and test query.
Query = the five reviews concatenated. Saves bm25_topk.npz with item indices + scores."""
import os, numpy as np, bm25s, Stemmer
from common import load_all, query_text, doc_text, OUT_DIR, set_seed

K = int(os.environ.get('BM25_K', 400))
set_seed(42)
cat, train, test = load_all()
stem = Stemmer.Stemmer('english')
ret = bm25s.BM25(k1=1.2, b=0.75)
ret.index(bm25s.tokenize([doc_text(c) for c in cat], stopwords='en', stemmer=stem, show_progress=False))
out = {}
SPLITS = os.environ.get('BM25_SPLITS', 'train,test').split(',')   # BM25_SPLITS=test: only the query file
for name, Q in [('train', train), ('test', test)]:
    if name not in SPLITS:
        continue
    qt = bm25s.tokenize([query_text(q) for q in Q], stopwords='en', stemmer=stem, show_progress=False)
    res, sc = ret.retrieve(qt, k=K, n_threads=os.cpu_count())
    out[name + '_idx'] = res.astype(np.int32)
    out[name + '_score'] = sc.astype(np.float32)
    print(name, res.shape)
np.savez(os.path.join(OUT_DIR, 'bm25_topk.npz'), **out)
