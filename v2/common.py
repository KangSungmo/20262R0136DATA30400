"""Shared helpers: data loading, text building, seeds, split handling."""
import json, os, random, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('DATA_DIR', ROOT)
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(ROOT, 'v2_outputs'))
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_all():
    cat = json.load(open(os.path.join(DATA_DIR, 'catalog.json')))
    train = json.load(open(os.path.join(DATA_DIR, 'train_gold.json')))
    # QUERIES=/path/to/queries.json runs the whole pipeline on another query file (same format as test_queries.json)
    test = json.load(open(os.environ.get('QUERIES') or os.path.join(DATA_DIR, 'test_queries.json')))
    return cat, train, test


def load_split():
    """Reuse the repo's existing 18k/2k product-disjoint split."""
    p = os.path.join(ROOT, 'data304_outputs', 'split.json')
    s = json.load(open(p))
    return set(s['train_query_ids']), set(s['val_query_ids'])


_TAG = re.compile(r'\[\[VIDEOID:[^\]]*\]\]|<br\s*/?>|&#34;|&quot;')


def clean(s):
    return re.sub(r'\s+', ' ', _TAG.sub(' ', s or '')).strip()


def review_texts(q):
    return [clean(r['text']) for r in q['reviews']]


def query_text(q):
    return ' '.join(review_texts(q))


def doc_text(c, desc_chars=2000):
    """Product text. Title is repeated once for BM25 so it weighs more."""
    return ' '.join([c['title'], c['title'], c.get('store') or '', clean(c.get('features')),
                     clean(c.get('description'))[:desc_chars]])


def doc_text_dense(c):
    parts = [c['title']]
    if c.get('store'):
        parts.append('Store: ' + c['store'])
    if c.get('features'):
        parts.append(clean(c['features']))
    if c.get('description'):
        parts.append(clean(c['description']))
    return ' | '.join(parts)


def save_manifest(name, args, **extra):
    """Write <name>_manifest.json next to the outputs: CLI args, seed, library versions, extras."""
    import json, sys, platform
    info = {'args': vars(args) if hasattr(args, '__dict__') else args, 'seed': 42,
            'python': sys.version.split()[0], 'platform': platform.platform()}
    for mod in ('torch', 'transformers', 'numpy', 'bm25s'):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    info.update(extra)
    path = os.path.join(OUT_DIR, f'{name}_manifest.json')
    json.dump(info, open(path, 'w'), indent=1, default=str)
    return path
