"""Does the cross-encoder (CE) beat the negatives it was TRAINED on better than ones it never saw? (CPU, numpy only)
If yes, re-training it on the negatives of the v2 lists (fused top-50) should fix its v2 mistakes; if seen negatives
beat the gold as often as unseen ones of the same difficulty, re-training on new negatives is unlikely to help.

Seen negatives of a train query (Alex's PairLoss notebook, ckpt epoch_02 = epochs 1-2 of training):
  hard  4 per query, fixed: train_hard_cache/ (ColBERT top-100 U BM25 top-100, top-4 by ColBERT exact MaxSim)
  orig  4 per query per epoch (random / category sibling / same category), re-created here with the notebook's own
        sampler and seeds (epoch_groups(1), epoch_groups(2)): pure python random, so exact if inputs match
Difficulty control: negatives are compared inside the same v2 fused-rank band (1-5, 6-10, 11-20, 21-30, 31-50).
  win = CE score of the negative > CE score of the gold (same query).
  python ce_seen_diag.py            # reads ../v2_outputs/train_cross_top50.npz and the notebook's train_hard_cache
"""
import argparse, glob, json, os, random, collections
import numpy as np
from common import load_all, ROOT, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--cross', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--hard_cache', default=os.path.join(ROOT, 'data304_outputs', 'modernbert_cross_multiaspect',
                                                    'train_hard_cache'))
p.add_argument('--epochs_seen', type=int, nargs='*', default=[1, 2], help='notebook epochs inside the ckpt')
p.add_argument('--boot', type=int, default=300)
p.add_argument('--val', default='', help='also run the generalization check on these never-trained val queries, '
               'e.g. ../v2_outputs/val_cross_vec.npz (v2 fused top-50 + CE scores)')
args = p.parse_args()

cat, train, _ = load_all()
ITEM_IDS = [c['item_id'] for c in cat]
ITEM_TO_IDX = {iid: i for i, iid in enumerate(ITEM_IDS)}
qid_to_row = {r['query_id']: i for i, r in enumerate(train)}
split = json.load(open(os.path.join(ROOT, 'data304_outputs', 'split.json')))
train_ids = split['train_query_ids']
SEED, HARD_COUNT, ORIGINAL_COUNT = 42, 4, 4


def cat_path(r):
    return tuple(x.strip() for x in (r.get('category_path') or '').split('>') if x.strip())


TRAIN = [train[qid_to_row[q]] for q in train_ids]

# ---- hard negatives from the notebook cache ----
files = sorted(glob.glob(os.path.join(args.hard_cache, '**', '*.npz'), recursive=True))
assert files, f'no cache files under {args.hard_cache} (pass --hard_cache)'
by_folder = collections.defaultdict(list)
for f in files:
    by_folder[os.path.dirname(f)].append(f)
print('hard cache folders:')
for d, fs in by_folder.items():
    print(f'  {d} | {len(fs)} files')
best_dir, hard_map = None, {}
for d, fs in by_folder.items():  # the folder that covers most split-train queries = the one training used
    m = {}
    for f in fs:
        z = np.load(f, allow_pickle=False)
        for q, docs in zip(z['query_ids'], z['hard_docs']):
            m[str(q)] = docs.astype(np.int64)
    if len(m) > len(hard_map):
        best_dir, hard_map = d, m
cover = np.mean([q in hard_map for q in train_ids])
print(f'using {best_dir} | covers {cover:.4f} of {len(train_ids)} split-train queries')
assert cover > 0.99, 'hard cache does not cover the split-train queries: wrong folder?'
hard = np.stack([hard_map[q] for q in train_ids])

# ---- original-style negatives: the notebook's sampler, same seeds ----
TRAIN_CATEGORY = {ITEM_TO_IDX[r['item_id']]: cat_path(r) for r in TRAIN if cat_path(r)}
CAT_TO_DOCS, PARENT_TO_DOCS = collections.defaultdict(list), collections.defaultdict(list)
for doc, path in TRAIN_CATEGORY.items():
    CAT_TO_DOCS[path].append(doc)
    PARENT_TO_DOCS[path[:-1]].append(doc)


def sample_original_negatives(gold, hard_row, category, rng):
    picked, excluded = [], {gold, *hard_row}

    def fill_random(target):
        while len(picked) < target:
            doc = rng.randrange(len(ITEM_IDS))
            if doc not in excluded:
                picked.append(doc); excluded.add(doc)

    def add_category(pool, count):
        available = [doc for doc in pool if doc not in excluded]
        chosen = rng.sample(available, min(count, len(available)))
        picked.extend(chosen); excluded.update(chosen)

    if category:
        random_count = ORIGINAL_COUNT // 2
        sibling_count = (ORIGINAL_COUNT - random_count) // 2
        fill_random(random_count)
        siblings = (doc for doc in PARENT_TO_DOCS.get(category[:-1], ()) if TRAIN_CATEGORY[doc] != category)
        add_category(siblings, sibling_count)
        add_category(CAT_TO_DOCS.get(category, ()), ORIGINAL_COUNT - random_count - sibling_count)
    fill_random(ORIGINAL_COUNT)
    return picked


orig = collections.defaultdict(set)  # split-train position -> seen original negatives
for ep in args.epochs_seen:
    rng = random.Random(SEED + ep - 1 + 233)
    order = list(range(len(TRAIN)))
    rng.shuffle(order)
    for i in order:
        r = TRAIN[i]
        gold = ITEM_TO_IDX[r['item_id']]
        h = [d for d in hard[i].tolist() if d != gold][:HARD_COUNT]
        category = TRAIN_CATEGORY.get(gold, cat_path(r))
        orig[i].update(sample_original_negatives(gold, h, category, rng))

HARD_ALL = set(hard.ravel().tolist())  # items used as a hard negative for at least one train query
GOLD_ITEMS = {ITEM_TO_IDX[r['item_id']] for r in TRAIN}  # items the CE was trained on as POSITIVES
print(f'items used as hard negatives somewhere: {len(HARD_ALL)} | train gold items: {len(GOLD_ITEMS)}')

# ---- CE scores on the v2 fused top-50 of the same queries ----
z = np.load(args.cross)
assert z['done'].all()
qidx, C, S = z['qidx'].astype(np.int64), z['cands'], z['scores'].astype(np.float32)
pos_of = {qid_to_row[q]: i for i, q in enumerate(train_ids)}  # train row -> split-train position
gold = np.array([ITEM_TO_IDX[train[q]['item_id']] for q in qidx])
Y = C == gold[:, None]
has = Y.any(1)
print(f'queries {len(C)} | gold in fused top-{C.shape[1]} {has.mean():.4f}')

L = C.shape[1]
kind = np.zeros(C.shape, np.int8)  # 0 unseen, 1 seen hard, 2 seen orig, -1 gold
for r in range(len(C)):
    i = pos_of[int(qidx[r])]
    hs, os_ = set(hard[i].tolist()), orig[i]
    for k in range(L):
        d = int(C[r, k])
        kind[r, k] = -1 if Y[r, k] else (1 if d in hs else (2 if d in os_ else
                     (4 if d in GOLD_ITEMS else (3 if d in HARD_ALL else 0))))
sg = np.where(Y, S, -np.inf).max(1)
win = S > sg[:, None]
rows = np.where(has)[0]
bands = [(0, 5), (5, 10), (10, 20), (20, 30), (30, L)]
names = {0: 'unseen', 1: 'seen hard', 2: 'seen orig', 3: 'hard of other q', 4: 'train gold item'}
print('\nnegatives in the v2 fused top-%d of train queries: unseen %d | seen hard %d | seen orig %d' % (
    L, (kind[rows] == 0).sum(), (kind[rows] == 1).sum(), (kind[rows] == 2).sum()))
print('share of the 4 hard negatives that appear in the v2 top-%d: %.3f' % (L, (kind[rows] == 1).sum() / (4 * len(rows))))
print('\nP(negative beats the gold) by v2 fused-rank band  [n]')
KINDS = (0, 1, 2, 3, 4)
print('  band     ' + ''.join(f'{names[t]:>22}' for t in KINDS))
for a, b in bands:
    cells = []
    for t in KINDS:
        m = kind[rows, a:b] == t
        n = int(m.sum())
        cells.append(f'{(win[rows, a:b][m].mean() if n else float("nan")):10.4f} [{n:7d}]')
    print(f'  {a + 1:2d}-{b:<3d}  ' + ''.join(f'{c:>22}' for c in cells))


def band_diff(rs, t):  # rank-band-matched difference: sum_b w_b (p_unseen_b - p_seen_b), w_b = seen count share
    num = den = 0.0
    for a, b in bands:
        k, w = kind[rs, a:b], win[rs, a:b]
        ms, mu = k == t, k == 0
        if ms.sum() == 0 or mu.sum() == 0:
            continue
        num += ms.sum() * (w[mu].mean() - w[ms].mean()); den += ms.sum()
    return num / den if den else float('nan')


rng = np.random.default_rng(0)
for t in (1, 2, 3, 4):
    d = band_diff(rows, t)
    bs = [band_diff(rng.choice(rows, len(rows)), t) for _ in range(args.boot)]
    print(f'\nband-matched P(win | unseen) - P(win | {names[t]}): {d:+.4f}  CI95 [{np.percentile(bs, 2.5):+.4f}, '
          f'{np.percentile(bs, 97.5):+.4f}]   (> 0: training on a negative makes the CE beat it)')

# who pushes the gold out of the CE top-10?
r_g = (S > sg[:, None]).sum(1)
lost = rows[r_g[rows] >= 10]
top10 = np.argsort(-S[lost], 1)[:, :10]
k10 = np.take_along_axis(kind[lost], top10, 1)
print(f'\nqueries with the gold outside the CE top-10 (gold in list): {len(lost)}')
print('  their CE top-10 negatives: ' + ' | '.join(f'{names[t]} {(k10 == t).mean():.3f}' for t in KINDS))
if args.val:
    zv = np.load(args.val)
    qv, Cv, Sv = zv['qidx'].astype(np.int64), zv['cands'], zv['scores'].astype(np.float32)
    assert not set(qv.tolist()) & set(pos_of), 'val file contains split-train queries'
    gv = np.array([ITEM_TO_IDX[train[q]['item_id']] for q in qv])
    Yv = Cv == gv[:, None]
    kv = np.where(Yv, -1, np.where(np.isin(Cv, list(GOLD_ITEMS)), 4, np.where(np.isin(Cv, list(HARD_ALL)), 3, 0)))
    sgv = np.where(Yv, Sv, -np.inf).max(1)
    kind, win, rows = kv.astype(np.int8), Sv > sgv[:, None], np.where(Yv.any(1))[0]
    print(f'\n==== VAL (never trained) {len(rows)} queries with gold in list: is the training effect item-level, i.e. '
          f'does it carry over to NEW queries?')
    print('  band     ' + ''.join(f'{names[t]:>22}' for t in (0, 3, 4)))
    for a, b in bands:
        cells = []
        for t in (0, 3, 4):
            m = kind[rows, a:b] == t
            n = int(m.sum())
            cells.append(f'{(win[rows, a:b][m].mean() if n else float("nan")):10.4f} [{n:7d}]')
        print(f'  {a + 1:2d}-{b:<3d}  ' + ''.join(f'{c:>22}' for c in cells))
    for t in (3, 4):
        d = band_diff(rows, t)
        bs = [band_diff(rng.choice(rows, len(rows)), t) for _ in range(args.boot)]
        print(f'VAL band-matched P(win | unseen) - P(win | {names[t]}): {d:+.4f}  CI95 [{np.percentile(bs, 2.5):+.4f}, '
              f'{np.percentile(bs, 97.5):+.4f}]')
print('CE_SEEN_DIAG DONE')
