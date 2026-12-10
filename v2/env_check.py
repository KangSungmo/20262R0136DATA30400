"""Pre-flight check before training or inference: library versions, GPU, data files (sha256), weights.
Read-only except for v2_outputs/env_freeze.txt (pip freeze, for the record).

  python v2/env_check.py                 # data + libraries + GPU
  python v2/env_check.py --queries /abs/path/new_queries.json   # also validate a new query file
"""
import argparse, hashlib, importlib, json, os, platform, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get('DATA_DIR', ROOT)
OUT_DIR = os.environ.get('OUT_DIR', os.path.join(ROOT, 'v2_outputs'))
DATA = {  # files as distributed for the course; the split and GPT aspect labels were produced once and are in git
    'catalog.json': '8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d',
    'train_gold.json': '8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c',
    'test_queries.json': '3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8',
}
REPO_FILES = {
    'data304_outputs/split.json': '59b8a660b8e8089f7a6b4f3413ca0be4ce0418a3b6dec543107d4a32f9e70105',
    'data304_outputs/metadata_aspects.json': '400a024c648561cb7fb4be8a26596760b1805ed0ab399930bca1fdcbd9e0fc86',
    'data304_outputs/aspect_vocabulary_and_config.json': '3661a3947b68da7a7e0286fc0137caa2f47f3ebb24e6c0ec63dfb5f6a55af52f',
}

p = argparse.ArgumentParser()
p.add_argument('--queries', default='')
args = p.parse_args()
bad = []


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()


print('python', sys.version.split()[0], platform.platform())
for mod, need in [('torch', None), ('transformers', (4, 48)), ('numpy', None), ('scipy', None), ('sklearn', None),
                  ('bm25s', None), ('Stemmer', None)]:
    try:
        v = getattr(importlib.import_module(mod), '__version__', 'ok')
        msg = ''
        if need and tuple(int(x) for x in v.split('.')[:2]) < need:
            msg = f'  <-- need >= {".".join(map(str, need))}'; bad.append(mod)
        print(f'{mod:13s} {v}{msg}')
    except Exception as e:
        print(f'{mod:13s} MISSING ({e.__class__.__name__})'); bad.append(mod)
try:
    import torch
    print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
except Exception:
    pass

for rel, want in list(DATA.items()) + list(REPO_FILES.items()):
    path = os.path.join(DATA_DIR if rel in DATA else ROOT, rel)
    if not os.path.exists(path):
        print('MISSING', path); bad.append(rel); continue
    got = sha(path)
    print(('OK      ' if got == want else 'CHANGED ') + rel)
    if got != want and rel != 'test_queries.json':
        bad.append(rel)

if args.queries:
    q = json.load(open(args.queries))
    assert isinstance(q, list) and q, 'query file must be a non-empty JSON list'
    keys = {'query_id', 'reviews'}
    miss = [i for i, x in enumerate(q) if not keys <= set(x)]
    nrev = sorted({len(x['reviews']) for x in q})
    no_ts = sum(1 for x in q for r in x['reviews'] if 'timestamp' not in r or 'text' not in r)
    print(f'queries {len(q)}  reviews/query {nrev}  missing keys {len(miss)}  reviews without text/timestamp {no_ts}')
    if miss or no_ts:
        bad.append('queries')
    if nrev != [5]:
        print('NOTE: not exactly 5 reviews per query everywhere; the era step assumes a fixed count (see REPRODUCE.md)')

os.makedirs(OUT_DIR, exist_ok=True)
fr = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
open(os.path.join(OUT_DIR, 'env_freeze.txt'), 'w').write(fr)
print('pip freeze ->', os.path.join(OUT_DIR, 'env_freeze.txt'))
print('ENV_CHECK OK' if not bad else f'ENV_CHECK PROBLEMS: {bad}')
