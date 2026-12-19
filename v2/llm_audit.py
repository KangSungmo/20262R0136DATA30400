"""GPT-4o mini usage report for the submission rules (<= 1000 calls, product metadata only, never review text).

The only LLM step of the project is the metadata aspect extraction in DATA304_ColBERT_MultiAspect.ipynb
(gpt-4o-mini, temperature 0, 64 products per request, JSON output -> data304_outputs/metadata_aspects.json).
That notebook logs every request before sending it (llm_attempts.jsonl), the request bodies (llm_inputs.jsonl)
and the responses (llm_outputs.jsonl). This script reads those logs (.jsonl or .jsonl.gz) and prints:
  * number of API calls (base batches + retries), products covered, token usage if logged
  * a check that no request contains review text: every product object may only carry catalog fields,
    and no request string may contain a review sentence from train_gold.json / test_queries.json

  python v2/llm_audit.py --dir data304_outputs/llm
"""
import argparse, glob, gzip, json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument('--dir', default=os.path.join(ROOT, 'data304_outputs', 'llm'))
p.add_argument('--review_probe', type=int, default=3000, help='random review snippets searched in the requests')
args = p.parse_args()


def rows(name):
    hits = sorted(glob.glob(os.path.join(args.dir, name + '*')))
    if not hits:
        print('missing', os.path.join(args.dir, name)); return []
    op = gzip.open if hits[0].endswith('.gz') else open
    with op(hits[0], 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


att, inp, out = rows('llm_attempts.jsonl'), rows('llm_inputs.jsonl'), rows('llm_outputs.jsonl')
retries = sum(1 for r in att if r.get('retry_depth', 0) > 0)
ids = {i for r in att for i in r.get('ids', [])}
print(f'LLM calls (attempt log lines): {len(att)}  = base {len(att) - retries} + retries {retries}   limit 1000')
print(f'products in requests: {len(ids)}   input records {len(inp)}   output records {len(out)}')
pt = sum((r.get('prompt_tokens') or 0) for r in out); ct = sum((r.get('completion_tokens') or 0) for r in out)
if pt or ct:
    print(f'tokens: prompt {pt:,}  completion {ct:,}')
models = {r.get('model') for r in inp + out if r.get('model')}
print('models logged:', models or '(not logged; notebook CFG gpt_model = gpt-4o-mini)')

# ---- no review text in any request ----
ALLOWED = {'item_id', 'title', 'store', 'features', 'description'}
texts, extra_keys = [], set()


def walk(x):
    if isinstance(x, dict):
        if 'item_id' in x:
            extra_keys.update(set(x) - ALLOWED)
        for v in x.values():
            walk(v)
    elif isinstance(x, list):
        for v in x:
            walk(v)
    elif isinstance(x, str):
        texts.append(x)
        if x.lstrip().startswith('{'):
            try:
                walk(json.loads(x))
            except ValueError:
                pass


walk(inp)
blob = '\n'.join(texts).lower()
probe = []
for f in ('train_gold.json', 'test_queries.json'):
    for q in json.load(open(os.path.join(ROOT, f))):
        for r in q['reviews']:
            t = ' '.join(r['text'].split())
            if len(t) > 80:
                probe.append(t[20:80].lower())
random.Random(42).shuffle(probe)
leaks = sum(1 for s in probe[:args.review_probe] if s in blob)
print(f'product fields outside {sorted(ALLOWED)}: {sorted(extra_keys) or "none"}')
print(f'review snippets found in requests: {leaks} of {min(args.review_probe, len(probe))} probed')
ok = len(att) <= 1000 and not extra_keys and leaks == 0 and len(inp) > 0
print('LLM_AUDIT OK' if ok else 'LLM_AUDIT CHECK FAILED')
sys.exit(0 if ok else 1)
