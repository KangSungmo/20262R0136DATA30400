"""Rehearsal of the grading situation: write the 2k val queries as a stand-alone, unlabeled query file
(--make), or score a submission made from it (--score).
  python rehearse_val.py --make  ../v2_outputs/val_as_queries.json
  python rehearse_val.py --score ../v2_outputs/pred_val_as_queries/submission.csv
"""
import argparse, csv, json, os
from common import DATA_DIR, load_split

p = argparse.ArgumentParser()
p.add_argument('--make', default='')
p.add_argument('--score', nargs='*', default=[])
args = p.parse_args()
train = json.load(open(os.path.join(DATA_DIR, 'train_gold.json')))
_, va = load_split()
val = [q for q in train if q['query_id'] in va]
if args.make:
    json.dump([dict(query_id=q['query_id'], reviews=q['reviews']) for q in val], open(args.make, 'w'))
    print('wrote', args.make, len(val), 'queries (no item_id, no category)')
gold = {q['query_id']: q['item_id'] for q in val}
for f in args.score:
    rows = list(csv.reader(open(f)))[1:]
    assert len(rows) == len(gold), (len(rows), len(gold))
    r1 = sum(gold[r[0]] == r[1] for r in rows) / len(rows)
    r10 = sum(gold[r[0]] in r[1:11] for r in rows) / len(rows)
    print(f'REHEARSAL {os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}: R@10 {r10:.4f}  R@1 {r1:.4f}  ({len(rows)} queries)')
