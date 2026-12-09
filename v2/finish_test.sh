#!/usr/bin/env bash
# After the sharded test cross-encoder run: merge the shards, then run_all.sh step 5 (final fusion) -> submission_final.csv
#   bash v2/job.sh final bash finish_test.sh        (from the repo root; needs both shard files in v2_outputs/)
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ls -l $O/test_cross_shard0of2.npz $O/test_cross_shard1of2.npz
[ -f $O/test_cross.npz ] || python cross_merge.py --out $O/test_cross.npz $O/test_cross_shard0of2.npz $O/test_cross_shard1of2.npz
python fuse.py --mode val  --dense $O/dense_val.npz  --cross $O/val_cross.npz $O/test_cross.npz --params $O/fuse_params_final.json
python fuse.py --mode test --dense $O/dense_full.npz --cross $O/test_cross.npz --params $O/fuse_params_final.json \
  --out $O/submission_final.csv
python -c "import json;p=json.load(open('$O/fuse_params_final.json'));print('FINAL val R@10', p['val_recall10'], 'weights', p['names'], p['w'], 'a', p['a'], 't', p['t'])"
wc -l $O/submission_final.csv
