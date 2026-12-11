#!/usr/bin/env bash
# CPU only (~5 min). How many CE pairs of the FINAL pipeline's test candidates (rr01 BE + era-aware cut) are already
# scored in v2_outputs/test_cross.npz (old CE, old candidate lists)?  -> how much CE time CROSS_REUSE saves on test.
#   cd v2 && nohup bash run_overlap.sh > ~/SageMaker/logs/overlap.log 2>&1 &      (ends RUN_OVERLAP DONE)
# Writes only into v2_outputs/overlap_tmp/.
set -euo pipefail
cd "$(dirname "$0")"
O=$(cd ${OUT_DIR:-../v2_outputs} && pwd)
FUSE=${FUSE:-fuse_bias.py}
DENSE=${DENSE:-$O/dense_val_rr01.npz}
S1=${S1:-$O/fuse_params_rr01_stage1.json}
T=$O/overlap_tmp; mkdir -p $T
ls -l $O/bm25_topk.npz $DENSE $S1 $O/test_cross.npz $FUSE era_rerank.py
ln -sf $O/bm25_topk.npz $T/bm25_topk.npz
echo "== stage-1 fusion on the test queries (as predict.sh step 3) $(date)"
[ -f $T/union_stage1.npz ] || OUT_DIR=$T python $FUSE --mode test --dense $DENSE --params $S1 --save_cands 50 \
  --save_union $T/union_stage1.npz --out $T/submission_stage1.csv | tail -2
echo "== era-aware cut (pool 100, lam 0.7, kde) $(date)"
[ -f $T/test_cands_cut.npz ] || OUT_DIR=$T python era_rerank.py --union $T/union_stage1.npz --mode test --known 1 --known_feat kde \
  --cut_out $T/test_cands_cut.npz --pool 100 --topk 50 --lam_cut 0.7 --cut_era kde --era_out $T/era_cut 2>&1 | grep -E "^ERA|wrote|Traceback|Error" || true
python - <<PY
import numpy as np
old = np.load('$O/test_cross.npz')
have = {}
for q, c in zip(old['qidx'], old['cands']):
    have.setdefault(int(q), set()).update(int(x) for x in c)
for name in ('test_cands.npz', 'test_cands_cut.npz'):
    z = np.load('$T/' + name)
    tot = hit = 0
    per = []
    for q, c in zip(z['qidx'], z['cands']):
        h = len(have.get(int(q), set()) & set(int(x) for x in c)); hit += h; tot += len(c); per.append(h / len(c))
    per = np.array(per)
    print(f'OVERLAP {name:20s} pairs {tot} | already scored by the old CE {hit / tot:.4f} | new pairs {tot - hit} '
          f'({(tot - hit) / tot:.1%} of a full run, about {4.7 * (tot - hit) / tot:.1f} h at 4.7 h per full run) | '
          f'queries with >=90% reuse {np.mean(per >= 0.9):.3f}')
PY
echo "RUN_OVERLAP DONE $(date)"
