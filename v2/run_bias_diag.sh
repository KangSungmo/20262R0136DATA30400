#!/usr/bin/env bash
# CPU only (~20-30 min). Can the different biases of the CE versions / signals be combined in the fusion?
#   cd v2 && nohup bash run_bias_diag.sh > ~/SageMaker/logs/bias_diag.log 2>&1 &
# Needs in v2_outputs: bm25_topk.npz dense_val.npz val_cross.npz test_cross.npz val_cross_ce_r1.npz val_cross_ce_r2.npz
#                      ce_r1/negs.npz ; v2/fuse_bias.py (= this branch's fuse.py) and v2/bias_diag.py
# Writes only new files: v2_outputs/union_val_bias_*.npz, bias_diag_hits.json. Ends with RUN_BIAS_DIAG DONE.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bias.py}
ls -l $O/bm25_topk.npz $O/dense_val.npz $O/val_cross.npz $O/test_cross.npz $O/val_cross_ce_r1.npz $O/val_cross_ce_r2.npz \
  $O/ce_r1/negs.npz $FUSE bias_diag.py era_rerank.py
echo "== 1/2 fusion diagnostics $(date)"
python -u $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 --bias_diag 1 \
  --params $O/fuse_params_bias_unused.json \
  --ce old=$O/val_cross.npz ce_r1=$O/val_cross_ce_r1.npz ce_r2=$O/val_cross_ce_r2.npz ${CE_EXTRA:-} \
  --negs $O/ce_r1/negs.npz --negs_name ce_r1 2>&1 | grep --line-buffered -E "^BIAS|Traceback|Error|assert|File "
echo "== 2/2 does the gain survive the date rerank? (kde, as the pipeline; read the 1.0: column) $(date)"
for U in $O/union_val_bias_*.npz; do
  echo "ERA_ON $(basename $U .npz | sed 's/union_val_bias_//')"
  python era_rerank.py --union $U --mode val --known_feat kde --era_out $O/era_bias_tmp 2>&1 | grep -E "^ERA val" || true
done
echo "RUN_BIAS_DIAG DONE $(date)"
