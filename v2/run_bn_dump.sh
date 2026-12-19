#!/usr/bin/env bash
# CPU only (~3-5 min). Bottleneck dump of the FINAL val pipeline (BM25 + dense_val + CE top-50 + inv-softmax,
# fixed final params): per-query gold rank under every signal, top-100 lists with every signal, item hub
# statistics, product neighbours, test top-10. Output: ~/SageMaker/bn_dump.npz (analysed offline).
#   cd v2 && nohup bash run_bn_dump.sh > ~/SageMaker/logs/bn_dump.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
ls -l $O/bm25_topk.npz $O/dense_val.npz $O/val_cross.npz $O/test_cross.npz $O/fuse_params_final.json $FUSE
cat $O/fuse_params_final.json
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz \
  --params $O/fuse_params_bn_scratch.json --bn_fixed $O/fuse_params_final.json --bn_dump $HOME/SageMaker/bn_dump.npz
ls -l $HOME/SageMaker/bn_dump.npz
echo "RUN_BN_DUMP DONE $(date)"
