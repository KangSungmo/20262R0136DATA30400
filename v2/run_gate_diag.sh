#!/usr/bin/env bash
# CPU only. Can per-query fuse weights (chosen by CE confidence) beat one global weight set?
#  oracle ceiling over 5 presets, R@10 by confidence quartile, 2-fold CV decision stump.
#   cd v2 && nohup bash run_gate_diag.sh > ~/SageMaker/logs/gate.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_gate.py}
ls -l $O/val_cross.npz $O/test_cross.npz $O/dense_val.npz $FUSE
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
  --gate_diag 1 --params $O/fuse_params_gate_main.json
echo "GATE_DIAG DONE $(date)"
