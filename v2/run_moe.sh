#!/usr/bin/env bash
# Category experts / top-10 boundary loss on frozen cross-encoder pair vectors (experiments E0-E4, see moe_train.py).
#   bash v2/job.sh moe bash run_moe.sh          # everything below, ~2.5-3 h GPU (L4), resumable
# Needs in v2_outputs/: bm25_topk.npz, dense_val.npz, val_cross.npz, test_cross.npz, and the cross weights
# (CROSS_CKPT, default ../v2_outputs/cross_epoch02_weights.pt). Every step skips files that already exist.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
CROSS_CKPT=${CROSS_CKPT:-$O/cross_epoch02_weights.pt}
K=${K:-30}
# VAL_CANDS: the val top-50 the cross-encoder sees. Default = main fused top-50. After B1 (boundary reranker) wins:
#   VAL_CANDS=$O/val_cands_attn_b1m.npz VT=_b1m K=50 bash v2/job.sh moe_b1 bash run_moe.sh
# (train lists stay fused top-K: the reranker was trained on those train queries, its train ranking is contaminated;
#  the train vectors and gate are reused, only the val vectors are new; heads are retrained in minutes)
VAL_CANDS=${VAL_CANDS:-$O/val_cross.npz}
VT=${VT:-}
V=$O/val_cross_vec$VT.npz
python -c "import sklearn" 2>/dev/null || python -m pip install -q scikit-learn
ls -l $O/bm25_topk.npz $O/dense_val.npz $O/val_cross.npz $O/test_cross.npz $CROSS_CKPT

echo "== 1/5 train candidates + category gate (CPU, ~10 min) $(date)"
[ -f $O/union_train.npz ] || python train_union.py --dense $O/dense_val.npz --out $O/union_train.npz
[ -f $O/moe_gate.npz ] && [ -f $O/train_cands_top$K.npz ] || python moe_prep.py --k $K | tee $O/moe_prep.log

echo "== 2/5 val pair vectors: 2k x 50 (GPU, ~20 min) $(date)"
[ -f $V ] || python cross_rerank.py --cands $VAL_CANDS --topn 50 --ckpt $CROSS_CKPT --save_vec 1 --out $V

echo "== 3/5 train pair vectors: 18k x $K (GPU, ~2 h) $(date)"
[ -f $O/train_cross_top$K.npz ] || python cross_rerank.py --cands $O/train_cands_top$K.npz --topn $K \
  --ckpt $CROSS_CKPT --save_vec 1 --out $O/train_cross_top$K.npz

echo "== 4/5 heads E0-E4 (minutes) $(date)"
python moe_train.py --train $O/train_cross_top$K.npz --val $V --ckpt $CROSS_CKPT --tag moe$VT
python moe_train.py --train $O/train_cross_top$K.npz --val $V --ckpt $CROSS_CKPT --tag moe_lr3$VT \
  --lr_head 1e-3 --lr 3e-3   # same, 10x / 3x learning rates (is 1e-4 too timid for the head?)
python moe_train.py --train $O/train_cross_top$K.npz --val $V --ckpt $CROSS_CKPT --tag moe_sig$VT \
  --loss sigmoid --exps E1 E2 E3 E4   # sigmoid boundary loss: focus on golds near place 10
python moe_train.py --train $O/train_cross_top$K.npz --val $V --ckpt $CROSS_CKPT --tag moe_deep$VT \
  --depth 3 --hidden 512 --dropout 0.1 --exps E2 E3   # deeper MLP / experts: does more capacity help or overfit?

echo "== 5/5 final fusion on val: head score REPLACES the cross score (test rows keep the main cross, as a stand-in) $(date)"
for T in moe$VT moe_lr3$VT moe_sig$VT moe_deep$VT; do for E in E0 E1 E2 E3 E4; do
  [ -f $O/val_${T}_$E.npz ] || continue
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_${T}_$E.npz $O/test_cross.npz \
    --params $O/fuse_params_final_${T}_$E.json > $O/fuse_${T}_$E.log 2>&1
done; done
echo "== RESULTS (main final val R@10 = 0.731, CE alone = 0.7005)"
for T in moe$VT moe_lr3$VT moe_sig$VT moe_deep$VT; do
  [ -f $O/$T/train.log ] || continue
  grep -E "^\[(train|val)\]|BEST" $O/$T/train.log | tail -7
  for E in E0 E1 E2 E3 E4; do
    [ -f $O/fuse_params_final_${T}_$E.json ] && python -c "import json;p=json.load(open('$O/fuse_params_final_${T}_$E.json'));print('MOE_FINAL $T $E val R@10', p['val_recall10'], p['names'], p['w'])"
  done
done
echo "MOE DONE $(date)"
