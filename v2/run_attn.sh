#!/usr/bin/env bash
# Reranker experiments A0 / A1 / A3 (design doc "아이디어 1"). Run AFTER run_all.sh has finished on the same
# instance (needs bm25_topk.npz, dense_val.npz, dense_full.npz, dense_val_model/, val_cross.npz, test_cross.npz).
#   STEP=a0 bash v2/run_attn.sh    # CPU only, ~5 min: funnel recall@k of the fused ranking + union files
#   STEP=a1 bash v2/run_attn.sh    # GPU: cross-encoder on val top-100 instead of top-50 (reuses the top-50 scores)
#   STEP=dense bash v2/run_attn.sh # GPU ~1.2 h: re-train dense_val with weight saving (old runs saved only embeddings)
#   STEP=a3 bash v2/run_attn.sh    # GPU: token features + attention reranker (5-fold on val) + cross on its top-50
#   STEP=a3x bash v2/run_attn.sh   # CPU, after a3: also use the reranker score as a 4th fused signal (val)
#   STEP=a4 TAG=a4 bash v2/run_attn.sh  # GPU ~1 h: ONE reranker trained on the 18k split-train queries (standalone
#                                       # score, notebook negatives), evaluated on all of val, + 4th fused signal
#   STEP=b1 TAG=b1 bash v2/run_attn.sh  # GPU ~40 min (after a4: reuses union_train + its features): reranker trained
#                                       # with the top-50 BOUNDARY loss (residual on fused, g bounded), then cross on its
#                                       # val top-50 (new pairs only) and the final val fuse. Val only; test cross later.
# Every step skips files that already exist, so it can be re-run after a stop. Never run two GPU jobs at once.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
STEP=${STEP:-a0}
MODEL_DIR=${MODEL_DIR:-$O/dense_val_model}   # dense model for token features (must not have seen the val queries)
CROSS_CKPT=${CROSS_CKPT:-}                    # cross-encoder weights (auto-detected under data304_outputs/ if empty)
CK=${CROSS_CKPT:+--ckpt $CROSS_CKPT}
TAG=${TAG:-a3}
# ATTN_ARGS: extra attn_rerank.py options, e.g. ATTN_ARGS="--lr 1e-4 --epochs 3 --gmax 1.0 --rand 24" (use a new TAG)
P=$O/fuse_params_attn_stage1.json   # separate params file: never touches the main run's json

if [ "$STEP" = a0 ]; then
  python fuse.py --mode val --dense $O/dense_val.npz --params $P --save_union $O/union_val.npz --save_cands 100 \
    --cands_tag _top100 | tee $O/a0_funnel.log
  python fuse.py --mode test --dense $O/dense_full.npz --params $P --out $O/submission_stage1_attncheck.csv \
    --save_union $O/union_test.npz --save_cands 100 --cands_tag _top100
  grep FUNNEL $O/a0_funnel.log
fi

if [ "$STEP" = a1 ]; then
  # val only (2k x 50 new pairs, ~25 min). Test top-100 would be ~1M new pairs (~3 h): only if A1 wins.
  # The test file is the main top-50 one; in val mode it only enters the inverted-softmax normalisation.
  [ -f $O/val_cross_top100.npz ]  || python cross_rerank.py --cands $O/val_cands_top100.npz  --topn 100 $CK \
    --reuse $O/val_cross.npz  --out $O/val_cross_top100.npz
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_top100.npz $O/test_cross.npz \
    --params $O/fuse_params_final_top100.json | tee $O/a1.log
  python -c "import json;print('A1 final val R@10: top-50 cross (main)', json.load(open('$O/fuse_params_final.json'))['val_recall10'], '| top-100 cross', json.load(open('$O/fuse_params_final_top100.json'))['val_recall10'])"
fi

if [ "$STEP" = dense ]; then
  [ -d $O/dense_val_w_model ] || python dense_train.py --mode val --tag val_w
fi

if [ "$STEP" = a3 ]; then
  [ -f $O/attn_feats/meta.json ] || python attn_features.py --model_dir $MODEL_DIR \
    --union $O/union_val.npz $O/union_test.npz --out_dir $O/attn_feats
  python attn_rerank.py --val_union $O/union_val.npz --test_union $O/union_test.npz --feats $O/attn_feats \
    --tag $TAG ${ATTN_ARGS:-} | tee -a $O/a3_$TAG.log
  # end-to-end on val: cross on the reranker's top-50 (pairs already scored in A1/top-50 are reused)
  REUSE=$O/val_cross.npz; [ -f $O/val_cross_top100.npz ] && REUSE=$O/val_cross_top100.npz
  [ -f $O/val_cross_attn_$TAG.npz ] || python cross_rerank.py --cands $O/val_cands_attn_$TAG.npz --topn 50 $CK \
    --reuse $REUSE --out $O/val_cross_attn_$TAG.npz
  # test cross = the main run's top-50 file, so the only difference from fuse_params_final.json is the val top-50
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_attn_$TAG.npz $O/test_cross.npz \
    --params $O/fuse_params_final_attn_$TAG.json | tee $O/a3_${TAG}_final.log
  python -c "import json;print('A3 final val R@10 with attention reranker top-50:', json.load(open('$O/fuse_params_final_attn_$TAG.json'))['val_recall10'])"
fi

if [ "$STEP" = a3x ]; then
  # reranker score g (val: out-of-fold) as one more signal next to BM25 / dense / cross
  python attn_feat.py --union $O/union_val.npz  --scores $O/attn_$TAG/val_scores.npz  --out $O/val_attn_$TAG.npz
  python attn_feat.py --union $O/union_test.npz --scores $O/attn_$TAG/test_scores.npz --out $O/test_attn_$TAG.npz
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_attn_$TAG.npz $O/test_cross.npz \
    --attn $O/val_attn_$TAG.npz $O/test_attn_$TAG.npz --params $O/fuse_params_final_attn4_$TAG.json | tee $O/a3x_${TAG}.log
  python -c "import json;p=json.load(open('$O/fuse_params_final_attn4_$TAG.json'));print('A3x final val R@10 (reranker top-50 + reranker score fused):', p['val_recall10'], p['names'], p['w'])"
fi

if [ "$STEP" = a4 ]; then
  # 1) candidate union + fused base for the 18k split-train queries (CPU, same recipe as union_val)
  [ -f $O/union_train.npz ] || python train_union.py --dense $O/dense_val.npz --out $O/union_train.npz
  # 2) their token features with the SAME model and PCA as attn_feats (pca.npz / doc_tok.npy are reused)
  [ -f $O/attn_feats/union_train_qtok.npy ] || python attn_features.py --model_dir $MODEL_DIR \
    --union $O/union_train.npz --out_dir $O/attn_feats
  # 3) one reranker on train only; every val query is held out (--folds 1); test = that model
  python attn_rerank.py --val_union $O/union_val.npz --test_union $O/union_test.npz --train_union $O/union_train.npz \
    --feats $O/attn_feats --tag $TAG --folds 1 --epochs 3 --lr 3e-4 --standalone 1 --neg notebook ${ATTN_ARGS:-} \
    | tee -a $O/a4_$TAG.log
  # 4) reranker score as a 4th signal next to BM25 / dense / cross, cross on the MAIN top-50 (same as test: no new cross)
  python attn_feat.py --union $O/union_val.npz  --scores $O/attn_$TAG/val_scores.npz  --out $O/val_attn_$TAG.npz
  python attn_feat.py --union $O/union_test.npz --scores $O/attn_$TAG/test_scores.npz --out $O/test_attn_$TAG.npz
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz \
    --attn $O/val_attn_$TAG.npz $O/test_attn_$TAG.npz --funnel 1 --cands_tag _attn4m_$TAG --params $O/fuse_params_final_attn4m_$TAG.json \
    | tee $O/a4x_${TAG}.log
  python -c "import json;p=json.load(open('$O/fuse_params_final_attn4m_$TAG.json'));print('A4 final val R@10 (main top-50 cross + reranker score fused):', p['val_recall10'], p['names'], p['w'], '| main 0.731')"
fi

if [ "$STEP" = b1 ]; then
  [ -f $O/attn_feats/union_train_qtok.npy ] || { echo "run STEP=a4 first (union_train + its features)"; exit 1; }
  python attn_rerank.py --val_union $O/union_val.npz --test_union $O/union_test.npz --train_union $O/union_train.npz \
    --feats $O/attn_feats --tag $TAG --folds 1 --epochs 3 --lr 3e-4 --loss topk --topk_k 50 --topk_match ${TOPK_MATCH:-0.875} --gmax 2.0 --bs 4 \
    ${ATTN_ARGS:-} | tee -a $O/b1_$TAG.log
  # did more golds get into the top-50 the cross-encoder sees? (base = fused BM25+dense: @50 .875)
  REUSE=$O/val_cross.npz; [ -f $O/val_cross_top100.npz ] && REUSE=$O/val_cross_top100.npz
  [ -f $O/val_cross_attn_$TAG.npz ] || python cross_rerank.py --cands $O/val_cands_attn_$TAG.npz --topn 50 $CK \
    --reuse $REUSE --out $O/val_cross_attn_$TAG.npz
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_attn_$TAG.npz $O/test_cross.npz \
    --cands_tag _b1_$TAG --params $O/fuse_params_final_attn_$TAG.json | tee $O/b1_${TAG}_final.log
  python -c "import json;print('B1 final val R@10 (cross on boundary-reranker top-50):', json.load(open('$O/fuse_params_final_attn_$TAG.json'))['val_recall10'], '| main 0.731 | A1 top-100 0.7355')"
fi
