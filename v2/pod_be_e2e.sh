#!/usr/bin/env bash
# End-to-end VAL check of a probe bi-encoder (BE) on a rented H100: the 2k val queries go through the WHOLE pipeline as
# an unseen stand-alone file (run_rehearsal.sh / predict.sh of branch claude/project-thread-2gdjz7: BM25 + BE -> stage-1
# fusion -> date-aware cut to 50 -> cross-encoder epoch_02 -> final fusion -> date step), then the lwx listwise reranker
# on the top-20 (final = prior + 0.5 z(listwise)). Only the BE differs from the current pipeline.
#   ARM=mbm bash pod_be_e2e.sh         (after pod_be_probe.sh trained that arm on this pod; token in env or /workspace/.gh_token)
#   ARM=rr01 bash pod_be_e2e.sh        the current BE (needs v2_outputs/dense_val_rr01_model: pulled from the v1.0 release)
#   ARM=mbLx ENS="mbL mbmL" bash pod_be_e2e.sh    two probe BEs as one (sum of the two cosines, be_concat.py; npz files from pod-io)
# log /workspace/logs/be_e2e_<ARM>.log ; lines "REHEARSAL ..." and "BE_E2E_RESULT ..." ; last line "BE_E2E DONE".
# Reference, current BE (rr01) on the same rehearsal: stage 1 .6525 | plain top-50: before date .7230, after .7510 |
# cut .7: before date .7330, after .7460 (.7450 with the fixed date code) | + lwx .7710.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM=<probe arm, e.g. mbm> or ARM=rr01}"
LOG=$W/logs/be_e2e_$ARM.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  export ARM
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (done = BE_E2E DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2      # pod_env.sh changes directory: come back to this checkout
R=$(cd .. && pwd); O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O; P=$W/pred
fail() { echo "BE_E2E FAILED: $* $(date)"; exit 1; }
echo "pod_be_e2e | arm $ARM | $(git log --oneline -1) | $(date)"
if [ ! -d $P/v2 ]; then
  git -C $R fetch -q origin claude/project-thread-2gdjz7 && git -C $R worktree add -f --detach $P FETCH_HEAD > /dev/null || fail "worktree of the predict.sh branch"
fi
echo "pipeline code: $(git -C $P log --oneline -1)"
[ -f $O/cross_epoch02_weights.pt ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "cross-encoder weights"
[ -f $O/fuse_params_final.json ] || cp params/fuse_params_final.json $O/ || fail "final fusion weights"
[ -f $O/lw_lwx/weights.pt ] || python pod_io.py pull lw_lwx/weights.pt || fail "lwx weights"
if [ "$ARM" = rr01 ]; then
  DM=$O/dense_val_rr01_model; DD=$O/dense_val_rr01.npz; S1=$O/fuse_params_probe_ref_rr01.json
  if [ ! -d $DM ]; then
    POD_IO_TAG=v1.0 python pod_io.py pull be_rr01_model.tar || fail "rr01 model from the v1.0 release"
    T=$O/_rr01_tar; rm -rf $T; mkdir -p $T && tar -xf $O/be_rr01_model.tar -C $T || fail "untar rr01 model"
    CFG=$(find $T -name config.json | head -1); [ -n "$CFG" ] || fail "no config.json in be_rr01_model.tar"
    mv "$(dirname "$CFG")" $DM && rm -rf $T $O/be_rr01_model.tar
  fi
elif [ -n "${ENS:-}" ]; then
  # ENS="armA armB [wa wb]": two probe BEs used as one (be_concat.py: weighted sum of the two cosines). ARM names the pair.
  set -- $ENS; A1=$1; A2=$2; WA=${3:-0.5}; WB=${4:-0.5}
  for a in $A1 $A2; do
    until [ -f $O/dense_probe_$a.npz ] || python pod_io.py pull dense_probe_$a.npz; do echo "waiting for dense_probe_$a.npz in pod-io"; sleep 60; done
  done
  DM=$O; DD=$O/dense_probe_$ARM.npz; S1=$O/fuse_params_probe_${ARM}_stage1.json
  Q0=$O/val_as_queries.json; [ -f $Q0 ] || python rehearse_val.py --make $Q0 || fail "val query file"
  mkdir -p $O/pred_reh_${ARM}_cut0
  [ -f $DD ] && [ -f $O/pred_reh_${ARM}_cut0/dense.npz ] || python be_concat.py --a $O/dense_probe_$A1.npz --b $O/dense_probe_$A2.npz --wa $WA --wb $WB \
    --out $DD --queries $Q0 --pred_out $O/pred_reh_${ARM}_cut0/dense.npz || fail "be_concat"
  [ -f $O/bm25_topk.npz ] || python pod_fetch_backup.py bm25_topk.npz || fail "bm25_topk.npz"
  [ -f $S1 ] || python fuse.py --mode val --dense $DD --params $S1 > $O/probe_${ARM}_alone.log 2>&1 || { tail -5 $O/probe_${ARM}_alone.log; fail "stage-1 fusion of the pair"; }
  echo "BE_E2E pair $A1 + $A2 ($WA/$WB) | BM25 + pair:"; grep -E "inv-softmax|^BEST|^FUNNEL" $O/probe_${ARM}_alone.log | cut -c1-330
  python pod_io.py push $S1 $O/probe_${ARM}_alone.log || true
else
  DM=$O/dense_probe_${ARM}_model; DD=$O/dense_probe_$ARM.npz; S1=$O/fuse_params_probe_${ARM}_stage1.json
  if [ ! -d $DM ] && [ -f $DD ]; then      # arm trained on another pod: embeddings are enough (queries looked up by id), no model needed
    DM=$O; Q0=$O/val_as_queries.json; [ -f $Q0 ] || python rehearse_val.py --make $Q0 || fail "val query file"
    mkdir -p $O/pred_reh_${ARM}_cut0
    python - <<PY || fail "dense.npz from the probe embeddings"
import json, numpy as np
from common import load_all
_, train, _ = load_all(); row = {q['query_id']: i for i, q in enumerate(train)}
d = np.load("$DD"); rows = np.array([row[q['query_id']] for q in json.load(open("$Q0"))])
np.savez("$O/pred_reh_${ARM}_cut0/dense.npz", doc_emb=d['doc_emb'], test_emb=d['train_emb'][rows])
PY
  fi
fi
[ -d $DM ] && [ -f $DD ] && [ -f $S1 ] || fail "missing one of $DM $DD $S1 (train the arm with pod_be_probe.sh first)"
ls $DM | head -20
cd $P/v2
ROOT_O=$O TAG=reh_$ARM DENSE_MODEL=$DM DENSE_DOC=$DD STAGE1_PARAMS=$S1 CROSS_CKPT=$O/cross_epoch02_weights.pt bash run_rehearsal.sh 2>&1 \
  | grep -vE "it/s\]|s/it\]|^\s*$" || true
B=$O/pred_reh_${ARM}_cut07; Q=$O/val_as_queries.json
[ -f $B/submission.csv ] || fail "rehearsal (no $B/submission.csv)"
echo "== lwx on the top-20 of the cut-.7 ranking $(date)"
QUERIES=$Q OUT_DIR=$B python era_rerank.py --union $B/union_final.npz --mode test --queries $Q --known 1 --known_feat median --lam 1.0 \
  --lam_known 1.0 --era_cal 1 --holdout_val 1 --era_out $B/era --dump $B/era_dump.npz --out $B/submission_dumpcheck.csv 2>&1 \
  | grep -E "^ERA|wrote|Traceback|Error"
[ -f $B/era_dump.npz ] || fail "date-step dump"
cmp -s $B/submission.csv $B/submission_dumpcheck.csv && echo "dump ranking == rehearsal ranking" || echo "WARNING: dump ranking differs from the rehearsal file"
cd $V2
[ -f $B/lwx_scores.npz ] || QUERIES=$Q python listwise_rerank.py --tag lwx --score_dump $B/era_dump.npz --score_out $B/lwx_scores.npz \
  --score_k 20 --eval_perms 2 2>&1 | grep -E "^LW|Traceback|Error|assert" | tail -8
[ -f $B/lwx_scores.npz ] || fail "lwx scoring"
ARM=$ARM B=$B Q=$Q python - <<'PY'
import json, os, numpy as np
from common import load_all
cat, train, _ = load_all()
B, Q, arm = os.environ['B'], os.environ['Q'], os.environ['ARM']
qs = json.load(open(Q)); gold_id = {q['query_id']: q['item_id'] for q in train}; idx = {c['item_id']: i for i, c in enumerate(cat)}
D = np.load(B + '/era_dump.npz'); S = np.load(B + '/lwx_scores.npz')
gold = np.array([idx[gold_id[qs[q]['query_id']]] for q in D['qidx']])
o = np.argsort(-D['score'], 1); C = np.take_along_axis(D['cands'], o, 1); Pr = np.take_along_axis(D['score'], o, 1).astype(np.float64)
kn = np.take_along_axis(D['known'], o, 1)
K = S['cands'].shape[1]; assert (C[:, :K] == S['cands']).all() and (D['qidx'] == S['qidx']).all()
lw = S['listwise'].astype(np.float64); z = (lw - lw.mean(1, keepdims=True)) / (lw.std(1, keepdims=True) + 1e-9)
r = lambda k: (C[:, :k] == gold[:, None]).any(1).mean()
print(f'BE_E2E_RESULT {arm} before lwx: R@1 {r(1):.4f} R@10 {r(10):.4f} | gold in top-20 {r(20):.4f} top-35 {r(35):.4f} top-50 {r(50):.4f} '
      f'| train products in the top-10 {kn[:, :10].mean():.3f}')
for w in (0.3, 0.5, 0.7):
    F = Pr[:, :K] + w * z; fo = np.argsort(-F, 1, kind='stable'); T = np.take_along_axis(C[:, :K], fo, 1)
    print(f'BE_E2E_RESULT {arm} + lwx w{w}: R@1 {(T[:, 0] == gold).mean():.4f} R@10 {(T[:, :10] == gold[:, None]).any(1).mean():.4f}')
np.savez(B + '/e2e_gold.npz', gold=gold)
PY
cp $LOG $O/be_e2e_$ARM.log
python pod_io.py push $B/era_dump.npz $B/lwx_scores.npz $B/union_final.npz $B/test_cross.npz $B/test_cands.npz $B/e2e_gold.npz $O/be_e2e_$ARM.log \
  || echo "WARNING: push of the end-to-end files failed"
echo "BE_E2E DONE $(date)"
