#!/usr/bin/env bash
# VAL check: the whole pipeline at candidate width 100 instead of 50, with the large cross-encoder (CE) over all 100.
# Today 50 candidates are cut from the stage-1 top-100 (date-aware cut) before any cross-encoder reads them; on val the
# gold is in the stage-1 top-100 for .9675 of the queries but in the 50 for .9285 (78 of 2,000 golds are cut here).
# This run keeps all 100: cross-encoder epoch_02 on 100 -> final fusion -> date step over 100 -> large CE over 100
# (ce_gate.py: prior + W * sd * z(CE)) -> top-10. Scores of the 50-wide run of the same arm are reused, so only the new
# pairs are scored (about 100k pairs for each cross-encoder).
#   ARM=mbL5 CE="ceL:joe32140/ModernBERT-large-msmarco" bash pod_top100.sh
# Needs the 50-wide val run of the arm on this pod or in pod-io (pod_be_e2e.sh, pod_gate.sh):
#   pred_reh_<ARM>_cut0/{bm25_topk,dense}.npz  pred_reh_<ARM>_cut07/{test_cross,e2e_gold,<tag>_top50_scores}.npz
# log /workspace/logs/top100_<ARM>_<tag>.log ; lines TOP100_RESULT / CE_GATE_FINAL ; last line "TOP100 DONE". Val only.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM (BE arm with a finished 50-wide val run)}"; : "${CE:?set CE=tag:backbone}"
TAG=${CE%%:*}; BACKBONE=${CE#*:}
LOG=$W/logs/top100_${ARM}_$TAG.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export ARM CE
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = TOP100 DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
R=$(cd .. && pwd); O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O; PRD=${PRED_TREE:-$W/pred}
fail() { echo "TOP100 FAILED: $* $(date)"; exit 1; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
echo "pod_top100 | arm $ARM | large CE $TAG ($BACKBONE) | $(git log --oneline -1) | $(date)"
[ -d $PRD/v2 ] || { git -C $R fetch -q origin claude/project-thread-2gdjz7 && git -C $R worktree add -f --detach $PRD FETCH_HEAD > /dev/null; } || fail "worktree of the predict.sh branch"
B0=$O/pred_reh_${ARM}_cut0; B7=$O/pred_reh_${ARM}_cut07; N=reh_${ARM}_t100; B=$O/pred_$N; Q=$O/val_as_queries.json
mkdir -p $B0 $B7 $B
for f in pred_reh_${ARM}_cut0/bm25_topk.npz pred_reh_${ARM}_cut0/dense.npz pred_reh_${ARM}_cut07/test_cross.npz pred_reh_${ARM}_cut07/e2e_gold.npz \
         pred_reh_${ARM}_cut07/${TAG}_top50_scores.npz fuse_params_probe_${ARM}_stage1.json; do
  [ -f $O/$f ] || python pod_io.py pull $f || fail "missing $f (50-wide val run of arm $ARM)"
done
[ -f $Q ] || python rehearse_val.py --make $Q || fail "val query file"
[ -f $O/cross_epoch02_weights.pt ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "cross-encoder weights"
[ -f $O/fuse_params_final.json ] || cp params/fuse_params_final.json $O/ || fail "final fusion weights"
[ -f $O/$TAG/weights.pt ] || python pod_io.py pull $TAG/weights.pt || fail "weights of the CE $TAG"
DD=$O/dense_probe_$ARM.npz; [ -f $DD ] || DD=""            # predict.sh reads dense.npz of its folder; these two only have to exist
DM=$O/dense_probe_${ARM}_model; [ -d $DM ] || DM=$O
for f in bm25_topk.npz dense.npz; do [ -f $B/$f ] || cp $B0/$f $B/$f || fail "copy $f"; done
ERA="--known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 --topk 100"
echo "== pipeline at width 100: stage-1 top-100, cross-encoder epoch_02 on 100 (50 reused), final fusion, date step over 100 $(date)"
( cd $PRD/v2 && QUERIES=$Q ROOT_O=$O NAME=$N TOPN=100 LAM_CUT=0 HOLDOUT_VAL=1 CROSS_REUSE=$B7/test_cross.npz DENSE_MODEL=$DM DENSE_DOC=$DD \
    STAGE1_PARAMS=$O/fuse_params_probe_${ARM}_stage1.json CROSS_CKPT=$O/cross_epoch02_weights.pt ERA_ARGS="$ERA" bash predict.sh 2>&1 \
    | grep --line-buffered -vE "it/s\]|s/it\]|^\s*$" | awk '!/pairs\/s/ || NR%10==0' ) || true
[ -f $B/submission.csv ] || fail "predict.sh at width 100 (no $B/submission.csv)"
( cd $PRD/v2 && python rehearse_val.py --score $B/submission_stage1.csv $B/submission_noera.csv $B/submission.csv 2>&1 | tail -6 | sed 's/^/TOP100_RESULT /' ) || true
( cd $PRD/v2 && QUERIES=$Q OUT_DIR=$B python era_rerank.py --union $B/union_final.npz --mode test --queries $Q $ERA --holdout_val 1 \
    --era_out $B/era --dump $B/era_dump.npz --out $B/submission_dumpcheck.csv 2>&1 | grep -E "^ERA|wrote|Traceback|Error" ) || true
[ -f $B/era_dump.npz ] || fail "date-step dump"
cmp -s $B/submission.csv $B/submission_dumpcheck.csv && echo "dump ranking == pipeline ranking" || echo "WARNING: dump ranking differs from the pipeline file"
cp $B7/e2e_gold.npz $B/e2e_gold.npz
python - <<PY || fail "the dump does not hold 100 candidates of the same queries"
import numpy as np
D = np.load("$B/era_dump.npz"); D5 = np.load("$B7/era_dump.npz") if __import__('os').path.exists("$B7/era_dump.npz") else None
g = np.load("$B/e2e_gold.npz")['gold']
assert D['cands'].shape[1] == 100, D['cands'].shape
print('TOP100_RESULT gold among the 100 candidates', round(float((D['cands'] == g[:, None]).any(1).mean()), 4))
if D5 is not None:
    assert (D5['qidx'] == D['qidx']).all()
    print('TOP100_RESULT gold among the 50 of the 50-wide run', round(float((D5['cands'] == g[:, None]).any(1).mean()), 4),
          '| candidates of the 50-wide run that are among the 100:', round(float(np.mean([len(set(a) & set(b)) for a, b in zip(D5['cands'].tolist(), D['cands'].tolist())])), 2))
PY
echo "== large CE $TAG on the 100 candidates (the 50 of the 50-wide run are reused) $(date)"
python ce_end.py cands --dump $B/era_dump.npz --k 100 --out $B/top100_cands.npz || fail "candidates file"
SC=$B/${TAG}_top100_scores.npz
[ -f $SC ] || QUERIES=$Q python cross_rerank.py --cands $B/top100_cands.npz --topn 100 --ckpt $O/$TAG/weights.pt --backbone $BACKBONE --max_len 1024 \
  --bs ${SCORE_BS:-32} --reuse $B7/${TAG}_top50_scores.npz --out $SC 2>&1 | grep --line-buffered -E "pairs to score|pairs left|pairs/s|saved|Traceback|Error" | awk 'NR<4 || NR%40==0'
[ -f $SC ] || fail "scoring the 100 candidates with $TAG"
push $B/era_dump.npz $SC $B/e2e_gold.npz $B/test_cross.npz
for GWT in ${GW:-0.5 0.75 1.0}; do
  python ce_gate.py gate --dump $B/era_dump.npz --ce $SC --w $GWT --match_share 0 --out $B/gate_${TAG}_w$GWT.npz | grep -E "^CE_GATE" | sed "s/^/[W $GWT] /" || fail "gate"
  QUERIES=$Q python ce_gate.py final --dump $B/era_dump.npz --gated $B/gate_${TAG}_w$GWT.npz --gold $B/e2e_gold.npz --out $B/sub_gate_w$GWT.csv \
    | grep -E "^CE_GATE_FINAL" | sed "s/^/[W $GWT] /" || fail "gate result"
done
cp $LOG $O/$(basename $LOG) 2> /dev/null && push $O/$(basename $LOG)
echo "TOP100 DONE $(date)"
