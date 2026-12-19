#!/usr/bin/env bash
# INFERENCE ONLY: released weights -> the submission file of the submitted system (Kaggle public 0.90341).
#
#   bash reproduce_inference.sh
#
# What it does:
#   1  pip install -r requirements.txt
#   2  v2/fetch_final.sh: the 16 released weight files (9.1 GB, GitHub release v1.0), sha256-checked -> v2_outputs/
#   3  v2/pod_test_large.sh with the settings of the submitted file (all ten stages of REPRODUCE.md section F0)
#   4  waits for the run, then compares the result with the submitted file
# Needs: one CUDA GPU with 80 GB (NVIDIA H100: about 3 h), internet (GitHub release, Hugging Face hub).
# The run itself goes on in the background: if this script is interrupted, start it again and it waits for the same run
# or continues it (a finished stage is skipped).
#
# Env (all optional):
#   QUERIES_FILE=/abs/path/queries.json   another query file in the format of test_queries.json
#   W=<folder>       logs (default <repo>/run)            OUT_DIR=<folder>  weights and results (default <repo>/v2_outputs)
#   SKIP_PIP=1       do not run pip                        SKIP_FETCH=1      use the weights that are already in OUT_DIR
#   BE_TRAIN="mbL5 mbmL5"   train the two bi-encoders first (reproduce_train.sh sets it); default none = released ones
#   STAGES="..."     a subset of the stages of the driver (default: be predict seen gate lwl time seenrank)
#
# No GPU? `bash reproduce_check.sh` re-runs the last four stages on the stored scores on a CPU in about two minutes
# and checks that the submitted file comes out byte for byte.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd); cd "$R"
W=${W:-$R/run}; mkdir -p "$W/logs"; W=$(cd "$W" && pwd)
O=${OUT_DIR:-$R/v2_outputs}; mkdir -p "$O"; O=$(cd "$O" && pwd); export OUT_DIR=$O
ARM=x_mbL5_mbmL5
LOG=$W/logs/test_large_$ARM.log
FINAL=$O/submission_${ARM}_gate_ceLrtta_w1.0_lwLn_w1.0_time0.30_r2r0.75d50_metaplus1.5_matched.csv
SUBMITTED_SHA=01da8744af001b4888dbb1ff99035edeb5d6fdda9a14e799a6cde7789c70c698
STAGES=${STAGES:-be predict seen gate lwl time seenrank}

wait_log() {   # <log> <last line of a good run> <line of a failed run> <script name>
  echo "waiting for \"$2\" in $1      (watch: tail -f $1)"
  local n=0
  while :; do
    if grep -q "$3" "$1" 2> /dev/null; then grep "$3" "$1" | tail -3; echo "the run failed: see $1"; exit 1; fi
    if grep -q "$2" "$1" 2> /dev/null; then return 0; fi
    n=$((n + 1))
    if [ $n -gt 4 ] && ! pgrep -f "$4" > /dev/null; then
      grep -q "$2" "$1" 2> /dev/null && return 0
      tail -5 "$1" 2> /dev/null || true; echo "the run ended without its last line: see $1"; exit 1
    fi
    sleep "${POLL:-30}"
  done
}

echo "== reproduce_inference | weights and results: $O | logs: $W/logs | $(date)"
[ "${SKIP_PIP:-0}" = 1 ] || pip install -r requirements.txt
[ "${SKIP_FETCH:-0}" = 1 ] || bash v2/fetch_final.sh

if pgrep -f "pod_test_large.sh" > /dev/null; then
  echo "a run of v2/pod_test_large.sh is already going on: waiting for it"
else
  if [ -n "${QUERIES_FILE:-}" ]; then export QUERIES_FILE ENCODE_QUERIES=1; fi
  [ -f "$LOG" ] && mv "$LOG" "$LOG.$(date +%m%d_%H%M%S)"
  ( cd v2 && W=$W NO_PUSH=1 ARM=$ARM ENS="mbL5 mbmL5" BE_TRAIN="${BE_TRAIN:-none}" STAGES="$STAGES" \
      CE_GATE="ceLr:answerdotai/ModernBERT-large" GATE_W=1.0 GATE_TTA=1 \
      LW_LARGE="lwLn:answerdotai/ModernBERT-large:192:256:ceLr" LW_W="1.0" LW_PERMS=1 TIME_W=0.30 META_FEATS=plus META_LAM=1.5 \
      R2R="r2rL:answerdotai/ModernBERT-large:192" R2R_W=0.75 R2R_DEPTH=50 bash pod_test_large.sh )
fi
wait_log "$LOG" "TEST_LARGE DONE" "TEST_LARGE FAILED" "pod_test_large.sh"

[ -f "$FINAL" ] || { echo "the run finished but $FINAL is not there (STAGES=\"$STAGES\")"; exit 1; }
echo "result: $FINAL"
if [ -z "${QUERIES_FILE:-}" ]; then
  GOT=$(sha256sum "$FINAL" | cut -d' ' -f1)
  if [ "$GOT" = "$SUBMITTED_SHA" ]; then
    echo "the result is byte for byte the submitted file (sha256 $GOT)"
  else
    # The GPU stages use bfloat16 and are not bit-exact from run to run, so a few borderline products can differ.
    # v2/check_final.sh rebuilds the submitted file on the CPU (2 min); the two files are then compared row by row.
    echo "the result is not byte-identical to the submitted file (expected for a new GPU run); comparing the two files"
    KEEP="$W/check_final" bash v2/check_final.sh > "$W/logs/check_final.log" 2>&1 || true
    if [ -f "$W/check_final/final.csv" ]; then
      python - "$FINAL" "$W/check_final/final.csv" << 'PY'
import csv, sys
def rd(p):
    r = list(csv.reader(open(p)))
    return {x[0]: x[1:] for x in r[1:]}
a, b = rd(sys.argv[1]), rd(sys.argv[2])
same = sum(a[k] == b[k] for k in b if k in a)
shared = sum(len(set(a[k]) & set(b[k])) for k in b if k in a) / max(1, len(b))
print(f'queries {len(b)} | identical rows {same} ({same / max(1, len(b)):.3f}) | products shared per query {shared:.3f} of 10')
PY
    fi
  fi
fi
echo "REPRODUCE_INFERENCE DONE $(date)"
