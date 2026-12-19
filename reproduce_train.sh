#!/usr/bin/env bash
# TRAINING INCLUDED: trains the models of the submitted system from their public start checkpoints, then runs the same
# inference as reproduce_inference.sh with the retrained weights.
#
#   nohup bash reproduce_train.sh > train.log 2>&1 &          (about 10 h on one NVIDIA H100 with 80 GB)
#
# Steps (the recipe of each is in REPRODUCE.md section F4; times on one H100):
#   0  what this script does not retrain, from GitHub release v1.0: the base cross-encoder (CE) epoch_02 and its scores of
#      the train candidates. The base CE comes from the notebooks in phase2_finetuned_rerank/base_ce_notebooks/.
#   1  BM25 lists of the train and test queries                                   CPU 10 min
#   2  two bi-encoders (BE) on the 18,000 split-train queries                     2 x 30 min   (candidates for step 4)
#   3  large CE ceLr                                                              100 min
#   4  training lists of the listwise reranker, scored by ceLr                    65 min
#   5  large listwise reranker lwLn                                               75 min
#   6  review-to-review CE r2rL                                                   43 min
#   7  weights of the review-metadata match                                       CPU 1 min
#   8  two BEs on all 20,000 train queries (2 x 40 min), then inference on the test queries (about 3 h)
#      -> v2_outputs/submission_x_mbL5_mbmL5_gate_ceLrtta_w1.0_lwLn_w1.0_time0.30_r2r0.75d50_metaplus1.5_matched.csv
#
# A finished step is skipped (its output file is there), so a stopped run continues where it was when the script is started
# again. For a run from scratch v2_outputs/ must not hold the released weights (do not run reproduce_inference.sh in the
# same folder before, or set OUT_DIR to an empty folder).
# Seeds are fixed (42), but GPU arithmetic is not bit-deterministic: retrained weights differ slightly from the released
# ones, so the result is close to the submitted file, not identical to it.
#
# Env (all optional):  W=<folder> logs (default <repo>/run)   OUT_DIR=<folder> weights and results (default <repo>/v2_outputs)
#                      SKIP_PIP=1   DRY_RUN=1 (prints every command, runs nothing)   UNTIL=<step number> (stop after that step)
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
W=${W:-$R/run}; mkdir -p "$W/logs"; W=$(cd "$W" && pwd)
O=${OUT_DIR:-$R/v2_outputs}; mkdir -p "$O"; O=$(cd "$O" && pwd); export OUT_DIR=$O
cd "$R/v2"
export PYTHONUNBUFFERED=1
DRY=${DRY_RUN:-0}; UNTIL=${UNTIL:-8}
L=answerdotai/ModernBERT-large; LM=joe32140/ModernBERT-large-msmarco

x() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
have() { [ "$DRY" != 1 ] && [ -f "$1" ]; }
step() { echo; echo "== step $1: $2 | $(date)"; }
after() { if [ "$UNTIL" = "$1" ]; then echo "stopped after step $1 (UNTIL=$1)"; exit 0; fi; }
wait_log() {   # <log> <last line of a good run> <line of a failed run> <script name>
  [ "$DRY" = 1 ] && return 0
  echo "waiting for \"$2\" in $1      (watch: tail -f $1)"
  local n=0
  while :; do
    if grep -q "$3" "$1" 2> /dev/null; then grep "$3" "$1" | tail -3; echo "the step failed: see $1"; exit 1; fi
    if grep -q "$2" "$1" 2> /dev/null; then return 0; fi
    n=$((n + 1))
    if [ $n -gt 4 ] && ! pgrep -f "$4" > /dev/null; then
      grep -q "$2" "$1" 2> /dev/null && return 0
      tail -5 "$1" 2> /dev/null || true; echo "the step ended without its last line: see $1"; exit 1
    fi
    sleep "${POLL:-30}"
  done
}

echo "== reproduce_train | weights and results: $O | logs: $W/logs | $(date)"
[ "${SKIP_PIP:-0}" = 1 ] || x pip install -r "$R/requirements.txt"

step 0 "base CE epoch_02 and its train-candidate scores from release v1.0; validation list for the listwise trainer"
grep -E "  (cross_epoch02_weights\.pt|train_cross_top50\.npz)$" params/final_weights.sha256 > "$W/prerequisites.sha256"
x env MANIFEST="$W/prerequisites.sha256" bash fetch_final.sh
have "$O/era_dump_val.npz" || x cp probe_inputs/era_dump_val.npz "$O/"
after 0

step 1 "BM25 lists"
have "$O/bm25_topk.npz" || x python bm25_retrieve.py
after 1

step 2 "two BEs on the 18,000 split-train queries"
have "$O/dense_probe_mbL5.npz" || x python dense_train.py --mode val --model $L --rr_weight 0.1 --tag probe_mbL5 \
  --bs 32 --epochs 3 --lr 2e-5 --hard_negs 1 --dlen 512
have "$O/dense_probe_mbmL5.npz" || x python dense_train.py --mode val --model $LM --rr_weight 0.1 --tag probe_mbmL5 \
  --bs 32 --epochs 3 --lr 2e-5 --hard_negs 1 --dlen 512
after 2

step 3 "large CE ceLr"
if ! have "$O/ce0_gold_scores.npz"; then
  x python ce_gold_cands.py --out "$O/ce0_gold_cands.npz"
  x python cross_rerank.py --cands "$O/ce0_gold_cands.npz" --topn 2 --ckpt "$O/cross_epoch02_weights.pt" --max_len 1024 --bs 64 \
    --out "$O/ce0_gold_scores.npz"
fi
have "$O/ceLr/weights.pt" || x python ce_retrain.py --ckpt none --backbone $L --tag ceLr --aspect_w 0 --lr 1e-5 --epochs 1 \
  --hard_lo 1 --hard_hi 30 --n_hard 8 --n_rand 4 --micro 2 --accum 2 --pair_bs 26 --max_len 1024 --warmup_frac 0.06 \
  --boost_w 1.0 --gold_scores "$O/ce0_gold_scores.npz" --save_every 500
after 3

step 4 "training lists of the listwise reranker"
LD=lwlists_x_mbL5_mbmL5_ceLr
if ! have "$O/$LD/train_lists.npz"; then
  if ! have "$O/$LD/cross.npz"; then
    x env W="$W" NO_PUSH=1 STAGE=score SHARD=0/1 BUILD=1 ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" CE=ceLr BACKBONE=$L bash pod_lw_lists.sh
    wait_log "$W/logs/lw_lists_score.log" "LW_LISTS score DONE" "LW_LISTS FAILED" "pod_lw_lists.sh"
  fi
  x env W="$W" NO_PUSH=1 STAGE=merge SHARDS=1 ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" CE=ceLr BACKBONE=$L bash pod_lw_lists.sh
  wait_log "$W/logs/lw_lists_merge.log" "LW_LISTS merge DONE" "LW_LISTS FAILED" "pod_lw_lists.sh"
fi
after 4

step 5 "large listwise reranker lwLn"
if ! have "$O/lw_lwLn/weights.pt"; then
  x env W="$W" NO_PUSH=1 STAGE=train TAG=lwLn RLEN=192 CLEN=256 INIT_CE=ceLr BACKBONE=$L EPOCHS=1 EVAL_EVERY=100000 \
    LISTS=$LD/train_lists.npz NEG_TOP=10 bash pod_lw_large.sh
  wait_log "$W/logs/lw_large_lwLn_train.log" "LW_LARGE train DONE" "LW_LARGE FAILED" "pod_lw_large.sh"
fi
after 5

step 6 "review-to-review CE r2rL"
have "$O/r2r_r2rL/weights.pt" || x python r2r_ce.py train --tag r2rL --backbone $L --rev_len 192 --split val --pool_test 1 \
  --n_hard 4 --n_rand 1 --epochs 1 --bs 8 --lr 1e-5
after 6

step 7 "weights of the review-metadata match (the stored numbers come back)"
x python meta_match.py fit --feats plus --out_w params/meta_match_w_plus.json
after 7

step 8 "two BEs on all 20,000 train queries, then inference on the test queries"
x env W="$W" OUT_DIR="$O" SKIP_PIP=1 SKIP_FETCH=1 BE_TRAIN="mbL5 mbmL5" bash "$R/reproduce_inference.sh"
echo "REPRODUCE_TRAIN DONE $(date)"
