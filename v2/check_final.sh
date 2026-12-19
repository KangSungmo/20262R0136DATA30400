#!/usr/bin/env bash
# CPU-only check of the submitted file (about 3 min, no GPU, no weights, no download).
# final_scores/ holds the score files that the GPU stages of OUR test run wrote (stages 1-6 and the review<->review
# cross-encoder of stage 10).  This script re-runs the last stages (7-10) on them and compares the result with the
# sha256 of the file that was submitted to Kaggle (public 0.90341).  The two earlier files are checked on the way
# (stages 1-8: 0.88306, stages 1-9: 0.89958).
#   bash v2/check_final.sh            ->  last line "CHECK_FINAL OK"
#   KEEP=/some/folder bash v2/check_final.sh   keeps the three csv files there
set -euo pipefail
cd "$(dirname "$0")"
S=$PWD/final_scores; T=${KEEP:-$(mktemp -d)}; mkdir -p "$T"; export OUT_DIR=$T
G=$S/gate_ceLrtta_w1.0.npz
python time_profile.py --gate $G --lw $S/gate_ceLrtta_w1.0_lwLn.npz --w_lw 1.0 --ref_dump $S/era_dump.npz --weight 0.30 \
  --out_dump $T/time.npz --out $T/stage8.csv | grep -E "^TIME_PROFILE"
python meta_match.py apply --gate $G --dump $T/time.npz --feats plus --w params/meta_match_w_plus.json --lam 1.5 \
  --out_dump $T/meta.npz --out $T/stage9.csv | grep -E "^META_MATCH"
python r2r_apply.py apply --gate $G --dump $T/time.npz --r2r $S/r2r_r2rL_full.npz --field full --w 0.75 --depth 50 \
  --meta $T/meta.npz --lam 1.5 --out $T/final.csv | grep -E "^R2R_APPLY"
ok=1
chk() { local got; got=$(sha256sum "$T/$1" | cut -d' ' -f1)
  if [ "$got" = "$2" ]; then echo "same as the $3 file: $1"; else echo "DIFFERENT from the $3 file: $1 ($got)"; ok=0; fi; }
chk stage8.csv 4cd9e4e426474ab1847dff291c8c6a7d2876652cc83ef34f441f32d71e30dd6a "0.88306"
chk stage9.csv d1f3efe72ea631cb35decc063ace2838289f676057a9008c193c0cfb0c9ffe46 "0.89958"
chk final.csv 01da8744af001b4888dbb1ff99035edeb5d6fdda9a14e799a6cde7789c70c698 "submitted (0.90341)"
[ $ok = 1 ] || { echo "CHECK_FINAL FAILED"; exit 1; }
echo "CHECK_FINAL OK (files in $T)"
