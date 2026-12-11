#!/usr/bin/env bash
# lwx listwise on top of the soup-CE arm-B ranking (diagnostic file, same recipe as submission_lwx_cutB_*)
set -euo pipefail
cd /workspace/20262R0136DATA30400/v2
S=/workspace/sm/20262R0136DATA30400/v2_outputs; O=../v2_outputs; D=$S/cutab
echo "lwx_soup start $(date)"
OUT_DIR=$S python fuse_cutab.py --mode test --dense $S/dense_full.npz --cross $O/cutab/test_cross_cut_soup.npz --params $S/fuse_params_final.json \
  --known 1 --w_rev 0.2 --w_rev_dense 0.0 --w_time 0 --w_near 0 --out $D/soupdump_noera.csv --save_union $D/union_soupdump.npz > $D/fuse_soupdump.log 2>&1
OUT_DIR=$S python era_cutab.py --union $D/union_soupdump.npz --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 \
  --dump $O/era_dump_test_cutsoupB.npz --era_out $D/era_soupdump --out $D/soupdump_check.csv > $D/era_soupdump.log 2>&1
cmp -s $D/soupdump_check.csv $S/submission_soup_B_r0.2.csv && echo "SOUPDUMP_REPRO OK" || { echo "SOUPDUMP_REPRO DIFF"; exit 1; }
python pod_io.py push $O/era_dump_test_cutsoupB.npz
POD_INNER=1 ARM=soupB TAG=lwx bash pod_score_test.sh > /workspace/logs/pod_score_lwx_soup.log 2>&1
tail -1 /workspace/logs/pod_score_lwx_soup.log
python lw_combine.py --dump $O/era_dump_test_cutsoupB.npz --scores $O/lwx_test_scores_cutsoupB.npz --prefix $O/submission_lwx_soupB --base $S/submission_soup_B_r0.2.csv
for f in w0.3 w0.5 fit; do python pod_io.py push $O/submission_lwx_soupB_$f.csv; done
echo "LWX_SOUP DONE $(date)"
