#!/usr/bin/env bash
# Pod: CE scores of the arm-B test candidates (date-aware cut, 50 per query) with the soup CE (soup_e_r1 = 0.5 epoch_02 +
# 0.5 ce_r1 weight average, rebuilt here). Waits until no listwise job runs, pulls the inputs from pod-io (pushed from acct2), scores,
# pushes cutab/test_cross_cut_soup.npz. The fusion + date step stays on acct2 (run_soup_b.sh, its python).
#   setsid nohup bash pod_soup_test.sh > /workspace/logs/soup.log 2>&1 &      ends POD_SOUP DONE
. /workspace/pod_env.sh
O=../v2_outputs
echo "pod_soup_test start $(date)"
until [ -z "$(pgrep -f '[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_after_mix.sh|[e]xtra_run.sh')" ]; do sleep 30; done
echo "GPU free $(date)"
# soup_e_r1 = 0.5 * epoch_02 + 0.5 * ce_r1 (ce_soup.py), rebuilt here from the two checkpoints (the acct2 copy is gone)
until python pod_io.py pull ce_r1/weights.pt cutab/test_cands_cut.npz; do echo "waiting for ce_r1/weights.pt + B candidates in pod-io $(date)"; sleep 60; done
[ -f $O/ce_epoch02.pt ] || TAG=v1.0 python pod_io.py pull ce_epoch02.pt || { echo "POD_SOUP FAILED: ce_epoch02.pt"; exit 1; }
[ -f $O/soup_e_r1/weights.pt ] || python ce_soup.py --ckpts $O/ce_epoch02.pt $O/ce_r1/weights.pt --w 0.5 0.5 --out $O/soup_e_r1/weights.pt \
  || { echo "POD_SOUP FAILED: ce_soup"; exit 1; }
[ -f $O/cutab/test_cross_cut_soup.npz ] || python cross_rerank.py --cands $O/cutab/test_cands_cut.npz --topn 50 \
    --ckpt $O/soup_e_r1/weights.pt --out $O/cutab/test_cross_cut_soup.npz || { echo "POD_SOUP FAILED: cross_rerank"; exit 1; }
python pod_io.py push $O/cutab/test_cross_cut_soup.npz || { echo "POD_SOUP FAILED: push"; exit 1; }
echo "POD_SOUP DONE $(date)"
