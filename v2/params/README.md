Fusion parameters tuned on the 2k validation split (`fuse.py --mode val` writes them; `fuse.py --mode test` and
`predict.sh` read them). They are small, so they live in git; `release.sh fetch` copies them to `v2_outputs/`.

| file | written by | used by |
|---|---|---|
| `fuse_params_rr01_stage1.json` | `run_rr01.sh` step 1 (BM25 + BE, val) | `predict.sh` step 3 (top-50 cut) |
| `fuse_params_final.json` (or a rr01-tuned successor) | `fuse.py --mode val` with BE + CE on val | `predict.sh` step 5 (final fusion) |

Current files (copied from the training instance, 2026-12-11):
* `fuse_params_rr01_stage1.json`: BM25 .3 + BE(rr01) .7, a .8, t .7 (val R@10 .6735)
* `fuse_params_final.json`: BM25 .1 + BE .6 + CE .3, a .6, t .7 (val R@10 .731; tuned with the earlier `dense_val` BE)
* `manifests/`: run manifests (CLI args, seed 42, library versions) of the stages run on that instance
* `RELEASE_v1.0_SHA256SUMS`: checksums of the weight files in GitHub Release v1.0
