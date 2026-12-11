#!/usr/bin/env python3
"""Push everything the pod made to the draft release pod-io, so nothing is lost when the pod goes away.
  python pod_sync.py            (GH_TOKEN set; run from v2/)       last line POD_SYNC OK n files | ...
What it pushes (pod_io.py skips files already there with the same sha256):
  1) every regular file under the clone's v2_outputs (asset names as before: path under v2_outputs),
     except symlinks, *.part / *.partial*, and ce_epoch02.pt (= v1.0 release asset)
  2) every file under /workspace/sm (work-backup restore) that is NOT in the backup manifest = made on the pod
     (asset names start with 20262R0136DATA30400__v2_outputs__..., so they never clash with 1)
  3) /workspace/logs + the /workspace/*.sh queue scripts as pod_logs.tar.gz
Files above 2 GB cannot be release assets: listed as NOT SYNCED."""
import json, os, subprocess, sys, tarfile
W = '/workspace'; CL = f'{W}/20262R0136DATA30400/v2_outputs'; SM = f'{W}/sm'
MAN = f'{SM}/_backup_download/backup_manifest.json'
LIM = 2 * 2**30
skip_big, groups = [], []

def files(root, keep):
    out = []
    for d, ds, fs in os.walk(root):
        ds[:] = [x for x in ds if x != '_backup_download']
        for f in fs:
            p = os.path.join(d, f)
            if os.path.islink(p) or f.endswith('.part') or '.partial' in f or not keep(p):
                continue
            (skip_big if os.path.getsize(p) >= LIM else out).append(p)
    return sorted(out)

groups.append((CL, files(CL, lambda p: os.path.relpath(p, CL) != 'ce_epoch02.pt')))
if os.path.isdir(SM):
    known = set()
    if os.path.isfile(MAN):
        known = {e['path'] for e in json.load(open(MAN))['entries']}
    groups.append((SM, files(SM, lambda p: os.path.relpath(p, SM) not in known)))
tgz = f'{W}/pod_logs.tar.gz'
with tarfile.open(tgz, 'w:gz') as t:
    t.add(f'{W}/logs', arcname='logs')
    for f in sorted(os.listdir(W)):
        if f.endswith('.sh'):
            t.add(f'{W}/{f}', arcname=f'scripts/{f}')
groups.append((W, [tgz]))
n, bad = 0, []
for root, ps in groups:
    for i in range(0, len(ps), 40):
        chunk = ps[i:i + 40]
        r = subprocess.run([sys.executable, 'pod_io.py', 'push', *chunk], env={**os.environ, 'OUT_DIR': root, 'POD_IO_TAG': 'pod-io'},
                           capture_output=True, text=True)
        print('\n'.join(l for l in r.stdout.splitlines() if 'uploading' in l or 'FAILED' in l or 'die' in l), flush=True)
        if r.returncode:
            bad += chunk; print(r.stdout[-800:], r.stderr[-800:])
        else:
            n += len(chunk)
for p in skip_big:
    print(f'NOT SYNCED (above 2 GB): {p} {os.path.getsize(p) / 2**30:.1f}G')
print(f'POD_SYNC {"OK" if not bad else "FAILED"} {n} files in pod-io | not synced: {len(bad)} failed, {len(skip_big)} above 2 GB')
