#!/usr/bin/env python3
"""Fetch single files of the acct2 work backup (draft release work-backup) into v2_outputs on a pod.

  python3 pod_fetch_backup.py bm25_topk.npz dense_val_rr01.npz
NAME = path under v2_outputs as it was on acct2. The backup stores it as
  20262R0136DATA30400__v2_outputs__<NAME with / -> __>.<6 hex of its sha256>
Every download is checked against GitHub's own sha256 of the asset. Needs GH_TOKEN (same token as pod_io.py).
Last line: FETCH_BACKUP OK
"""
import os, re, subprocess, sys

os.environ['POD_IO_TAG'] = 'work-backup'
import pod_io  # noqa: E402  (reads POD_IO_TAG at import)

PRE = '20262R0136DATA30400__v2_outputs__'


def main(names):
    have = pod_io.assets(pod_io.release(create=False))
    for n in names:
        stem = PRE + n.strip('/').replace('/', '__')
        hits = [a for k, a in have.items() if re.fullmatch(re.escape(stem) + r'\.[0-9a-f]{6}', k)]
        if len(hits) != 1:
            pod_io.die(f'{n}: {len(hits)} assets match {stem}.<hash> in work-backup')
        a = hits[0]
        want = pod_io.label_sha(a)
        if not want:
            pod_io.die(f'{n}: no sha256 for the asset')
        dst = os.path.join(pod_io.OUT, n)
        if os.path.isfile(dst) and os.path.getsize(dst) == a['size'] and pod_io.sha256(dst) == want:
            pod_io.say(f'  {n}: already here, sha256 OK'); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        pod_io.say(f'  {n}: downloading {pod_io.hsize(a["size"])}')
        for attempt in range(4):
            rc = subprocess.run(['curl', '-sSfL', '--retry', '4', '-o', dst + '.part', pod_io.signed_url(a['id'])]).returncode
            if rc == 0:
                break
        else:
            pod_io.die(f'{n}: download failed')
        got = pod_io.sha256(dst + '.part')
        if got != want:
            os.remove(dst + '.part'); pod_io.die(f'{n}: sha256 mismatch')
        os.replace(dst + '.part', dst)
        pod_io.say(f'  {n}: OK sha256 {got[:12]}')
    pod_io.say('FETCH_BACKUP OK')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    main(sys.argv[1:])
