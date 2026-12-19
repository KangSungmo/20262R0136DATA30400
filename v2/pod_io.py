#!/usr/bin/env python3
"""Move work files between acct2 (SageMaker) and a rented GPU pod through ONE private draft GitHub release (tag pod-io).

Only the python standard library + curl: runs in any python 3 on acct2 and on the pod, no torch needed.
Every file is stored as one asset; its sha256 is written into the asset's label and checked after every download.

  python3 pod_io.py push FILE...      upload files that live under v2_outputs (same name already there -> replaced)
  python3 pod_io.py pull NAME...      download into v2_outputs; NAME = path relative to v2_outputs (lw_lw1/weights.pt)
  python3 pod_io.py list              what is in the release (name, size, sha256)
Needs GH_TOKEN in the environment (fine-grained token, this repository only, Contents: Read and write):
  read -s GH_TOKEN && export GH_TOKEN          (type or paste it, nothing is shown; never paste it into a chat)
The release is created as a DRAFT on the first push. Never publish it: it holds course data derivatives.
Env: OUT_DIR (default <repo>/v2_outputs), POD_IO_TAG (default pod-io; TAG=v1.0|work-backup|pod-io also works), REPO (default KangSungmo/20262R0136DATA30400).
Last line: POD_IO PUSH OK / POD_IO PULL OK (anything else = failed, nothing half-written is left under its final name).
"""
import hashlib, http.client, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.abspath(os.environ.get('OUT_DIR', os.path.join(ROOT, 'v2_outputs')))
# POD_IO_TAG picks the release. TAG is honoured only when it names a release, because the pod scripts also use TAG for
# the listwise model name (TAG=lwx would otherwise point pod_io at a release called lwx).
TAG = os.environ.get('POD_IO_TAG') or (os.environ.get('TAG') if os.environ.get('TAG') in ('pod-io', 'v1.0', 'work-backup') else 'pod-io')
# GitHub allows 1000 assets per release. Once the release holds FULL_AT assets, files with a NEW name go to a second draft
# release (TAG2); a file whose name is already in the first release is still replaced there (its count does not change).
# pull and list look in both releases.
TAG2 = os.environ.get('POD_IO_TAG2', 'pod-io2' if TAG == 'pod-io' else '')
FULL_AT = int(os.environ.get('POD_IO_FULL_AT', 950))
REPO = os.environ.get('REPO', 'KangSungmo/20262R0136DATA30400')
API = os.environ.get('GH_API', 'https://api.github.com')
UPL = os.environ.get('GH_UPLOADS', 'https://uploads.github.com')


def say(*a):
    print(*a, flush=True)


def die(msg):
    say('POD_IO FAILED:', msg)
    sys.exit(1)


def token():
    t = os.environ.get('GH_TOKEN', '').strip()
    if not t:
        die('GH_TOKEN is not set. Run: read -s GH_TOKEN && export GH_TOKEN')
    return t


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def hsize(n):
    for u in ('B', 'K', 'M', 'G'):
        if n < 1024 or u == 'G':
            return f'{n:.0f}{u}' if u == 'B' else f'{n:.1f}{u}'
        n /= 1024


def asset_name(rel):          # lw_lw1/weights.pt -> lw_lw1__weights.pt (GitHub asset names have no folders)
    assert '__' not in rel, f'{rel}: "__" is reserved for folder separators'
    return rel.replace(os.sep, '__')


def rel_of(name):
    return name.replace('__', '/')


def gh(method, url, body=None, headers=None, data=None, ok=(200, 201, 204)):
    h = {'Authorization': 'Bearer ' + token(), 'Accept': 'application/vnd.github+json',
         'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'pod-io'}
    h.update(headers or {})
    if body is not None:
        data = json.dumps(body).encode(); h['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    raw = r.read()
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as e:
                if method == 'GET' and e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    say(f'  {method} -> HTTP {e.code}, retry {attempt + 1}/5'); time.sleep(5 * (attempt + 1)); continue
                raise
            except (urllib.error.URLError, OSError, http.client.HTTPException) as e:   # connection refused / reset / timeout / a body cut short (IncompleteRead): a GET is safe to repeat
                if method == 'GET' and attempt < 5:
                    say(f'  {method} failed ({type(e).__name__}: {str(e)[:80]}), retry {attempt + 1}/5'); time.sleep(5 * (attempt + 1)); continue
                raise
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors='replace')[:300]
        if e.code in ok:
            return None
        if e.code in (401, 403):
            die(f'{method} {url} -> HTTP {e.code}: the token is wrong, expired or lacks "Contents: Read and write" on {REPO}. {msg}')
        raise RuntimeError(f'{method} {url} -> HTTP {e.code}: {msg}')


def find_release(tag):
    for page in range(1, 6):
        rs = gh('GET', f'{API}/repos/{REPO}/releases?per_page=100&page={page}') or []
        for r in rs:
            if r.get('tag_name') == tag:
                if not r.get('draft'):
                    die(f'release {tag} is PUBLISHED (public). Turn it back into a draft on GitHub first.')
                return r
        if len(rs) < 100:
            break
    return None


def release(create, tag=None):
    tag = tag or TAG
    r = find_release(tag)
    if r:
        return r
    if not create:
        die(f'no release with tag {tag} on {REPO} (push something first)')
    say(f'creating DRAFT release {tag} (private: only people with access to the repo settings see drafts)')
    return gh('POST', f'{API}/repos/{REPO}/releases',
              {'tag_name': tag, 'name': f'{tag}: private work files (DRAFT, never publish)', 'draft': True,
               'body': 'Work files moved between SageMaker and a rented GPU (v2/pod_io.py). Never publish.'})


def all_assets():
    """name -> asset over the first release and, if it exists, the second one (the newer upload wins)."""
    have = assets(release(create=False))
    r2 = find_release(TAG2) if TAG2 else None
    if r2:
        for n, x in assets(r2).items():
            if n not in have or (x.get('updated_at') or '') > (have[n].get('updated_at') or ''):
                have[n] = x
    return have


def assets(rel):
    out, page = {}, 1
    while True:
        a = gh('GET', f'{API}/repos/{REPO}/releases/{rel["id"]}/assets?per_page=100&page={page}') or []
        for x in a:
            out[x['name']] = x
        if len(a) < 100:
            return out
        page += 1


def label_sha(a):
    lab = a.get('label') or ''
    if 'sha256=' in lab:
        return lab.split('sha256=', 1)[1].strip()
    d = a.get('digest') or ''                     # assets uploaded elsewhere (v1.0, work-backup): GitHub's own sha256
    return d.split(':', 1)[1] if d.startswith('sha256:') else ''


def push(paths):
    # one push at a time on this machine (pod_sync.py and the run scripts push concurrently; a replaced asset
    # could otherwise be deleted twice -> HTTP 404, which stopped a run queue once)
    import fcntl
    lock = open(os.path.join(os.environ.get('TMPDIR', '/tmp'), 'pod_io_push.lock'), 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    rel = release(create=True)
    have = assets(rel)
    rel2 = have2 = None
    for p in paths:
        p = os.path.abspath(p)
        if not os.path.isfile(p):
            die(f'{p}: no such file')
        r = os.path.relpath(p, OUT)
        if r.startswith('..'):
            die(f'{p} is not under {OUT} (set OUT_DIR if the outputs live elsewhere)')
        name, size, s = asset_name(r), os.path.getsize(p), sha256(p)
        if size >= 2 * 2**30:
            die(f'{r}: {hsize(size)} is above GitHub\'s 2 GB per-file limit')
        old = have.get(name); tgt = rel
        if TAG2 and not old and len(have) >= FULL_AT:      # new name, first release nearly full -> second release
            if rel2 is None:
                rel2 = release(create=True, tag=TAG2); have2 = assets(rel2)
            tgt = rel2; old = have2.get(name)
        if old and old['size'] == size and label_sha(old) == s:
            say(f'  {r}: already there, same sha256 ({hsize(size)})'); continue
        if old:
            gh('DELETE', f'{API}/repos/{REPO}/releases/assets/{old["id"]}', ok=(204, 404))
        say(f'  {r}: uploading {hsize(size)} sha256 {s[:12]}...')
        q = urllib.parse.urlencode({'name': name, 'label': f'sha256={s}'})
        with open(p, 'rb') as f:
            a = gh('POST', f'{UPL}/repos/{REPO}/releases/{tgt["id"]}/assets?{q}', data=f,
                   headers={'Content-Type': 'application/octet-stream', 'Content-Length': str(size)})
        if not a or a.get('size') != size:
            die(f'{r}: upload did not finish (size on GitHub {a and a.get("size")}, local {size})')
        say(f'  {r}: OK' + (f' (release {TAG2})' if tgt is not rel else ''))
    say('POD_IO PUSH OK')


def signed_url(asset_id):
    """The asset API answers with a redirect to a short-lived signed URL; fetch that URL WITHOUT the token."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(f'{API}/repos/{REPO}/releases/assets/{asset_id}',
                                 headers={'Authorization': 'Bearer ' + token(), 'Accept': 'application/octet-stream',
                                          'User-Agent': 'pod-io'})
    try:
        op.open(req, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e.headers['Location']
        raise RuntimeError(f'asset {asset_id}: HTTP {e.code}')
    raise RuntimeError(f'asset {asset_id}: no redirect to a download URL')


def pull(names):
    have = all_assets()
    for n in names:
        r = n.strip('/')
        a = have.get(asset_name(r))
        if not a:
            die(f'{r} is not in release {TAG} (python3 pod_io.py list shows what is)')
        want = label_sha(a)
        if not want:
            die(f'{r}: the release has no sha256 for this asset, refusing to use it unchecked')
        dst = os.path.join(OUT, r)
        if os.path.isfile(dst) and os.path.getsize(dst) == a['size'] and sha256(dst) == want:
            say(f'  {r}: already here, sha256 OK'); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.part'
        say(f'  {r}: downloading {hsize(a["size"])}')
        for attempt in range(4):
            url = signed_url(a['id'])
            rc = subprocess.run(['curl', '-sSfL', '--retry', '4', '-o', tmp, url]).returncode
            if rc == 0:
                break
            say(f'  curl failed (exit {rc}), retry {attempt + 1}/3')
        else:
            die(f'{r}: download failed')
        got = sha256(tmp)
        if got != want:
            os.remove(tmp); die(f'{r}: sha256 mismatch (release {want[:12]}, downloaded {got[:12]})')
        os.replace(tmp, dst)
        say(f'  {r}: OK sha256 {got[:12]}')
    say('POD_IO PULL OK')


def listing():
    say(f'release {TAG}' + (f' + {TAG2}' if TAG2 else '') + ':')
    for n, a in sorted(all_assets().items()):
        say(f'  {rel_of(n):55s} {hsize(a["size"]):>8s}  sha256 {label_sha(a)[:12]}  {a["updated_at"]}')


if __name__ == '__main__':
    cmd, rest = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]
    if cmd == 'push' and rest:
        push(rest)
    elif cmd == 'pull' and rest:
        pull(rest)
    elif cmd == 'list':
        listing()
    else:
        say(__doc__); sys.exit(2)
