#!/usr/bin/env python3
"""Back up the experiment files of a SageMaker instance to a DRAFT GitHub release, so work can go on elsewhere.

Default = keep everything. A file is left out only for a reason this script can check, and every left-out file
is listed with its reason in the plan report:
  in_git      tracked by git and identical to the committed version (it is on GitHub already)
  on_v1.0     only with SKIP_V1=1: sha256 equals an asset of the v1.0 release. Default keeps them, so one
              release restores everything (copies in release/ are still dropped as identical copies)
  resume      <dir>/last.pt next to <dir>/weights.pt (optimizer state of a finished run; the model is weights.pt).
              Its small tensors (heads, norms, biases <= 2M numbers) and non-tensor fields (step, args) are
              still extracted into small_files as <path>.parts.pt.
  soup        weight-average CE (ce_soup.py), re-made in ~1 min CPU from epoch_02 + ce_r1 (+ ce_r2); parts kept
  dup         hard link or identical copy (same sha256, >= 50MB) of a file that is already kept
  pattern     *_smoke/* (16-query smoke tests), hf/* (download cache of public models), and EXCLUDE env globs
  env/cache   python environments, caches, .git, __pycache__, checkpoints of notebooks (reinstallable)
  own         this script's own temp folder
Files < SMALL_MB go into one small_files.tar.gz, larger ones are uploaded one by one, split into parts of
<= CHUNK_MB (GitHub limit 2 GiB per asset). Upload is resumable (an asset with the same name and size is kept).

  python backup_work.py plan                 # list + decide, no network; report -> ~/SageMaker/logs/backup_plan.txt
  GH_TOKEN=... python backup_work.py upload  # pack small files, sha256 everything, upload to the release $TAG
  GH_TOKEN=... python backup_work.py verify  # compare release assets with the manifest
  GH_TOKEN=... python backup_work.py restore --dest DIR   # on another machine: download, join parts, sha256-check
Env: ROOT (default ~/SageMaker), TAG (default work-backup), REPO, SMALL_MB (64), CHUNK_MB (1900),
     INCLUDE_SOUP=1 / INCLUDE_RESUME=1 to keep those too, EXCLUDE='repo_x/* other/*' to leave out more.
The release must exist (create a DRAFT on GitHub, do not publish: the course data must not become public).
"""
import fnmatch, hashlib, re, http.client, json, os, socket, ssl, subprocess, sys, tarfile, time, urllib.parse

ROOT = os.path.abspath(os.path.expanduser(os.environ.get('ROOT', '~/SageMaker')))
TAG = os.environ.get('TAG', 'work-backup')
REPO = os.environ.get('REPO', 'KangSungmo/20262R0136DATA30400')
SMALL = int(float(os.environ.get('SMALL_MB', 64)) * 2**20)
CHUNK = int(float(os.environ.get('CHUNK_MB', 1900)) * 2**20)
API = os.environ.get('GH_API', 'https://api.github.com')
UPL = os.environ.get('GH_UPLOADS', 'https://uploads.github.com')
TMP = os.path.join(ROOT, 'backup_tmp')
PLAN = os.path.join(TMP, 'plan.json')
LOGDIR = os.path.join(ROOT, 'logs')
HERE = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {'.git', '__pycache__', '.ipynb_checkpoints', 'lost+found', 'site-packages', '.cache', 'node_modules',
             '.virtual_documents', '.sparkmagic'}
V1_BUILTIN = {'6e5e9cbb400323f30037066097b6717de92b6ab066482123e628218d23cf8af4': 'be_rr01_model.tar',
              'b6dbd0e5a80c199c06531abe0fda8b2d1a3ab94ca976ec1c71c85574d9bf76ac': 'be_rr01_doc_emb.npz',
              '1f6b701ef13ff8353558c898639a93a26b45f598052cc702b3a2c169a51d6d7a': 'ce_epoch02.pt'}
# left out by path (fnmatch on the path relative to ROOT); EXCLUDE adds more, separated by spaces
EXCLUDE_DEFAULT = {'*_smoke/*': '16-query smoke test of ce_retrain (not a result)',
                   'hf/*': 'Hugging Face download cache of public models (roberta-base, bert-base-uncased): re-download'}
V1_SOURCES = {'cross_epoch02_weights.pt', 'ce_epoch02.pt', 'be_rr01_model.tar', 'be_rr01_doc_emb.npz', 'ce_r2.pt'}
KEY_FILES = ['lw_lw1/weights.pt', 'lw_lw1/tokenizer/*', 'cross_epoch02_weights.pt', 'dense_val_rr01_model/*',
             'dense_val_rr01.npz', 'dense_full.npz', 'bm25_topk.npz', 'rev_topk.npz', 'union_val_final.npz',
             'union_test_final.npz', 'train_cross_top50.npz', 'val_cross*.npz', 'test_cross*.npz', 'era_dump*.npz',
             'fuse_params_*.json', 'submission*.csv', 'gpt_memo*/*', 'gpt_pilot/*', 'ce_r1/weights.pt', 'ce_r2/weights.pt']
SHOW = min(SMALL, 20 * 2**20)          # report lists kept files of this size one by one
SECONDARY = ('backup_w', 'release')          # if a hard link lives here and elsewhere, keep the other path


def say(*a):
    print(*a, flush=True)


def hsize(n):
    for u in ('B', 'K', 'M', 'G'):
        if n < 1024 or u == 'G':
            return f'{n:.0f}{u}' if u == 'B' else f'{n:.1f}{u}'
        n /= 1024


def sha256(path, start=0, length=None):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        f.seek(start)
        left = os.path.getsize(path) - start if length is None else length
        while left > 0:
            b = f.read(min(8 << 20, left))
            if not b:
                break
            h.update(b); left -= len(b)
    return h.hexdigest()


def git_blob(path):
    h = hashlib.sha1(); h.update(b'blob %d\0' % os.path.getsize(path))
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dir_size(d):
    t = 0
    for dp, dn, fn in os.walk(d):
        for f in fn:
            try:
                t += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return t


def asset_name(rel):
    safe = ''.join(c if (c.isalnum() or c in '._-') else '_' for c in rel.replace('/', '__'))
    return f'{safe[:180]}.{hashlib.sha1(rel.encode()).hexdigest()[:6]}'


# ------------------------------------------------------------------ plan
def pt_info(path):
    """Top-level keys of a torch checkpoint (mmap, no RAM copy); None if torch is missing or the file is old-format."""
    try:
        import torch
        ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    except Exception as e:  # noqa
        return {'error': type(e).__name__}
    info = {}
    if isinstance(ck, dict):
        info['keys'] = sorted(map(str, ck.keys()))[:12]
        sd = ck.get('model_state_dict', ck.get('model', ck))
        if isinstance(sd, dict):
            ten = {k: v for k, v in sd.items() if hasattr(v, 'numel')}
            info['tensors'] = len(ten)
            info['params_M'] = round(sum(v.numel() for v in ten.values()) / 1e6, 1)
            info['aspect_keys'] = sum('aspect' in k for k in ten)
            info['opt'] = any(k in ck for k in ('optimizer_state_dict', 'opt', 'optimizer'))
    return info


def plan():
    say('planning (no output for 1-3 min while big files are hashed; do not press Ctrl+C)')
    os.makedirs(TMP, exist_ok=True); os.makedirs(LOGDIR, exist_ok=True)
    # git repos under ROOT: tracked path -> blob id, and (size -> blob ids) to catch copies outside the repo
    repos, tracked, blob_by_size = [], {}, {}
    for dp, dn, fn in os.walk(ROOT):
        if '.git' in dn and os.path.exists(os.path.join(dp, '.git', 'HEAD')):
            repos.append(dp)
        dn[:] = [d for d in dn if d not in SKIP_DIRS and dp.count(os.sep) - ROOT.count(os.sep) < 2]
    for r in repos:
        out = subprocess.run(['git', '-C', r, 'ls-files', '-s', '-z'], capture_output=True).stdout.decode()
        for ent in out.split('\0'):
            if '\t' not in ent:
                continue
            meta, p = ent.split('\t', 1); blob = meta.split()[1]
            full = os.path.join(r, p); tracked[full] = blob
            try:
                blob_by_size.setdefault(os.path.getsize(full), set()).add(blob)
            except OSError:
                pass
    v1 = dict(V1_BUILTIN)            # the acct2 checkout may lack v2/params/, so the sums are also built in
    sums = os.environ.get('V1_SUMS', os.path.join(HERE, 'params', 'RELEASE_v1.0_SHA256SUMS'))
    if os.environ.get('V1_SUMS'):
        v1 = {}
    if os.path.exists(sums):
        for line in open(sums):
            s, n = line.split(); v1[s] = n

    files, skipped_dirs, links = [], [], []
    for dp, dn, fn in os.walk(ROOT):
        keep = []
        for d in dn:
            full = os.path.join(dp, d)
            env = os.path.exists(os.path.join(full, 'conda-meta')) or os.path.exists(os.path.join(full, 'pyvenv.cfg'))
            if full == TMP:
                skipped_dirs.append((full, 'own', dir_size(full)))
            elif d in SKIP_DIRS or d.startswith('.Trash') or env:
                skipped_dirs.append((full, 'env/cache', dir_size(full)))
            elif os.path.islink(full):
                links.append(full)
            else:
                keep.append(d)
        dn[:] = keep
        for f in fn:
            full = os.path.join(dp, f)
            st = os.lstat(full)
            if os.path.islink(full):
                links.append(full); continue
            files.append((full, st))

    # hard links: keep one path per inode, preferring one outside backup_w/ and release/
    by_inode = {}
    for full, st in files:
        by_inode.setdefault((st.st_dev, st.st_ino), []).append(full)
    entries = []
    for (dev, ino), paths in by_inode.items():
        paths.sort(key=lambda p: (any(f'/{s}/' in p for s in SECONDARY), p))
        size = os.lstat(paths[0]).st_size
        for i, p in enumerate(paths):
            e = {'path': os.path.relpath(p, ROOT), 'size': size}
            if i > 0:
                e['skip'] = 'dup'; e['why'] = 'hard link of ' + os.path.relpath(paths[0], ROOT)
            entries.append(e)

    pats = dict(EXCLUDE_DEFAULT)
    for p in os.environ.get('EXCLUDE', '').split():
        pats[p] = 'EXCLUDE env'
    for e in entries:
        if 'skip' in e:
            continue
        hit = next((p for p in pats if fnmatch.fnmatch(e['path'], p)), None)
        if hit:
            e['skip'] = 'pattern'; e['why'] = f'{hit}: {pats[hit]}'
    # identical copies of big files (same size, same sha256): keep one, prefer a path outside backup_w/ release/
    by_size = {}
    for e in entries:
        if 'skip' not in e and e['size'] >= 50 * 2**20:
            by_size.setdefault(e['size'], []).append(e)
    for grp in by_size.values():
        if len(grp) < 2:
            continue
        by_sha = {}
        for e in grp:
            e['sha256'] = sha256(os.path.join(ROOT, e['path'])); by_sha.setdefault(e['sha256'], []).append(e)
        for same in by_sha.values():
            same.sort(key=lambda e: (any(e['path'].startswith(s + '/') for s in SECONDARY), e['path']))
            for e in same[1:]:
                e['skip'] = 'dup'; e['why'] = 'identical copy of ' + same[0]['path']

    for e in entries:
        if 'skip' in e:
            continue
        full = os.path.join(ROOT, e['path']); base = os.path.basename(full); d = os.path.dirname(full)
        if full in tracked:
            if git_blob(full) == tracked[full]:
                e['skip'] = 'in_git'; e['why'] = 'tracked, unchanged'
                continue
            e['note'] = 'tracked but MODIFIED locally'
        elif e['size'] in blob_by_size and e['size'] > 4096 and git_blob(full) in blob_by_size[e['size']]:
            e['skip'] = 'in_git'; e['why'] = 'same content as a tracked file'
            continue
        if v1 and os.environ.get('SKIP_V1') == '1' and (base in V1_SOURCES or e['path'].startswith('release/')):
            s = e.get('sha256') or sha256(full)
            if s in v1:
                e['skip'] = 'on_v1.0'; e['why'] = 'sha256 = v1.0 asset ' + v1[s]; e['sha256'] = s
                continue
        if base == 'last.pt' and os.path.exists(os.path.join(d, 'weights.pt')) and os.environ.get('INCLUDE_RESUME') != '1':
            e['skip'] = 'resume'; e['why'] = 'optimizer state of a finished run; model = weights.pt (small parts kept)'
            e['parts'] = True
            continue
        if os.path.basename(d).startswith('soup_') and base == 'weights.pt' and os.environ.get('INCLUDE_SOUP') != '1':
            e['skip'] = 'soup'; e['why'] = 'remake: ce_soup.py from epoch_02 + ce_r1 (+ce_r2), ~1 min CPU (small parts kept)'
            e['parts'] = True
            continue
        e['kind'] = 'big' if e['size'] >= SMALL else 'small'

    # files inside dense_val_rr01_model/ are on v1.0 as one tar: drop them only if that tar is identical
    for e in entries:
        if 'skip' in e or '/dense_val_rr01_model/' not in '/' + e['path']:
            continue
        rel = [x for x in entries if x.get('skip') == 'on_v1.0' and x['why'].endswith('be_rr01_model.tar')]
        if rel and os.environ.get('SKIP_V1') == '1':
            e['skip'] = 'on_v1.0'; e['why'] = 'inside be_rr01_model.tar (v1.0), tar ' + rel[0]['path']; e.pop('kind', None)

    for e in entries:
        if e['path'].endswith('.pt') and e['size'] > SHOW:
            e['pt'] = pt_info(os.path.join(ROOT, e['path']))

    keep = [e for e in entries if 'kind' in e]
    small = sum(e['size'] for e in keep if e['kind'] == 'small')
    big = sum(e['size'] for e in keep if e['kind'] == 'big')
    st = os.statvfs(ROOT); free = st.f_bavail * st.f_frsize
    json.dump({'root': ROOT, 'time': time.strftime('%F %T'), 'entries': entries, 'skipped_dirs': skipped_dirs,
               'links': links}, open(PLAN, 'w'), indent=0)

    L = []
    L.append(f'BACKUP PLAN {time.strftime("%F %T")} root {ROOT} tag {TAG}')
    L.append(f'keep: {len(keep)} files = {hsize(small + big)}  (big {sum(e["kind"] == "big" for e in keep)} files {hsize(big)}, '
             f'small {sum(e["kind"] == "small" for e in keep)} files {hsize(small)} -> small_files.tar.gz)')
    L.append(f'disk free {hsize(free)}; temp needed <= {hsize(small)} for the tar.gz'
             + ('  !! NOT ENOUGH' if small > free - (300 << 20) else ''))
    L.append('== top-level size (all files) ==')
    tops = {}
    for e in entries:
        tops[e['path'].split('/')[0]] = tops.get(e['path'].split('/')[0], 0) + e['size']
    for t, s in sorted(tops.items(), key=lambda x: -x[1]):
        L.append(f'  {hsize(s):>7}  {t}')
    L.append(f'== kept, >= {hsize(SHOW)} (files >= {hsize(SMALL)} are uploaded alone, the rest go into small_files.tar.gz) ==')
    for e in sorted(keep, key=lambda e: e['path']):
        if e['size'] >= SHOW:
            L.append(f'  {hsize(e["size"]):>7}  {e["path"]}' + (f'  [{e["note"]}]' if 'note' in e else '')
                     + (f'  pt={json.dumps(e["pt"])}' if 'pt' in e else ''))
    L.append(f'== kept, < {hsize(SHOW)}: count and size per folder ==')
    fold = {}
    for e in keep:
        if e['size'] < SHOW:
            k = os.path.dirname(e['path']) or '.'
            c, s = fold.get(k, (0, 0)); fold[k] = (c + 1, s + e['size'])
    for k, (c, s) in sorted(fold.items()):
        L.append(f'  {c:5d} files {hsize(s):>7}  {k}/')
    L.append('== NOT backed up ==')
    for reason in ('on_v1.0', 'resume', 'soup', 'pattern', 'dup', 'in_git'):
        sel = [e for e in entries if e.get('skip') == reason]
        if not sel:
            continue
        L.append(f'  [{reason}] {len(sel)} files {hsize(sum(e["size"] for e in sel))}')
        for e in sorted(sel, key=lambda e: -e['size'])[: (8 if reason in ('in_git', 'pattern') else 40)]:
            L.append(f'     {hsize(e["size"]):>7}  {e["path"]}  ({e["why"]})'
                     + (f'  pt={json.dumps(e["pt"])}' if 'pt' in e else ''))
        if reason in ('in_git', 'pattern') and len(sel) > 8:
            L.append(f'     ... {len(sel) - 8} more')
    for full, why, s in skipped_dirs:
        L.append(f'  [{why}] {hsize(s):>7}  {os.path.relpath(full, ROOT)}/')
    for l in links:
        L.append(f'  [symlink, not followed] {os.path.relpath(l, ROOT)} -> {os.readlink(l)}')
    L.append('== key files for continuing elsewhere (listwise, test scoring, fusion, era) ==')
    kept = {e['path'] for e in keep}
    for k in KEY_FILES:
        hits = sorted(p for p in kept if p.endswith('/v2_outputs/' + k) or fnmatch.fnmatch(p, '*/v2_outputs/' + k))
        L.append(f'  {"kept   " if hits else "MISSING"} {k}' + (f'  ({len(hits)} files: {hits[0]}{" ..." if len(hits) > 1 else ""})' if hits else ''))
    rep = '\n'.join(L)
    open(os.path.join(LOGDIR, 'backup_plan.txt'), 'w').write(rep + '\n')
    say(rep)
    say(f'BACKUP_PLAN DONE -> {PLAN} | report {os.path.join(LOGDIR, "backup_plan.txt")}')


# ------------------------------------------------------------------ GitHub
def _conn(url):
    u = urllib.parse.urlsplit(url)
    proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    if u.scheme == 'https':
        ctx = ssl.create_default_context(cafile=os.environ.get('SSL_CERT_FILE') or None)
        if proxy:
            p = urllib.parse.urlsplit(proxy)
            c = http.client.HTTPSConnection(p.hostname, p.port or 80, context=ctx, timeout=600)
            c.set_tunnel(u.hostname, u.port or 443)
        else:
            c = http.client.HTTPSConnection(u.hostname, u.port or 443, context=ctx, timeout=600)
    else:
        c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    return c, (u.path + ('?' + u.query if u.query else ''))


def gh(method, url, body=None, headers=None, ok=(200, 201, 204)):
    """One GitHub call. 5xx/429/network errors are retried, except for uploads (put() retries those itself,
    because a broken upload can leave a half-made asset that has to be deleted first)."""
    h = {'Authorization': 'Bearer ' + os.environ['GH_TOKEN'], 'Accept': 'application/vnd.github+json',
         'User-Agent': 'backup-work', 'X-GitHub-Api-Version': '2022-11-28'}
    h.update(headers or {})
    tries = 1 if method == 'POST' else 5
    for attempt in range(tries):
        c, path = _conn(url)
        try:
            if body is not None and hasattr(body, 'read'):
                c.putrequest(method, path, skip_accept_encoding=True)
                for k, v in h.items():
                    c.putheader(k, v)
                c.endheaders()
                body.seek_start()
                while True:
                    b = body.read(4 << 20)
                    if not b:
                        break
                    c.send(b)
            else:
                c.request(method, path, body=body, headers=h)
            r = c.getresponse(); data = r.read()
            if r.status in ok:
                return json.loads(data) if data else None
            msg = f'{method} {url.split("?")[0]} -> HTTP {r.status} {data[:300]!r}'
            if r.status < 500 and r.status != 429:
                raise RuntimeError(msg)
            say('  ' + msg + f' (attempt {attempt + 1}/{tries})')
        except (OSError, http.client.HTTPException) as ex:
            say(f'  network error {type(ex).__name__}: {ex} (attempt {attempt + 1}/{tries})')
            if tries == 1:
                raise RuntimeError(f'{method} failed: {ex}')
        finally:
            c.close()
        if attempt + 1 < tries:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'{method} {url.split("?")[0]} failed {tries} times')


class Range:
    """File slice read as a request body, so big files are split without writing temp copies."""
    def __init__(self, path, start, length):
        self.f = open(path, 'rb'); self.start = start; self.length = length; self.left = length

    def seek_start(self):
        self.f.seek(self.start); self.left = self.length

    def read(self, n):
        if self.left <= 0:
            return b''
        b = self.f.read(min(n, self.left)); self.left -= len(b); return b


def release():
    rs = gh('GET', f'{API}/repos/{REPO}/releases?per_page=100')
    r = next((x for x in rs if x['tag_name'] == TAG), None)
    if r is None:
        sys.exit(f'no release with tag {TAG}: create it on GitHub (Releases -> Draft a new release -> tag {TAG} '
                 f'-> "Save draft", NOT publish)')
    if not r.get('draft'):
        say(f'WARNING: release {TAG} is PUBLISHED (public). Course data should stay in a draft.')
    assets, page = [], 1
    while True:
        a = gh('GET', f'{API}/repos/{REPO}/releases/{r["id"]}/assets?per_page=100&page={page}')
        assets += a
        if len(a) < 100:
            break
        page += 1
    return r, {a['name']: a for a in assets}


def put(rid, have, name, path, start, length):
    a = have.get(name)
    if a and a['size'] == length and a.get('state', 'uploaded') == 'uploaded':
        say(f'  have {name} ({hsize(length)})'); return 'have'
    if a:
        gh('DELETE', f'{API}/repos/{REPO}/releases/assets/{a["id"]}')
    t = time.time()
    url = f'{UPL}/repos/{REPO}/releases/{rid}/assets?name={urllib.parse.quote(name)}'
    for attempt in range(4):
        try:
            r = gh('POST', url, body=Range(path, start, length),
                   headers={'Content-Type': 'application/octet-stream', 'Content-Length': str(length)})
            break
        except RuntimeError as ex:
            say(f'  upload failed ({attempt + 1}/4): {ex}')
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
            _, cur = release()          # remove a half-made asset of the same name before trying again
            if name in cur:
                gh('DELETE', f'{API}/repos/{REPO}/releases/assets/{cur[name]["id"]}')
    if r['size'] != length:
        raise RuntimeError(f'{name}: uploaded size {r["size"]} != {length}')
    have[name] = r
    say(f'  ok {name} ({hsize(length)}, {length / max(time.time() - t, 1e-3) / 2**20:.0f} MB/s)')
    return 'ok'


def extract_parts(src, dst):
    """Keep what a left-out checkpoint has that nothing kept has: non-tensor fields, and model tensors that are
    missing from (or differ from) weights.pt in the same folder; without such a sibling only tensors <= 100k numbers
    (heads, biases). Encoder layers are not copied (a last.pt holds the same model as weights.pt)."""
    import torch
    ck = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
    sib = os.path.join(os.path.dirname(src), 'weights.pt')
    ref = {}
    if os.path.basename(src) != 'weights.pt' and os.path.exists(sib):
        r = torch.load(sib, map_location='cpu', mmap=True, weights_only=False)
        ref = r.get('model_state_dict', r.get('model', {})) if isinstance(r, dict) else {}
    out = {'source': src, 'compared_with': sib if ref else None}
    if isinstance(ck, dict):
        for k, v in ck.items():
            if k in ('model_state_dict', 'model') and isinstance(v, dict):
                keep = {}
                for n, t in v.items():
                    if not hasattr(t, 'numel'):
                        continue
                    if ref:
                        if n not in ref or ref[n].shape != t.shape or not torch.equal(ref[n], t):
                            keep[n] = t.clone()
                    elif t.numel() <= 100_000:
                        keep[n] = t.clone()
                out['tensors'] = keep
                out['all_shapes'] = {n: tuple(t.shape) for n, t in v.items() if hasattr(t, 'shape')}
            elif k in ('args', 'step', 'epoch', 'fold', 'soup_of', 'soup_w', 'dim'):
                out[k] = v
    torch.save(out, dst)
    n = len(out.get('tensors', {}))
    return n


def upload():
    if not os.environ.get('GH_TOKEN'):
        sys.exit('GH_TOKEN is not set: run   read -s GH_TOKEN && export GH_TOKEN   first')
    if not os.path.exists(PLAN):
        sys.exit('run the plan first')
    P = json.load(open(PLAN)); E = P['entries']
    age = (time.time() - os.path.getmtime(PLAN)) / 60
    say(f'plan from {P["time"]} ({age:.0f} min ago)')
    if age > 30 and os.environ.get('OLD_PLAN') != '1':
        sys.exit('the plan is older than 30 min: run the plan again first (or OLD_PLAN=1 to use it anyway)')
    r, have = release()
    say(f'release {TAG} id {r["id"]} draft={r.get("draft")} | {len(have)} assets already there')
    stamp = time.strftime('%Y%m%d')

    # 1) small parts of left-out checkpoints, then the small-file tar
    parts = []
    for e in E:
        if e.get('parts'):
            src = os.path.join(ROOT, e['path'])
            dst = os.path.join(TMP, 'parts', e['path'] + '.parts.pt')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                try:
                    n = extract_parts(src, dst)
                    say(f'  parts {e["path"]} -> {hsize(os.path.getsize(dst))} ({n} tensors not in weights.pt / small)')
                except Exception as ex:  # noqa
                    sys.exit(f'could not extract small parts of {e["path"]}: {ex} -> nothing uploaded; ask before going on')
            parts.append((dst, 'backup_parts/' + e['path'] + '.parts.pt'))
    small = [e for e in E if e.get('kind') == 'small']
    tgz = os.path.join(TMP, 'small_files.tar.gz')
    say(f'packing {len(small)} small files + {len(parts)} parts files -> {tgz}')
    with tarfile.open(tgz, 'w:gz', compresslevel=3) as tf:
        for e in small:
            full = os.path.join(ROOT, e['path'])
            if os.path.exists(full):
                e['sha256'] = sha256(full); e['size'] = os.path.getsize(full)
                tf.add(full, arcname=e['path'], recursive=False)
            else:
                e['missing'] = True
        for dst, arc in parts:
            tf.add(dst, arcname=arc)
    say(f'  small_files.tar.gz {hsize(os.path.getsize(tgz))}')

    # 2) big files: sha256 now (the size in the plan may be stale for a growing file)
    jobs = []
    for e in E:
        if e.get('kind') != 'big':
            continue
        full = os.path.join(ROOT, e['path'])
        if not os.path.exists(full):
            e['missing'] = True; say(f'  MISSING now: {e["path"]}'); continue
        e['size'] = os.path.getsize(full); e['sha256'] = sha256(full)
        base = asset_name(e['path']); n = max(1, -(-e['size'] // CHUNK))
        e['assets'] = [{'name': base if n == 1 else f'{base}.part{i:02d}', 'offset': i * CHUNK,
                        'length': min(CHUNK, e['size'] - i * CHUNK)} for i in range(n)]
        jobs += [(full, a) for a in e['assets']]
    tot = sum(a['length'] for _, a in jobs)
    say(f'uploading {len(jobs)} assets, {hsize(tot)}')
    t0, done = time.time(), 0
    for i, (full, a) in enumerate(jobs):
        say(f'[{i + 1}/{len(jobs)}] {os.path.relpath(full, ROOT)}')
        put(r['id'], have, a['name'], full, a['offset'], a['length'])
        done += a['length']
        el = time.time() - t0
        say(f'  progress {hsize(done)}/{hsize(tot)}  elapsed {el / 60:.1f} min')

    # 3) small-file tar (replaced on every run; split like a big file if > CHUNK_MB), then manifest + report
    size = os.path.getsize(tgz); n = max(1, -(-size // CHUNK))
    P['small_tar'] = {'name': 'small_files.tar.gz', 'size': size, 'sha256': sha256(tgz),
                      'assets': [{'name': 'small_files.tar.gz' if n == 1 else f'small_files.tar.gz.part{i:02d}',
                                  'offset': i * CHUNK, 'length': min(CHUNK, size - i * CHUNK)} for i in range(n)]}
    for a in P['small_tar']['assets']:        # content changes every run even when the size does not
        if a['name'] in have:
            gh('DELETE', f'{API}/repos/{REPO}/releases/assets/{have[a["name"]]["id"]}'); have.pop(a['name'])
        put(r['id'], have, a['name'], tgz, a['offset'], a['length'])
    P['uploaded'] = time.strftime('%F %T'); P['tag'] = TAG; P['repo'] = REPO
    man = os.path.join(TMP, 'backup_manifest.json')
    json.dump(P, open(man, 'w'), indent=0)
    for name, path in (('backup_manifest.json', man), ('backup_plan.txt', os.path.join(LOGDIR, 'backup_plan.txt'))):
        if name in have:
            gh('DELETE', f'{API}/repos/{REPO}/releases/assets/{have[name]["id"]}'); have.pop(name)
        put(r['id'], have, name, path, 0, os.path.getsize(path))
    json.dump(P, open(os.path.join(TMP, f'backup_manifest_{stamp}.json'), 'w'), indent=0)
    say(f'BACKUP UPLOAD DONE {time.strftime("%F %T")} -> release {TAG}; next: python backup_work.py verify')


def verify():
    r, have = release()
    man = os.path.join(TMP, 'backup_manifest.json')
    P = json.load(open(man)) if os.path.exists(man) else None
    if P is None:
        sys.exit('no local manifest: run upload first')
    bad = 0
    want = [(a['name'], a['length'], e.get('sha256') if len(e['assets']) == 1 else None)
            for e in P['entries'] if 'assets' in e for a in e['assets']]
    st = P['small_tar']
    want += [(a['name'], a['length'], st['sha256'] if len(st['assets']) == 1 else None) for a in st['assets']]
    want += [('backup_manifest.json', None, None)]
    for name, size, sha in want:
        a = have.get(name)
        if a is None:
            say(f'MISSING {name}'); bad += 1; continue
        if size is not None and a['size'] != size:
            say(f'SIZE MISMATCH {name} {a["size"]} != {size}'); bad += 1; continue
        dg = (a.get('digest') or '').replace('sha256:', '')
        if sha and dg and dg != sha:
            say(f'SHA MISMATCH {name}'); bad += 1; continue
        say(f'OK {name} {hsize(a["size"])}' + (' sha256 checked by GitHub digest' if sha and dg else ''))
    n_keep = sum(1 for e in P['entries'] if e.get('kind') and not e.get('missing'))
    say(f'{len(want)} assets checked, {n_keep} files covered, release draft={r.get("draft")}')
    say('BACKUP VERIFY OK' if bad == 0 else f'BACKUP VERIFY FAILED ({bad})')
    sys.exit(1 if bad else 0)


def restore(dest):
    # RESTORE_SKIP: regex on the old path; matching big files are not downloaded (e.g. 'attn_feats/|_vecs\\.npy')
    SKIP = os.environ.get('RESTORE_SKIP', '')
    if not os.environ.get('GH_TOKEN'):
        sys.exit('GH_TOKEN is not set (draft assets need it): read -s GH_TOKEN && export GH_TOKEN')
    dest = os.path.abspath(os.path.expanduser(dest)); dl = os.path.join(dest, '_backup_download')
    os.makedirs(dl, exist_ok=True)
    r, have = release()

    def get(name):
        out = os.path.join(dl, name)
        if os.path.exists(out) and os.path.getsize(out) == have[name]['size']:
            return out
        url = f'{API}/repos/{REPO}/releases/assets/{have[name]["id"]}'
        subprocess.run(['curl', '-sSfL', '--retry', '4', '-H', 'Authorization: Bearer ' + os.environ['GH_TOKEN'],
                        '-H', 'Accept: application/octet-stream', url, '-o', out], check=True)
        return out
    P = json.load(open(get('backup_manifest.json')))
    tgz = os.path.join(dl, 'small_files.tar.gz.joined')
    with open(tgz, 'wb') as w:
        for a in P['small_tar']['assets']:
            with open(get(a['name']), 'rb') as f:
                for b in iter(lambda: f.read(8 << 20), b''):
                    w.write(b)
    assert sha256(tgz) == P['small_tar']['sha256'], 'small_files.tar.gz sha256 mismatch'
    with tarfile.open(tgz) as tf:
        tf.extractall(dest, filter='data') if sys.version_info >= (3, 12) else tf.extractall(dest)
    os.remove(tgz)
    for a in P['small_tar']['assets']:
        os.remove(os.path.join(dl, a['name']))
    bad = 0
    for e in P['entries']:
        if e.get('kind') == 'small' and not e.get('missing'):
            if sha256(os.path.join(dest, e['path'])) != e['sha256']:
                say(f'SHA MISMATCH {e["path"]}'); bad += 1
        if 'assets' not in e:
            continue
        if SKIP and re.search(SKIP, e['path']):
            say(f'skip (RESTORE_SKIP) {e["path"]}'); continue
        out = os.path.join(dest, e['path'])
        if os.path.exists(out) and os.path.getsize(out) == e['size'] and sha256(out) == e['sha256']:
            say(f'have {e["path"]}'); continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + '.part', 'wb') as w:
            for a in e['assets']:
                say(f'download {a["name"]} ({hsize(a["length"])})')
                p = get(a['name'])
                with open(p, 'rb') as f:
                    for b in iter(lambda: f.read(8 << 20), b''):
                        w.write(b)
                os.remove(p)
        if sha256(out + '.part') != e['sha256']:
            say(f'SHA MISMATCH {e["path"]}'); bad += 1; continue
        os.replace(out + '.part', out); say(f'ok {e["path"]}')
    say(f'restored into {dest} (paths relative to the old {P["root"]}); not in the backup: see backup_plan.txt')
    say('BACKUP RESTORE OK' if bad == 0 else f'BACKUP RESTORE FAILED ({bad})')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    if cmd == 'plan':
        plan()
    elif cmd == 'upload':
        upload()
    elif cmd == 'verify':
        verify()
    elif cmd == 'restore':
        restore(sys.argv[sys.argv.index('--dest') + 1] if '--dest' in sys.argv else './restore')
    else:
        sys.exit(__doc__)
