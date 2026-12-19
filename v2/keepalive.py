"""Keep a SageMaker notebook instance from idle-stopping while a terminal job runs, without opening a notebook.

SageMaker's idle auto-stop only looks at Jupyter kernels (GET /api/sessions): a busy kernel means "not idle",
terminals are ignored. This script asks the local Jupyter server for a kernel session (keepalive_job.ipynb,
reused if it exists) and runs in it:  while a job.sh process exists: sleep 60.  The kernel stays busy while
the job runs; afterwards it is idle again and the normal 60-min idle timer applies.
job.sh calls it automatically; by hand:  python v2/keepalive.py   (needs a python with tornado, e.g. the
JupyterSystemEnv one).  Prints KEEPALIVE OK / KEEPALIVE FAILED.
"""
import json, sys, time, uuid, ssl, datetime
from urllib.parse import quote
from tornado import httpclient, websocket, ioloop, gen

CODE = """import time, subprocess
while subprocess.run("pgrep -f '[j]ob.sh'", shell=True).returncode == 0:
    time.sleep(60)
print('no job running')"""
PATH = 'keepalive_job.ipynb'
BASES = ['https://localhost:8443', 'http://localhost:8888', 'https://localhost:8888', 'http://localhost:8443']


async def req(base, path, method='GET', body=None, headers=None):
    r = httpclient.HTTPRequest(base + path, method=method, body=body, headers=headers or {},
                               validate_cert=False, request_timeout=20, follow_redirects=False)
    return await httpclient.AsyncHTTPClient().fetch(r, raise_error=False)


async def find_base():
    for b in BASES:
        try:
            r = await req(b, '/api/sessions')
            if r.code == 200:
                return b
        except Exception:
            pass
    return None


async def xsrf_headers(base):
    # POST needs the _xsrf cookie + matching header (no token auth on SageMaker's local server)
    for p in ['/tree', '/lab', '/login', '/']:
        try:
            r = await req(base, p)
        except Exception:
            continue
        for c in r.headers.get_list('Set-Cookie'):
            if c.startswith('_xsrf='):
                v = c.split(';')[0].split('=', 1)[1]
                return {'X-XSRFToken': v, 'Cookie': '_xsrf=' + v}
    return {}


async def main():
    base = await find_base()
    if not base:
        print('KEEPALIVE FAILED: no local Jupyter server answered /api/sessions'); return 1
    sessions = json.loads((await req(base, '/api/sessions')).body)
    s = next((x for x in sessions if x.get('path') == PATH and x.get('kernel')), None)
    if s is None:
        specs = json.loads((await req(base, '/api/kernelspecs')).body)
        body = json.dumps({'path': PATH, 'name': PATH, 'type': 'notebook', 'kernel': {'name': specs['default']}})
        h = dict(await xsrf_headers(base), **{'Content-Type': 'application/json'})
        r = await req(base, '/api/sessions', 'POST', body, h)
        if r.code not in (200, 201):
            print('KEEPALIVE FAILED: could not create a kernel session:', r.code, r.body[:200]); return 1
        s = json.loads(r.body)
    kid = s['kernel']['id']
    if s['kernel'].get('execution_state') == 'busy':
        print('KEEPALIVE OK: kernel', kid, 'already busy (', PATH, ')'); return 0
    sid = uuid.uuid4().hex
    ws_url = base.replace('http', 'ws', 1) + f'/api/kernels/{kid}/channels?session_id={sid}'
    ws = await websocket.websocket_connect(httpclient.HTTPRequest(ws_url, validate_cert=False,
                                                                  headers=await xsrf_headers(base)))
    msg = {'header': {'msg_id': uuid.uuid4().hex, 'username': 'job', 'session': sid, 'msg_type': 'execute_request',
                      'version': '5.3', 'date': datetime.datetime.now(datetime.timezone.utc).isoformat()},
           'parent_header': {}, 'metadata': {}, 'channel': 'shell', 'buffers': [],
           'content': {'code': CODE, 'silent': False, 'store_history': False, 'user_expressions': {},
                       'allow_stdin': False, 'stop_on_error': True}}
    ws.write_message(json.dumps(msg))
    state = None
    for _ in range(20):                                   # confirm the kernel reports busy
        await gen.sleep(1)
        for x in json.loads((await req(base, '/api/sessions')).body):
            if x['kernel']['id'] == kid:
                state = x['kernel'].get('execution_state')
        if state == 'busy':
            break
    ws.close()
    if state == 'busy':
        print('KEEPALIVE OK: kernel', kid, 'busy while job.sh runs (session', PATH + ')'); return 0
    print('KEEPALIVE FAILED: kernel state', state, '-> run the keep-alive cell in a notebook instead'); return 1


if __name__ == '__main__':
    sys.exit(ioloop.IOLoop.current().run_sync(main))
