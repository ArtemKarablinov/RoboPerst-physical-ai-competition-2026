"""Build and run the image on a machine where Docker is not available, such as a notebook server.

It reads the Dockerfile and runs it step by step. Each stage is a directory, each RUN goes through PRoot, which needs no
special rights, and COPY makes hard links. It knows only the instructions that this Dockerfile uses.

    curl -fsSL -o proot https://github.com/proot-me/proot/releases/download/v5.4.1/proot && chmod +x proot
    python3 tools/build_without_docker.py build --work /big/disk/roboperst --proot ./proot --token-file ~/.hf_token
    python3 tools/build_without_docker.py run   --work /big/disk/roboperst --proot ./proot            # start the server
    python3 tools/build_without_docker.py run   --work /big/disk/roboperst --proot ./proot -- /bin/sh # or a command

It needs amd64 Linux, Python 3.10 or later, curl, tar, and about 60 GB of free disk on one file system.
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('action', choices=('build', 'run'))
ap.add_argument('--work', required=True, help='a directory for the stages; `build` wants it new or empty')
ap.add_argument('--proot', required=True, help='the PRoot program')
ap.add_argument('--token-file', help='a file with a Hugging Face read token (build)')
ap.add_argument('--until', help='stop after this stage (build)')
ap.add_argument('--bind', action='append', default=[], metavar='HOST:GUEST', help='show a host path inside (run)')
argv = sys.argv[1:]
cut = argv.index('--') if '--' in argv else len(argv)
args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]  # what follows -- runs instead of the server
CTX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK, PROOT = os.path.abspath(args.work), os.path.abspath(args.proot)
TOK, UNTIL = os.path.abspath(os.path.expanduser(args.token_file or '/dev/null')), args.until


def nvidia_libraries():
    """The driver's libraries, linked into one directory: the image finds them through LD_LIBRARY_PATH."""
    found = f'{WORK}/nvidia'
    shutil.rmtree(found, ignore_errors=True)
    os.makedirs(found)
    places = ['/usr/lib/x86_64-linux-gnu', '/usr/lib64', '/usr/local/nvidia/lib64', *os.environ.get('LD_LIBRARY_PATH', '').split(':')]
    for place in filter(os.path.isdir, places):
        for name in os.listdir(place):
            if re.match(r'(libcuda|libnvidia|libnvcuvid).*\.so', name) and not os.path.lexists(f'{found}/{name}'):
                shutil.copy2(f'{place}/{name}', f'{found}/{name}', follow_symlinks=False)
    return found


if args.action == 'run':
    final = json.load(open(f'{WORK}/stages.json'))['final']
    env = {'HOME': '/root', 'PYTHONDONTWRITEBYTECODE': '1', **final['env'], 'LD_LIBRARY_PATH': '/nvidia'}
    binds = ['/dev', '/proc', '/sys', '/etc/resolv.conf', '/etc/hosts', f'{nvidia_libraries()}:/nvidia', *args.bind]
    os.execve(PROOT, [PROOT, '-0', '-r', final['root'], *(x for b in binds for x in ('-b', b)), '-w', final['wd'],
                      *(command or final['entry'])], env)

os.makedirs(WORK, exist_ok=True)
if not args.token_file:
    raise SystemExit('--token-file is needed to download the FLUX weights')
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.0f}s {time.strftime("%H:%M:%S")}]', *a, flush=True)
def df(): s = os.statvfs(WORK); return f'{s.f_bavail*s.f_frsize/1e9:.0f} GB free'
def sh(c, **k): subprocess.run(c, check=True, **k)

# --- registry
def get(url, hdr, dst=None):
    if dst is None:
        return urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60).read()
    h = [x for k, v in hdr.items() for x in ('-H', f'{k}: {v}')]
    sh(['curl', '-fsSL', '--retry', '8', '--retry-all-errors', '-o', dst, *h, url])
ACC = 'application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json'
def pull(ref, root):
    name, dig = ref.split('@'); name = re.sub(r':[^/]*$', '', name)
    if name.startswith('ghcr.io/'):
        repo = name[8:]; base = f'https://ghcr.io/v2/{repo}'; auth = f'https://ghcr.io/token?scope=repository:{repo}:pull'
    else:
        repo = name; base = f'https://registry-1.docker.io/v2/{repo}'; auth = f'https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull'
    tok = lambda: {'Authorization': 'Bearer ' + json.loads(get(auth, {}))['token']}
    m = json.loads(get(f'{base}/manifests/{dig}', {**tok(), 'Accept': ACC}))
    if 'manifests' in m:
        d = next(x['digest'] for x in m['manifests'] if x['platform']['os'] == 'linux' and x['platform']['architecture'] == 'amd64')
        m = json.loads(get(f'{base}/manifests/{d}', {**tok(), 'Accept': ACC}))
    cfg = json.loads(get(f'{base}/blobs/{m["config"]["digest"]}', tok()))
    os.makedirs(root); tmp = f'{WORK}/blobs'; os.makedirs(tmp, exist_ok=True)
    def fetch(l):
        p = f'{tmp}/{l["digest"][7:]}'; get(f'{base}/blobs/{l["digest"]}', tok(), p)
        out = subprocess.run(['sha256sum', p], capture_output=True, text=True, check=True).stdout.split()[0]
        assert out == l['digest'][7:], l['digest']; return p
    log('pull', ref[:60], len(m['layers']), 'layers', round(sum(l['size'] for l in m['layers'])/1e9, 1), 'GB')
    with cf.ThreadPoolExecutor(4) as ex:
        for i, (l, f) in enumerate([(l, ex.submit(fetch, l)) for l in m['layers']]):
            p = f.result()
            r = subprocess.run(['tar', '-xzf', p, '-C', root, '--no-same-owner', '--delay-directory-restore', '--exclude=dev/*'], capture_output=True, text=True)
            if r.returncode: log('tar', i, r.stderr[-300:]); raise SystemExit(1)
            for w in subprocess.run(['find', root, '-name', '.wh.*'], capture_output=True, text=True).stdout.split('\n'):
                if w:
                    d, b = os.path.split(w); os.unlink(w)
                    if b != '.wh..wh..opq':
                        v = os.path.join(d, b[4:]); shutil.rmtree(v) if os.path.isdir(v) and not os.path.islink(v) else os.path.lexists(v) and os.unlink(v)
            os.unlink(p)
            if l['size'] > 3e8: log(' layer', i, round(l['size']/1e9, 1), 'GB', df())
    return dict(e.split('=', 1) for e in cfg['config'].get('Env', []) ), cfg['config'].get('WorkingDir') or '/'

# --- parse
text = open(f'{CTX}/Dockerfile').read(); lines = []; cur = ''
for ln in text.split('\n'):
    if ln.lstrip().startswith('#') : continue
    if not ln.strip() and not cur: continue
    if ln.rstrip().endswith('\\'): cur += ln.rstrip()[:-1]
    else: lines.append((cur + ln).strip()); cur = ''
stages = {}
def subst(s, env): return re.sub(r'\$\{?(\w+)\}?', lambda m: env.get(m.group(1), ''), s)
st = None
for line in lines:
    op, rest = line.split(None, 1)
    if op == 'FROM':
        if st and UNTIL == st['name']: break
        ref, name = re.match(r'(\S+)\s+AS\s+(\S+)', rest).groups(); root = f'{WORK}/{name}'
        if ref in stages:
            log('== stage', name, 'from', ref); sh(['cp', '-al', stages[ref]['root'], root]); st = dict(name=name, root=root, env=dict(stages[ref]['env']), args={}, wd=stages[ref]['wd'])
        else:
            log('== stage', name, 'from image'); env, wd = pull(ref, root); st = dict(name=name, root=root, env=env, args={}, wd=wd)
        stages[name] = st
    elif op == 'ARG': k, _, v = rest.partition('='); st['args'][k] = v
    elif op == 'ENV':
        for k, v in [x.split('=', 1) for x in shlex.split(rest)]: st['env'][k] = v
    elif op == 'WORKDIR': st['wd'] = rest; os.makedirs(st['root'] + rest, exist_ok=True)
    elif op == 'COPY':
        m = re.match(r'(?:--from=(\S+)\s+)?(.*)', rest); *srcs, dst = m.group(2).split(); fr = stages[m.group(1)]['root'] if m.group(1) else CTX
        D = st['root'] + dst; log('COPY', rest)
        for s in srcs:
            S = os.path.join(fr, s.lstrip('/'))
            link = ['-al'] if m.group(1) else ['-a']
            if os.path.isdir(S) and not os.path.islink(S): os.makedirs(D, exist_ok=True); sh(['cp', *link, '-f', S.rstrip('/') + '/.', D])
            else:
                os.makedirs(D if dst.endswith('/') else os.path.dirname(D), exist_ok=True); sh(['cp', *link, '-f', S, D])
    elif op == 'RUN':
        sec = re.match(r'--mount=type=secret,id=(\w+)\S*\s+(.*)', rest, re.S); cmd = sec.group(2) if sec else rest
        env = {'HOME': '/root', **st['env'], **st['args'], 'PROOT_NO_SECCOMP': os.environ.get('PROOT_NO_SECCOMP', '0')}
        if env['PROOT_NO_SECCOMP'] == '0': env.pop('PROOT_NO_SECCOMP')
        os.makedirs(st['root'] + '/tmp', exist_ok=True)
        a = [PROOT, '-0', '-r', st['root'], '-b', '/dev', '-b', '/proc', '-b', '/sys', '-b', '/etc/resolv.conf', '-b', '/etc/hosts', '-w', st['wd']]
        if sec: a += ['-b', f'{TOK}:/run/secrets/{sec.group(1)}']
        log('RUN', re.sub(r'\s+', ' ', cmd)[:150]); t = time.time()
        r = subprocess.run([*a, '/bin/sh', '-c', cmd], env=env)
        log(f'  -> rc {r.returncode} in {time.time()-t:.0f}s, {df()}')
        if r.returncode: raise SystemExit(r.returncode)
    elif op == 'ENTRYPOINT': st['entry'] = json.loads(rest)
    else: log(op, '(no file change)')
json.dump({k: {x: v.get(x) for x in ('root', 'env', 'wd', 'entry')} for k, v in stages.items()}, open(f'{WORK}/stages.json', 'w'), indent=1)
log('DONE', df())
