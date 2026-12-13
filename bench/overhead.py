"""Measure what InferDeck costs on both machines while requests run on a monitored Linux host (Windows client).

    python bench/overhead.py --ssh gpubox --model MODEL --out evidence/bench/VERSION-overhead.json

The same request is sent from this computer to an OpenAI-compatible server on the host in three variants:

    none      no InferDeck anywhere
    local     `inferdeck.py --local` on this computer (the host is not monitored)
    overview  `inferdeck.py` with the SSH overview on this computer, monitoring the host

Each trial starts its variant, waits --warmup seconds, then holds a fixed window of --window seconds in which
--requests requests run one after another: a fresh prompt each time (a random nonce in front of the same text, so
no prefix is reused), the same model, the same output limit, temperature 0. Rounds rotate the order of the variants.

Measured per trial:
  this computer  CPU time, private bytes and working set of InferDeck and of its SSH client (the process tree of
                 the started monitor, sampled once a second; a process that lives less than a second can be missed)
  the host       CPU time and resident memory of the probe and its helper processes (children still running plus
                 the CPU time of children already reaped), and of the sshd session that carries it; three
                 snapshots per window through one sampler that stays connected in every variant
  the client     time to first token and decode rate per request, beside the server's own figures when its
                 usage block carries them

The request goes through a local port forward opened by this script. Run it only while nobody else uses the
server: a trial is flagged when the server reports another request beside ours.
"""
import argparse
import base64
import ctypes
import json
import os
import random
import re
import statistics
import string
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import cpu_seconds, kernel32, memory          # noqa: E402  (Windows process counters)

REPO = Path(__file__).resolve().parent.parent
VARIANTS = {'none': None, 'local': ['--local'], 'overview': []}
ORDERS = [('none', 'local', 'overview'), ('local', 'overview', 'none'), ('overview', 'none', 'local'),
          ('none', 'overview', 'local'), ('overview', 'local', 'none'), ('local', 'none', 'overview')]

# Runs on the host: one JSON line per "snap" with the probe's process tree.
SAMPLER = r'''
import json, os, sys, time
TICK, PAGE = os.sysconf('SC_CLK_TCK'), os.sysconf('SC_PAGE_SIZE')

def stat(pid):
    try:
        raw = open('/proc/%d/stat' % pid).read()
        comm, f = raw[raw.index('(')+1:raw.rindex(')')], raw[raw.rindex(')')+2:].split()
        return dict(pid=pid, comm=comm, ppid=int(f[1]), own=(int(f[11])+int(f[12]))/TICK,
                    reaped=(int(f[13])+int(f[14]))/TICK, start=int(f[19]), rss=int(f[21])*PAGE)
    except (OSError, ValueError):
        return None

def argv(pid):
    try:
        return open('/proc/%d/cmdline' % pid, 'rb').read().decode('utf-8', 'replace').split('\0')[:-1]
    except OSError:
        return []

def pss(pid):
    try:
        for line in open('/proc/%d/smaps_rollup' % pid):
            if line.startswith('Pss:'):
                return int(line.split()[1])*1024
    except OSError:
        pass
    return None

def is_probe(pid):
    a = argv(pid)
    return len(a) == 6 and a[0].rsplit('/', 1)[-1].startswith('python3') and a[1:5] == ['-I', '-B', '-u', '-']

def snapshot():
    procs = {}
    for name in os.listdir('/proc'):
        if name.isdigit():
            row = stat(int(name))
            if row:
                procs[row['pid']] = row
    children = {}
    for row in procs.values():
        children.setdefault(row['ppid'], []).append(row['pid'])
    rows = []
    for probe in [pid for pid in procs if is_probe(pid)]:
        todo, tree = [probe], []
        while todo:
            pid = todo.pop()
            tree.append(pid)
            todo.extend(children.get(pid, []))
        for pid in tree:
            rows.append(dict(procs[pid], role='probe' if pid == probe else 'helper', pss=pss(pid)))
        parent = procs.get(procs[probe]['ppid'])
        for _ in range(4):                       # a login shell may sit between sshd and the probe
            if not parent:
                break
            if parent['comm'].startswith('sshd'):
                rows.append(dict(parent, role='sshd', pss=pss(parent['pid'])))
                break
            rows.append(dict(parent, role='shell', pss=pss(parent['pid'])))
            parent = procs.get(parent['ppid'])
    return dict(t=time.time(), cpus=os.cpu_count(), processes=rows)

for line in sys.stdin:
    if line.strip() == 'snap':
        print(json.dumps(snapshot()), flush=True)
    elif line.strip() == 'quit':
        break
'''


class ProcessEntry(ctypes.Structure):
    _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                ('szExeFile', wintypes.WCHAR*260)]


kernel32.Process32FirstW.argtypes = kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]


def process_tree(root):
    """{pid: image name} for the root and its descendants."""
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)                 # TH32CS_SNAPPROCESS
    entry = ProcessEntry()
    entry.dwSize = ctypes.sizeof(entry)
    table = {}
    ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
    while ok:
        table[entry.th32ProcessID] = (entry.th32ParentProcessID, entry.szExeFile.lower())
        ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    kernel32.CloseHandle(snapshot)
    tree, todo = {}, [root]
    while todo:
        pid = todo.pop()
        if pid in table and pid not in tree:
            tree[pid] = table[pid][1]
            todo.extend(child for child, (parent, _) in table.items() if parent == pid)
    return tree


def group(image):
    return 'ssh' if image == 'ssh.exe' else 'inferdeck' if image.startswith('python') else 'other'


class LocalSampler(threading.Thread):
    """Once a second: CPU time and memory of every process in the monitor's tree, by group."""

    def __init__(self, root):
        super().__init__(daemon=True)
        self.root, self.done = root, threading.Event()
        self.first, self.last, self.groups, self.samples = {}, {}, {}, []
        self.started = False

    def sample(self):
        now = dict(private={}, working_set={})
        for pid, image in process_tree(self.root).items():
            handle = kernel32.OpenProcess(0x1000, False, pid)             # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                continue
            cpu, (private, working) = cpu_seconds(handle), memory(handle)
            kernel32.CloseHandle(handle)
            if cpu is None:
                continue
            name = group(image)
            self.groups[pid] = name
            # A process that appears inside the window counts from its start, one already there from its first reading.
            self.first.setdefault(pid, cpu if not self.started else 0.0)
            self.last[pid] = cpu
            now['private'][name] = now['private'].get(name, 0)+(private or 0)
            now['working_set'][name] = now['working_set'].get(name, 0)+(working or 0)
        self.started = True
        self.samples.append(now)

    def run(self):
        self.sample()
        while not self.done.wait(1.0):
            self.sample()
        self.sample()

    def result(self, seconds):
        out = {}
        for name in ('inferdeck', 'ssh', 'other'):
            cpu = sum(self.last[pid]-self.first[pid] for pid in self.last if self.groups[pid] == name)
            private = [s['private'].get(name, 0) for s in self.samples]
            working = [s['working_set'].get(name, 0) for s in self.samples]
            if name == 'other' and not any(private) and not cpu:
                continue
            out[name] = dict(cpu_seconds=round(cpu, 3), cpu_percent_of_one_core=round(100*cpu/seconds, 3),
                             private_mib_mean=round(statistics.mean(private)/2**20, 1),
                             private_mib_max=round(max(private)/2**20, 1),
                             working_set_mib_mean=round(statistics.mean(working)/2**20, 1),
                             working_set_mib_max=round(max(working)/2**20, 1),
                             processes=sum(1 for pid in self.groups if self.groups[pid] == name))
        return out


def host_result(snapshots, seconds):
    """CPU time over the window and memory across the snapshots, for the probe with its helpers and for sshd."""
    first, last = snapshots[0], snapshots[-1]
    out = {}
    for label, roles in (('probe_and_helpers', ('probe', 'helper', 'shell')), ('sshd_session', ('sshd',))):
        # A helper that ended inside the window has passed its whole CPU time to its parent's "reaped" counter,
        # so the difference of the sums is the time spent inside the window.
        total = lambda snap: sum(p['own']+p['reaped'] for p in snap['processes'] if p['role'] in roles)
        rss = [sum(p['rss'] for p in snap['processes'] if p['role'] in roles) for snap in snapshots]
        pss = [sum(p['pss'] or 0 for p in snap['processes'] if p['role'] in roles) for snap in snapshots]
        cpu = total(last)-total(first)
        out[label] = dict(cpu_seconds=round(cpu, 3), cpu_percent_of_one_core=round(100*cpu/seconds, 3),
                          rss_mib_mean=round(statistics.mean(rss)/2**20, 1), rss_mib_max=round(max(rss)/2**20, 1),
                          pss_mib_mean=round(statistics.mean(pss)/2**20, 1),
                          processes=sorted({p['comm'] for snap in snapshots for p in snap['processes'] if p['role'] in roles}))
    out['probes'] = max(sum(1 for p in snap['processes'] if p['role'] == 'probe') for snap in snapshots)
    return out


class Host:
    """One SSH connection for the whole run: the port forward for the requests and the sampler on the host."""

    def __init__(self, alias, local_port, remote_port):
        boot = "python3 -I -u -c 'import base64,sys;exec(base64.b64decode(sys.stdin.readline()))'"
        self.process = subprocess.Popen(
            ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
             '-L', f'127.0.0.1:{local_port}:127.0.0.1:{remote_port}', alias, boot],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', creationflags=0x08000000)
        self.process.stdin.write(base64.b64encode(SAMPLER.encode()).decode()+'\n')
        self.process.stdin.flush()

    def snap(self):
        self.process.stdin.write('snap\n')
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def close(self):
        try:
            self.process.stdin.write('quit\n')
            self.process.stdin.flush()
            self.process.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read())


def busy(url):
    return [s.get('id') for s in get(url+'/slots') if s.get('state') or s.get('is_processing')]


def request(url, model, context, max_tokens):
    nonce = ''.join(random.choice(string.ascii_lowercase) for _ in range(24))
    body = dict(model=model, max_tokens=max_tokens, temperature=0, stream=True, stream_options=dict(include_usage=True),
                reasoning_effort='low', messages=[dict(role='user', content=(
                    f'[{nonce}]\n{context}\n\nExplain in detail, section by section, what this document describes.'))])
    call = urllib.request.Request(url+'/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    sent, first, usage = time.perf_counter(), None, {}
    with urllib.request.urlopen(call, timeout=300) as reply:
        for raw in reply:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            data = json.loads(line[5:])
            usage = data.get('usage') or usage
            for choice in data.get('choices') or []:
                delta = choice.get('delta') or {}
                if first is None and (delta.get('content') or delta.get('reasoning_content')):
                    first = time.perf_counter()
    end = time.perf_counter()
    engine = usage.get('gufo') if isinstance(usage.get('gufo'), dict) else {}
    generated = usage.get('completion_tokens') or 0
    return dict(
        ttft_s=round(first-sent, 3) if first else None, total_s=round(end-sent, 3),
        decode_tps=round((generated-1)/(end-first), 1) if first and generated > 1 and end > first else None,
        prompt_tokens=usage.get('prompt_tokens'), completion_tokens=generated,
        cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
        server_ttft_ms=engine.get('ttft_ms'), server_prefill_tps=usage.get('prompt_tokens_per_second'),
        server_decode_tps=usage.get('completion_tokens_per_second'),
        draft_accepted_pct=round(100*usage['draft_tokens_accepted']/usage['draft_tokens'], 1) if usage.get('draft_tokens') else None,
        others_at_admission=(engine['resident_requests_at_admission']-1) if 'resident_requests_at_admission' in engine else None)


def trial(variant, host, args, context, out_dir, index):
    monitor = log = sampler = None
    if VARIANTS[variant] is not None:
        log = open(out_dir / f'stdout-{variant}.bin', 'wb')
        monitor = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', 'inferdeck.py', *VARIANTS[variant]], cwd=REPO,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000,
                                   env=dict(os.environ, COLUMNS='120', LINES='30', PYTHONUTF8='1'))
    try:
        time.sleep(args.warmup)
        waited = time.time()
        while busy(args.url) and time.time()-waited < 180:
            time.sleep(2)
        snapshots = [host.snap()]
        if monitor:
            sampler = LocalSampler(monitor.pid)
            sampler.start()
        bytes0 = os.path.getsize(log.name) if log else 0
        began, requests = time.perf_counter(), []
        for n in range(args.requests):
            requests.append(request(args.url, args.model, context, args.max_tokens))
            if n == args.requests//2:
                snapshots.append(host.snap())
            time.sleep(args.gap)
        remaining = args.window-(time.perf_counter()-began)
        if remaining > 0:
            time.sleep(remaining)
        snapshots.append(host.snap())
        seconds = time.perf_counter()-began
        if sampler:
            sampler.done.set()
            sampler.join(5)
        result = dict(index=index, variant=variant, at=time.strftime('%H:%M:%S'), window_s=round(seconds, 1),
                      client=sampler.result(seconds) if sampler else {}, host=host_result(snapshots, seconds),
                      requests=requests,
                      output_bytes_per_second=round((os.path.getsize(log.name)-bytes0)/seconds) if log else None)
        expected = 1 if variant == 'overview' else 0
        result['flags'] = ([f"{result['host']['probes']} probes on the host, expected {expected}"]
                           if result['host']['probes'] != expected else []) + \
                          (['another request ran beside ours'] if any(r['others_at_admission'] for r in requests) else [])
        return result
    finally:
        if monitor:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(monitor.pid)], capture_output=True)
            log.close()
        time.sleep(args.settle)


def spread(values):
    values = [v for v in values if v is not None]
    return dict(median=round(statistics.median(values), 3), min=round(min(values), 3), max=round(max(values), 3),
                n=len(values)) if values else None


def summarise(trials):
    out = {}
    for variant in VARIANTS:
        rows = [t for t in trials if t['variant'] == variant]
        reqs = [r for t in rows for r in t['requests']]
        pick = lambda side, name, key: spread([t[side].get(name, {}).get(key, 0.0) for t in rows])
        out[variant] = dict(
            trials=len(rows), flagged=sum(1 for t in rows if t['flags']),
            client_inferdeck_cpu_percent_of_one_core=pick('client', 'inferdeck', 'cpu_percent_of_one_core'),
            client_ssh_cpu_percent_of_one_core=pick('client', 'ssh', 'cpu_percent_of_one_core'),
            client_inferdeck_private_mib=pick('client', 'inferdeck', 'private_mib_mean'),
            client_ssh_private_mib=pick('client', 'ssh', 'private_mib_mean'),
            host_probe_cpu_percent_of_one_core=pick('host', 'probe_and_helpers', 'cpu_percent_of_one_core'),
            host_probe_rss_mib=pick('host', 'probe_and_helpers', 'rss_mib_mean'),
            host_probe_pss_mib=pick('host', 'probe_and_helpers', 'pss_mib_mean'),
            host_sshd_cpu_percent_of_one_core=pick('host', 'sshd_session', 'cpu_percent_of_one_core'),
            host_sshd_rss_mib=pick('host', 'sshd_session', 'rss_mib_mean'),
            ttft_s=spread([r['ttft_s'] for r in reqs]), decode_tps=spread([r['decode_tps'] for r in reqs]),
            server_ttft_ms=spread([r['server_ttft_ms'] for r in reqs]),
            server_decode_tps=spread([r['server_decode_tps'] for r in reqs]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ssh', required=True, help='SSH alias of the monitored host (not written to the result)')
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--remote-port', type=int, default=8080, help="the server's loopback port on the host")
    parser.add_argument('--local-port', type=int, default=18199, help='free local port for the forward')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--requests', type=int, default=3)
    parser.add_argument('--max-tokens', type=int, default=400)
    parser.add_argument('--context-chars', type=int, default=20000, help='characters of README.md and docs/*.md used as the prompt text')
    parser.add_argument('--warmup', type=float, default=12)
    parser.add_argument('--window', type=float, default=40)
    parser.add_argument('--gap', type=float, default=3)
    parser.add_argument('--settle', type=float, default=5)
    args = parser.parse_args()
    args.url = f'http://127.0.0.1:{args.local_port}'
    out = Path(args.out).resolve()
    # The prompt text: the README followed by the manual under docs/, which the README used to contain.
    context = ''.join(path.read_text(encoding='utf-8') for path in
                      [REPO / 'README.md', *sorted((REPO / 'docs').glob('*.md'))])[:args.context_chars]
    host = Host(args.ssh, args.local_port, args.remote_port)
    trials = []
    scratch = Path(tempfile.mkdtemp(prefix='inferdeck-overhead-'))       # rendered frames carry host names: not kept
    try:
        for _ in range(30):                       # the forward is ready when the server answers
            try:
                busy(args.url)
                break
            except OSError:
                time.sleep(0.5)
        first = host.snap()
        if first['processes']:
            raise SystemExit('A probe is already running on the host: close every InferDeck that monitors it first.')
        request(args.url, args.model, context, 16)                         # load paths once, not recorded
        for round_index in range(args.rounds):
            for variant in ORDERS[round_index % len(ORDERS)]:
                row = trial(variant, host, args, context, scratch, len(trials))
                row['round'] = round_index+1
                trials.append(row)
                reqs = row['requests']
                print(f"round {row['round']} {variant:8} ttft {statistics.median(r['ttft_s'] for r in reqs):5.2f} s  "
                      f"decode {statistics.median(r['decode_tps'] for r in reqs):5.1f} tok/s  "
                      f"client cpu {sum(g['cpu_seconds'] for g in row['client'].values()):5.2f} s  "
                      f"host probe cpu {row['host']['probe_and_helpers']['cpu_seconds']:5.2f} s  {'; '.join(row['flags'])}",
                      flush=True)
        result = dict(
            measured_at=time.strftime('%Y-%m-%d %H:%M:%S'),
            inferdeck=re.search(r"^VERSION = '([^']+)'", (REPO / 'inferdeck.py').read_text(encoding='utf-8'), re.M).group(1),
            client=dict(label='laptop', os='Windows', logical_cpus=os.cpu_count()),
            host=dict(label='gpubox', os='Linux', logical_cpus=first['cpus']),
            request=dict(model=args.model, prompt='README.md and docs/*.md prefix behind a random nonce (no prefix reuse)',
                         context_chars=args.context_chars, max_tokens=args.max_tokens, temperature=0,
                         per_trial=args.requests),
            window_s=args.window, warmup_s=args.warmup, rounds=args.rounds,
            order=[list(ORDERS[i % len(ORDERS)]) for i in range(args.rounds)],
            summary=summarise(trials), trials=trials)
        out.write_text(json.dumps(result, indent=1), encoding='utf-8', newline='\n')
        print(f'wrote {out}')
    finally:
        host.close()
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
