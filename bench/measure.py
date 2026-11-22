"""Measure the resource use of monitor processes side by side (Windows, standard library only).

    python measure.py --seconds 90 --out results.json \
        --run "reference=python -B reference-build/inferdeck.py" \
        --run "new=python -B inferdeck.py" \
        [--pid "reference=29440"]

Each --run command is started without a console (CREATE_NO_WINDOW), with COLUMNS/LINES set so that
both render 120x30 frames, stdout redirected to a file whose size gives the output rate. After a
warm-up, CPU time (GetProcessTimes), private bytes and working set (GetProcessMemoryInfo) and the
thread count (Toolhelp snapshot) are sampled every second. --pid adds already running processes
(read-only). Started processes are terminated at the end.
"""
import argparse
import ctypes
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from ctypes import wintypes

kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
CPUS = os.cpu_count() or 1


class Counters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t), ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t), ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t), ('PrivateUsage', ctypes.c_size_t)]


class ThreadEntry(ctypes.Structure):
    _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ThreadID', wintypes.DWORD),
                ('th32OwnerProcessID', wintypes.DWORD), ('tpBasePri', ctypes.c_long), ('tpDeltaPri', ctypes.c_long),
                ('dwFlags', wintypes.DWORD)]


def cpu_seconds(handle):
    times = [wintypes.FILETIME() for _ in range(4)]
    if not kernel32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
        return None
    value = lambda f: ((f.dwHighDateTime << 32) | f.dwLowDateTime)/1e7
    return value(times[2])+value(times[3])


def memory(handle):
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        return counters.PrivateUsage, counters.WorkingSetSize
    return None, None


def thread_counts():
    snapshot = kernel32.CreateToolhelp32Snapshot(0x4, 0)                 # TH32CS_SNAPTHREAD
    counts = {}
    entry = ThreadEntry()
    entry.dwSize = ctypes.sizeof(entry)
    ok = kernel32.Thread32First(snapshot, ctypes.byref(entry))
    while ok:
        counts[entry.th32OwnerProcessID] = counts.get(entry.th32OwnerProcessID, 0)+1
        ok = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
    kernel32.CloseHandle(snapshot)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=90)
    parser.add_argument('--warmup', type=float, default=8)
    parser.add_argument('--out', required=True)
    parser.add_argument('--run', action='append', default=[], help='label=command line')
    parser.add_argument('--pid', action='append', default=[], help='label=pid of a running process (read-only)')
    parser.add_argument('--lines', default='30')
    args = parser.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    targets, started = [], []
    for spec in args.run:
        label, command = spec.split('=', 1)
        env = dict(os.environ, COLUMNS='120', LINES=args.lines if 'reference' not in label else str(int(args.lines)+1),
                   PYTHONUTF8='1')
        stdout_path = os.path.join(out_dir, f'stdout-{label}.bin')
        stdout = open(stdout_path, 'wb')
        process = subprocess.Popen(shlex.split(command, posix=False), stdin=subprocess.DEVNULL, stdout=stdout,
                                   stderr=subprocess.STDOUT, env=env, creationflags=0x08000000)
        started.append((process, stdout))
        targets.append(dict(label=label, pid=process.pid, command=command, stdout=stdout_path))
    for spec in args.pid:
        label, pid = spec.split('=', 1)
        targets.append(dict(label=label, pid=int(pid), command='(already running)', stdout=None))
    for target in targets:
        target['handle'] = kernel32.OpenProcess(0x1000, False, target['pid'])
    time.sleep(args.warmup)
    for target in targets:
        target['cpu0'] = cpu_seconds(target['handle'])
        target['bytes0'] = os.path.getsize(target['stdout']) if target['stdout'] else None
        target['samples'] = []
    began = time.perf_counter()
    while time.perf_counter()-began < args.seconds:
        time.sleep(1.0)
        threads = thread_counts()
        for target in targets:
            private, working = memory(target['handle'])
            target['samples'].append(dict(t=round(time.perf_counter()-began, 2), cpu=cpu_seconds(target['handle']),
                                          private=private, working_set=working, threads=threads.get(target['pid'])))
    wall = time.perf_counter()-began
    results = dict(seconds=round(wall, 1), logical_cpus=CPUS, measured_at=time.strftime('%Y-%m-%d %H:%M:%S'), processes=[])
    for target in targets:
        samples = [s for s in target['samples'] if s['cpu'] is not None]
        cpu = samples[-1]['cpu']-target['cpu0'] if samples and target['cpu0'] is not None else None
        privates = [s['private'] for s in samples if s['private']]
        workings = [s['working_set'] for s in samples if s['working_set']]
        threads = [s['threads'] for s in samples if s['threads']]
        output = (os.path.getsize(target['stdout'])-target['bytes0']) if target['stdout'] else None
        results['processes'].append(dict(
            label=target['label'], pid=target['pid'], command=target['command'],
            cpu_seconds=None if cpu is None else round(cpu, 3),
            cpu_percent_of_one_core=None if cpu is None else round(100*cpu/wall, 3),
            cpu_percent_normalized=None if cpu is None else round(100*cpu/wall/CPUS, 4),
            private_mib_mean=round(statistics.mean(privates)/2**20, 1) if privates else None,
            private_mib_max=round(max(privates)/2**20, 1) if privates else None,
            working_set_mib_mean=round(statistics.mean(workings)/2**20, 1) if workings else None,
            working_set_mib_max=round(max(workings)/2**20, 1) if workings else None,
            threads=max(threads) if threads else None,
            output_bytes_per_second=None if output is None else round(output/wall),
            samples=target['samples']))
    for process, stdout in started:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
        stdout.close()
    with open(args.out, 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=1)
    print(f"{'process':<26}{'CPU s':>8}{'% 1 core':>10}{'% all':>9}{'private MiB':>13}{'WS MiB':>9}{'threads':>9}{'out B/s':>10}")
    for p in results['processes']:
        print(f"{p['label']:<26}{p['cpu_seconds']:>8}{p['cpu_percent_of_one_core']:>10}{p['cpu_percent_normalized']:>9}"
              f"{p['private_mib_mean']:>13}{p['working_set_mib_mean']:>9}{str(p['threads']):>9}{str(p['output_bytes_per_second']):>10}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
