"""Read-only Linux sampler streamed to python3 over SSH. JSON lines on stdout."""
import base64
import http.client
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import threading
import time


def number(path, scale=1):
    try:
        return int(path.read_text().strip()) / scale
    except (OSError, ValueError):
        return None


def drm_client_counters(info):
    fields = dict(line.split(':', 1) for line in info.splitlines() if ':' in line)
    fields = {k: v.strip() for k, v in fields.items()}
    if not fields.get('drm-client-id') or not fields.get('drm-driver'):
        return None
    engines = {}
    for key, value in fields.items():
        if key.startswith('drm-engine-') and re.fullmatch(r'\d+ ns', value):
            engines[key] = int(value.split()[0])
    return fields.get('drm-pdev'), fields['drm-client-id'], engines


def drm_processes(previous, proc=Path('/proc')):
    """Report accessible render-node clients; only advancing engine counters demonstrate GPU work."""
    current, rows = {}, []
    for pid in proc.iterdir():
        if not pid.name.isdecimal():
            continue
        clients = {}
        try:
            for fd in (pid/'fd').iterdir():
                try:
                    node = os.readlink(fd)
                    if not node.startswith('/dev/dri/renderD'):
                        continue
                    parsed = drm_client_counters((pid/'fdinfo'/fd.name).read_text())
                    if parsed:
                        device, client, engines = parsed
                        clients[device or node, client] = engines
                except OSError:
                    continue
            if not clients:
                continue
            name = (pid/'comm').read_text().strip()
            born = (pid/'stat').read_text().rsplit(')', 1)[1].split()[19]
            key = (pid.name, born)
            current[key] = clients
            changed = comparable = False
            for client, engines in clients.items():
                old = previous.get(key, {}).get(client, {})
                for engine in engines.keys() & old.keys():
                    comparable |= engines[engine] >= old[engine]
                    changed |= engines[engine] > old[engine]
            model = None
            try:
                args = (pid/'cmdline').read_bytes().split(b'\0')
                for i, arg in enumerate(args[:-1]):
                    if arg in (b'-m', b'--model') and args[i+1].lower().endswith((b'.gguf', b'.ninfer', b'.safetensors')):
                        # File name with its folder: two model sets can hold files of the same name.
                        path = Path(os.fsdecode(args[i+1]))
                        model = f'{path.parent.name}/{path.name}' if path.parent.name else path.name
                        break
            except OSError:
                pass
            rows.append(dict(pid=int(pid.name), name=name, model_arg=model,
                             activity='active' if changed else 'no counter advance' if comparable else 'device open'))
        except (OSError, IndexError, UnicodeError):
            continue
    return sorted(rows, key=lambda r: (r['activity'] != 'active', r['pid'])), current


class GPUProcessSampler:
    def __init__(self):
        self.clients = {}
        self.last_seen = {}

    def sample(self, now):
        rows, self.clients = drm_processes(self.clients)
        identities = {int(pid): (pid, born) for pid, born in self.clients}
        for row in rows:
            self.last_seen[identities[row['pid']]] = (now, row)
        self.last_seen = {key: item for key, item in self.last_seen.items() if now-item[0] <= 60}
        missing = (item for key, item in self.last_seen.items() if key not in self.clients)
        for seen, row in sorted(missing, key=lambda item: -item[0])[:3]:
            rows.append(dict(row, activity='last seen', seen_ago=int(now-seen)))
        return rows


def psi_full(path):
    """Cumulative microseconds in which all non-idle tasks of the group waited (PSI `full` line), or None."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith('full '):
                return int(line.rsplit('total=', 1)[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


class StorageSampler:
    """Block I/O of the physical disks and I/O pressure, once per call; rates over the time actually measured.

    Sources (all readable without root): /proc/diskstats summed over whole physical disks (no partitions, LVM,
    loop or zram), PSI `full` for the host and for the cgroup of the inference engine's process, the NVMe
    temperature from hwmon and the root file system's usage. Temperature and usage are read every
    `slow_every` seconds: reading an NVMe temperature sends the drive a command."""

    def __init__(self, proc=Path('/proc'), sysfs=Path('/sys'), statvfs=None, slow_every=10):
        self.proc, self.sysfs, self.slow_every = proc, sysfs, slow_every
        self.statvfs = statvfs or getattr(os, 'statvfs', None)     # Linux only; tests run anywhere
        try:
            self.disks = sorted(p.name for p in (sysfs / 'block').iterdir() if (p / 'device').exists())
        except OSError:
            self.disks = []
        self.previous = None
        self.slow, self.slow_at = {}, None

    def counters(self):
        """reads, read sectors, read ms, writes, write sectors, write ms, weighted ms (kernel block/stat)."""
        total, found = [0]*7, False
        try:
            lines = (self.proc / 'diskstats').read_text().splitlines()
        except OSError:
            return None
        for line in lines:
            fields = line.split()
            if len(fields) >= 14 and fields[2] in self.disks:
                found = True
                for index, column in enumerate((3, 5, 6, 7, 9, 10, 13)):
                    total[index] += int(fields[column])
        return total if found else None

    def cgroup(self, pid):
        try:
            for line in (self.proc / str(pid) / 'cgroup').read_text().splitlines():
                if line.startswith('0::'):
                    return self.sysfs / 'fs' / 'cgroup' / line[3:].strip().lstrip('/')
        except OSError:
            pass
        return None

    def read_slow(self):
        temps = []
        try:
            chips = list((self.sysfs / 'class' / 'hwmon').glob('hwmon*'))
        except OSError:
            chips = []
        for chip in chips:
            try:
                if (chip / 'name').read_text().strip() != 'nvme':
                    continue
            except OSError:
                continue
            temp = number(chip / 'temp1_input', 1000)          # temp1 is the drive's Composite temperature
            if temp is not None:
                temps.append(temp)
        result = dict(temp=max(temps) if temps else None)
        try:
            if self.statvfs is None:
                return result
            fs = self.statvfs('/')
            used, free = (fs.f_blocks - fs.f_bfree) * fs.f_frsize, fs.f_bavail * fs.f_frsize
            result.update(fs_used=used/(used+free) if used+free else None, fs_free=free)   # as df counts it
        except OSError:
            pass
        return result

    def sample(self, now, engine_pid=None, engine=None):
        group = self.cgroup(engine_pid) if engine_pid else None
        current = dict(at=now, disks=self.counters(), host=psi_full(self.proc / 'pressure' / 'io'),
                       pid=engine_pid, engine=psi_full(group / 'io.pressure') if group else None)
        if self.slow_at is None or now - self.slow_at >= self.slow_every:
            self.slow, self.slow_at = self.read_slow(), now
        result = dict(devices=self.disks, engine=engine if current['engine'] is not None else None, **self.slow)
        previous, self.previous = self.previous, current
        seconds = now - previous['at'] if previous else 0
        if seconds <= 0:
            return result
        result['interval'] = round(seconds, 3)
        old, new = previous['disks'], current['disks']
        if old and new and all(b >= a for a, b in zip(old, new)):      # a decrease (reset, wrap) gives no rates
            reads, rsec, rms, writes, wsec, wms, weighted = (b - a for a, b in zip(old, new))
            result.update(read_bps=rsec*512/seconds, write_bps=wsec*512/seconds,
                          read_iops=reads/seconds, write_iops=writes/seconds,
                          read_ms=rms/reads if reads else None, write_ms=wms/writes if writes else None,
                          queue=weighted/(seconds*1000))
        def stall(a, b):
            return 100*(b - a)/(seconds*1e6) if a is not None and b is not None and b >= a else None
        result['host_stall'] = stall(previous['host'], current['host'])
        if current['pid'] == previous['pid']:
            result['engine_stall'] = stall(previous['engine'], current['engine'])
        return result


def cpu_thermal(hwmon=Path('/sys/class/hwmon')):
    """Hottest readable CPU package/control sensor across sockets."""
    sensors = []
    for chip in hwmon.glob('hwmon*'):
        try:
            driver = (chip / 'name').read_text().strip()
        except OSError:
            continue
        if driver not in ('k10temp', 'coretemp'):
            continue
        for label_file in chip.glob('temp*_label'):
            try:
                label = label_file.read_text().strip()
            except OSError:
                continue
            if (driver == 'k10temp' and label != 'Tctl') or (driver == 'coretemp' and not label.startswith('Package id ')):
                continue
            temp = number(label_file.with_name(label_file.name.replace('_label', '_input')), 1000)
            if temp is not None:
                sensors.append(dict(temp=temp, sensor=label, driver=driver))
    return max(sensors, key=lambda s: s['temp'], default={})


_GPU_NAMES = {}


def amdgpu_name(dev, table=Path('/usr/share/libdrm/amdgpu.ids')):
    """Marketing name from libdrm's device table by PCI device id and revision, as amdgpu_top shows it."""
    key = str(dev)
    if key not in _GPU_NAMES:
        name = None
        try:
            device = int((dev / 'device').read_text(), 16)
            revision = int((dev / 'revision').read_text(), 16)
            for line in table.read_text().splitlines():
                parts = [part.strip() for part in line.split(',', 2)]
                if len(parts) != 3 or line.startswith('#'):
                    continue
                try:
                    if int(parts[0], 16) == device and int(parts[1], 16) == revision:
                        name = parts[2]
                        break
                except ValueError:
                    continue
        except (OSError, ValueError):
            pass
        _GPU_NAMES[key] = name
    return _GPU_NAMES[key]


def cpu_load(previous):
    """CPU load in % since `previous` (total, idle jiffies from /proc/stat), and the new reading."""
    times = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    total, idle = sum(times), sum(times[3:5])
    load = None
    if previous and total > previous[0]:
        load = 100 * (1 - (idle - previous[1]) / (total - previous[0]))
    return load, (total, idle)


def amdgpu_devices():
    for card in sorted(Path('/sys/class/drm').glob('card[0-9]*')):
        dev = card / 'device'
        if card.name[4:].isdigit() and (dev / 'driver').resolve().name == 'amdgpu':
            yield dev


def gpu_loads(devices=None):
    """`gpu_busy_percent` of every AMD GPU, in the order of `hardware()`'s list. Pass the devices found once to
    spare the directory scan in a loop."""
    return [number(dev / 'gpu_busy_percent') for dev in (amdgpu_devices() if devices is None else devices)]


def hardware(previous, include_gpu=True):
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('MemTotal', 'MemAvailable'):
            mem[key] = int(value.split()[0]) * 1024
    cpu, sample = cpu_load(previous)
    result = dict(ram_total=mem.get('MemTotal'), ram_available=mem.get('MemAvailable'), cpu=cpu, gpus=[])
    result['cpu_thermal'] = cpu_thermal()
    if not include_gpu:
        return result, sample
    for dev in amdgpu_devices():
        gpu = {key: number(dev / ('mem_info_' + key)) for key in
               ('vram_total', 'vram_used', 'gtt_total', 'gtt_used')}
        gpu.update(device=dev.resolve().name, util=number(dev / 'gpu_busy_percent'))
        name = amdgpu_name(dev)
        if name:
            gpu['name'] = name
        for sensor in (dev / 'hwmon').glob('hwmon*'):
            gpu['temp'] = number(sensor / 'temp1_input', 1000)
            watts = number(sensor / 'power1_average', 1000000)
            gpu['watts'] = watts if watts is not None else number(sensor / 'power1_input', 1000000)
            break
        result['gpus'].append(gpu)
    return result, sample


def read_api(port, path, headers, address='127.0.0.1'):
    connection = http.client.HTTPConnection(address, port, timeout=3)
    try:
        connection.request('GET', path, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            return response.status, None
        body = response.read(2**20 + 1)
        if len(body) > 2**20:
            return 200, None
        if path == '/metrics':
            return 200, body.decode('utf-8')
        return 200, json.loads(body)
    except (OSError, http.client.HTTPException):
        return None, None
    except (ValueError, UnicodeError):
        return 200, None
    finally:
        connection.close()


# Engines that serve llama.cpp's /health, /slots and /metrics (Gufo exports llamacpp:* metrics as well).
LLAMA_API = ('llama.cpp', 'gufo')


def poll_endpoint(config, get=read_api):
    headers = {}
    if config.get('key_file'):
        try:
            token = Path(config['key_file']).expanduser().read_text().strip()
            if not token or not token.isascii() or not token.isprintable():
                raise ValueError()
            headers['Authorization'] = 'Bearer ' + token
        except (OSError, ValueError):
            return dict(key_error=True)
    def read(path):
        if 'address' in config:
            return get(config['port'], path, headers, config['address'])
        return get(config['port'], path, headers)

    status, models = read('/v1/models')
    result = dict(model_status=status, models=None)
    if isinstance(models, dict) and isinstance(models.get('data'), list):
        ids = [m.get('id') for m in models['data'] if isinstance(m, dict) and isinstance(m.get('id'), str)]
        if len(ids) == len(models['data']):
            result['models'] = ids
        if models['data'] and all(isinstance(m, dict) and m.get('capability') == 'image' for m in models['data']):
            result['image'] = True      # Gufo's image server: no /slots or /metrics (404), requests only in its journal
    if status is None or config['adapter'] not in LLAMA_API:
        return result
    health_status, health = read('/health')
    result.update(health_status=health_status, health=health.get('status') if isinstance(health, dict) else None)
    if status in (401, 403) or result.get('image'):
        return result
    slots_status, slots = read('/slots')
    result['slots_status'] = slots_status
    if isinstance(slots, list) and all(isinstance(s, dict) and type(s.get('id')) is int for s in slots):
        # Slot replies can contain prompts and sampling parameters. Export only counters.
        fields = ('id', 'id_task', 'n_ctx', 'is_processing', 'n_prompt_tokens',
                  'n_prompt_tokens_processed', 'n_prompt_tokens_cache')
        result['slots'] = [{k: s[k] for k in fields if type(s.get(k)) in (int, bool)} for s in slots]
        for row, slot in zip(result['slots'], slots):
            head = slot.get('next_token')
            if isinstance(head, list) and head and isinstance(head[0], dict):
                row['next_token'] = [{k: head[0][k] for k in ('n_decoded', 'n_remain') if type(head[0].get(k)) is int}]
    status, metrics = read('/metrics')
    result['metrics_status'] = status
    if isinstance(metrics, str):
        if metrics.lstrip().startswith('{'):
            # Strata's server answers /metrics with JSON; its "live" block carries the running request's phase and rate.
            try:
                body = json.loads(metrics)
            except ValueError:
                body = None
            live = body.get('live') if isinstance(body, dict) else None
            if isinstance(live, dict):
                keys = ('state', 'generated', 'tok_s', 'tok_s_mean', 'prompt_tokens', 'prompt_read', 'prefill_tok_s_mean', 'elapsed_s',
                        'phase', 'max_tokens', 'prompt_total', 'reused', 'running', 'outside_slots', 'queued', 'waiting')
                result['strata_live'] = {k: live[k] for k in keys if type(live.get(k)) in (int, float, str)}
                if isinstance(live.get('slots'), list):
                    # Per-slot state and rate (decoding slots carry generated tokens and tok_s); counters only.
                    slot_keys = ('state', 'prompt_tokens', 'prompt_read', 'generated', 'elapsed_s', 'tok_s', 'held_tokens')
                    result['strata_live']['slots'] = [
                        dict({k: entry[k] for k in slot_keys if type(entry.get(k)) in (int, float, str)}, slot=entry['slot'])
                        for entry in live['slots'] if isinstance(entry, dict) and type(entry.get('slot')) is int]
            requests = body.get('requests') if isinstance(body, dict) else None
            if isinstance(requests, list):
                # Strata's own record of finished requests: exact token counts, prefill time and decode rate.
                keys = ('id', 'time', 'duration_s', 'finish', 'prompt_tokens', 'reused', 'output_tokens',
                        'first_engine_token_s', 'prompt_ms', 'decode_tok_s')
                result['strata_requests'] = [{k: r[k] for k in keys if type(r.get(k)) in (int, float, str)}
                                             for r in requests[:20] if isinstance(r, dict)]
        else:
            result['metrics'] = '\n'.join(line for line in metrics.splitlines() if line.startswith('llamacpp:'))
    return result


class EngineLog:
    """Follow regular stdout/stderr files owned by the llama-server listening on this port.

    A llama-server run as a systemd service writes to the journal instead (stdout/stderr are sockets); then its
    journal entries are followed (`journalctl _PID=<pid> -f`, from attach time on). `embedding` tells whether the
    server was started with --embedding(s): its requests log no prompt/eval timing, only start and release.
    """

    header = re.compile(rb'^(\d+\.\d+\.\d+\.\d+ I slot +[\w()]+: id +\d+ \| task \d+ \| )')
    fact = re.compile(rb'(?:processing task|new prompt, n_ctx_slot = \d+, n_keep = \d+, task\.n_tokens = \d+'
                      rb'|stop processing: n_tokens = \d+, truncated = \d+'
                      rb'| *(?:prompt eval|eval) time = +[\d.]+ ms / +\d+ tokens'
                      rb'(?: +\( *[\d.]+ ms per token, +[\d.]+ tokens per second\))?)')
    layout = re.compile(rb'initializing, n_slots = (\d+), n_ctx_slot = (\d+), kv_unified = \'(true|false)\'')

    def __init__(self, port):
        self.port = port
        self.handle = self.identity = self.pool = None
        self.fd_path = None
        self.recheck = 0
        self.partial = b''
        self.journal = None              # journalctl process while following a service's journal
        self.journal_lines = []
        self.journal_lock = threading.Lock()
        self.embedding = False

    def attach(self):
        listing = subprocess.run(['ss', '-Hltnp', f'sport = :{self.port}'], capture_output=True, timeout=2)
        pids = set(re.findall(rb'"llama-server",pid=(\d+)', listing.stdout))
        if len(pids) != 1:
            return
        proc = Path('/proc') / pids.pop().decode()
        candidates = [proc/'fd'/'2', proc/'fd'/'1']
        args = (proc/'cmdline').read_bytes().split(b'\0')
        self.embedding = b'--embedding' in args or b'--embeddings' in args
        if b'--log-file' in args:
            at = args.index(b'--log-file')+1
            if at < len(args) and args[at]:
                configured = proc/'cwd'/os.fsdecode(args[at])
                if configured.is_file():
                    for fd in (proc/'fd').iterdir():
                        try:
                            if fd.samefile(configured):
                                candidates.insert(0, fd)
                                break
                        except FileNotFoundError:
                            continue
        for path in candidates:
            if not path.exists() or not stat.S_ISREG(path.stat().st_mode):
                continue
            if self.follow(path, proc.name):
                return
        if any(path.exists() and stat.S_ISSOCK(path.stat().st_mode) for path in candidates):
            self.follow_journal(proc)

    def follow_journal(self, proc):
        """Follow the journal entries of this process (a systemd service writing stdout/stderr to journald)."""
        try:
            cgroup = (proc/'cgroup').read_text()
        except OSError:
            return
        if '.service' not in cgroup:
            return
        command = ['journalctl', '-f', '-n', '0', '-o', 'cat', f'_PID={proc.name}']
        if '/user@' in cgroup:
            command.insert(1, '--user')
        self.journal = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        stdin=subprocess.DEVNULL)
        threading.Thread(target=self._read_journal, args=(self.journal,), daemon=True).start()
        self.identity = f'journal:{proc.name}:{time.monotonic_ns()}'

    def _read_journal(self, process):
        for line in process.stdout:
            head = self.header.match(line)
            fact = self.fact.match(line, head.end()) if head else None
            if fact:
                with self.journal_lock:
                    self.journal_lines.append((head[0]+fact[0]).decode('ascii'))
                    del self.journal_lines[:-512]

    def follow(self, path, owner):
        with path.open('rb') as f:
            size = f.seek(0, 2)
            # Find the latest startup record. Do not present historical completions as new.
            start = size
            while start > max(0, size - 8*1024**2):
                end = start
                start = max(0, end-65536)
                f.seek(start)
                layouts = list(self.layout.finditer(f.read(end-start+160)))
                if not layouts:
                    continue
                init = start + layouts[-1].start()
                before = max(0, init-128*1024)
                f.seek(before)
                total = re.findall(rb'llama_context: n_ctx\s+= (\d+)', f.read(init-before))
                self.pool = int(total[-1]) if layouts[-1][3] == b'true' and total else None
                self.handle = os.fdopen(os.dup(f.fileno()), 'rb')
                self.fd_path = path
                self.handle.seek(size)
                st = os.fstat(self.handle.fileno())
                self.identity = f'{owner}:{st.st_dev}:{st.st_ino}:{time.monotonic_ns()}'
                return True
        return False

    def sample(self, online):
        if self.journal is not None:
            if self.journal.poll() is not None or not online:
                self.close()
                return {}
            with self.journal_lock:
                lines, self.journal_lines = self.journal_lines, []
            return dict(log_id=self.identity, log_lines=lines, kv_pool=None, embedding=self.embedding)
        try:
            if self.handle is not None and online:
                if not self.fd_path.exists() or not os.path.samestat(self.fd_path.stat(), os.fstat(self.handle.fileno())):
                    self.close()
            if self.handle is None and online and time.monotonic() >= self.recheck:
                self.recheck = time.monotonic()+5
                self.attach()
                if self.journal is not None:
                    return dict(log_id=self.identity, log_lines=[], kv_pool=None, embedding=self.embedding)
            if self.handle is None:
                return {}
            if self.handle.tell() > os.fstat(self.handle.fileno()).st_size:
                self.close()
                return {}
            block = self.handle.read(512*1024)
            complete = (self.partial + block).split(b'\n')
            self.partial = complete.pop()[-4096:]
            lines = []
            for line in complete:
                head = self.header.match(line)
                fact = self.fact.match(line, head.end()) if head else None
                if fact:
                    lines.append((head[0]+fact[0]).decode('ascii'))
            result = dict(log_id=self.identity, log_lines=lines, kv_pool=self.pool, embedding=self.embedding)
            if not online:
                self.close()
            return result
        except (OSError, subprocess.SubprocessError):
            self.close()
            return {}

    def close(self):
        if self.handle is not None:
            self.handle.close()
        if self.journal is not None:
            self.journal.kill()
            self.journal = None
        self.handle = self.identity = self.pool = None
        self.partial = b''
        with self.journal_lock:
            self.journal_lines = []


class GufoJournal:
    """Follow the request journal of the Gufo container whose process owns the port (`podman logs -f`).

    Gufo logs one line per finished HTTP request with its own measurements (tokens, cache, TTFT, rates, MTP,
    outcome). Only completed generation requests are passed on, and only their numeric fields and outcome; the
    journal carries no prompt text. Reading starts at attach time, so earlier requests are never replayed.
    An image server logs an `[image] event=generated` line (size, steps, phase times) just before the request's
    `[http] event=completed` line; the two are joined by request id into one record of kind 'image'.
    """

    PATHS = ('/v1/chat/completions', '/v1/completions', '/completion', '/v1/messages')
    FIELDS = ('status', 'outcome', 'finish', 'duration_ms', 'prompt_tokens', 'prefill_tokens', 'cached_tokens',
              'cache', 'queue_ms', 'ttft_ms', 'prefill_tps', 'decode_tps', 'generated_tokens', 'batch_width',
              'acceptance_pct')
    IMAGE_FIELDS = ('mode', 'size', 'references', 'steps', 'prompt_ms', 'denoise_ms', 'vae_ms', 'total_ms')
    pair = re.compile(r'(\w+)=(\S+)')

    def __init__(self):
        self.pid = self.process = None
        self.lock = threading.Lock()
        self.records = []
        self.images = {}        # request id -> details of a generated image, until its HTTP completion line

    @staticmethod
    def container_of(cgroup):
        """The Podman container ID in a process's cgroup path, or None outside a container."""
        match = re.search(r'libpod-([0-9a-f]{64})\.scope', cgroup)
        return match[1] if match else None

    def container(self, pid):
        try:
            return self.container_of((Path('/proc') / str(pid) / 'cgroup').read_text())
        except OSError:
            return None

    @staticmethod
    def values(fields, keys):
        result = {}
        for key in keys:
            if key in fields:
                value = fields[key]
                try:
                    value = float(value) if '.' in value else int(value)
                except ValueError:
                    pass
                result[key] = value
        return result

    def parse(self, line):
        stamp, _, rest = line.partition(' ')
        if '[image]' in rest and 'event=generated' in rest:
            fields = dict(self.pair.findall(rest))
            if fields.get('request', '').startswith('r'):
                self.images[fields['request']] = self.values(fields, self.IMAGE_FIELDS)
                while len(self.images) > 64:
                    del self.images[next(iter(self.images))]
            return None
        if '[http]' not in rest or 'event=completed' not in rest:
            return None
        fields = dict(self.pair.findall(rest))
        path = fields.get('path', '')
        image = path.startswith('/v1/images/')
        if not (image or path in self.PATHS) or not fields.get('request', '').startswith('r'):
            return None
        record = dict(request=fields['request'], completed=stamp)
        record.update(self.values(fields, self.FIELDS))
        if image:
            record.update(self.images.pop(fields['request'], {}), kind='image')
            if fields.get('error_code'):
                record['error'] = fields['error_code'][:40]
        return record

    def read(self, process):
        for line in process.stdout:
            record = self.parse(line.rstrip('\n'))
            if record:
                with self.lock:
                    self.records.append(record)
                    del self.records[:-64]

    def sample(self, pid):
        """Finished requests since the last call, or None while no journal is attached."""
        if pid != self.pid or (self.process and self.process.poll() is not None):
            self.close()
            container = self.container(pid) if pid else None
            if container:
                self.process = subprocess.Popen(
                    ['podman', 'logs', '-f', '-t', '--since', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), container],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                    encoding='utf-8', errors='replace')
                threading.Thread(target=self.read, args=(self.process,), daemon=True).start()
            self.pid = pid
        if self.process is None:
            return None
        with self.lock:
            records, self.records = self.records, []
        return records

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process = None


# Engine shown for the process that owns a listening port; other owners are shown by their process name.
ENGINES = {'llama-server': 'llama.cpp', 'gufo': 'gufo', '.gufo-wrapped': 'gufo', 'ollama': 'ollama',
           'ninfer-serve': 'ninfer'}


def loopback_listeners(listing):
    """(port, address, process, pid) for each loopback-accessible listener owned by exactly one visible process."""
    for line in listing.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        address, _, port_text = fields[3].rpartition(':')
        address = address.strip('[]')
        address = {'0.0.0.0': '127.0.0.1', '::': '::1', '*': '::1'}.get(address, address)
        if address not in ('127.0.0.1', '::1') or not port_text.isdecimal():
            continue
        owners = set(re.findall(r'"([^"]+)",pid=(\d+)', fields[5]))
        if len(owners) == 1:
            process, pid = owners.pop()
            yield int(port_text), address, process, int(pid)


def port_owners(listing):
    """The engine (or process name) behind each listening port, for endpoints configured by port."""
    return {port: ENGINES.get(process, process) for port, _, process, _ in loopback_listeners(listing)}


def port_pids(listing):
    return {port: pid for port, _, _, pid in loopback_listeners(listing)}


def attach_ports(rows, pids, endpoint_ports):
    """Give each GPU process the endpoint ports its own PID listens on. A process that listens on no endpoint port
    (an engine child behind a separate HTTP process, a benchmark) gets none: no guess from names or parents."""
    for row in rows:
        row['ports'] = sorted(port for port, pid in pids.items() if pid == row['pid'] and port in endpoint_ports)
    return rows


def inference_listeners(listing, configured_ports):
    """One poll target per loopback-accessible inference listener owned by a known process."""
    adapters = {'llama-server': 'llama.cpp', 'gufo': 'gufo', '.gufo-wrapped': 'gufo',
                'ollama': 'openai', 'ninfer-serve': 'openai'}
    targets = {}
    for port, address, process, pid in loopback_listeners(listing):
        if port not in configured_ports and process in adapters:
            identity = (port, address, process, pid)
            label = 'gufo' if adapters[process] == 'gufo' else process        # Nix wraps the gufo binary
            targets[identity] = dict(port=port, address=address, name=f'{label} :{port}', adapter=adapters[process])
    # A process can bind both loopbacks. Prefer IPv4 for the same process and port.
    for port, address, process, pid in list(targets):
        if address == '::1' and (port, '127.0.0.1', process, pid) in targets:
            del targets[(port, address, process, pid)]
    return targets


def listening():
    return subprocess.run(['ss', '-Hltnp'], capture_output=True, text=True, timeout=2, check=True).stdout


def profile_state(units, lock_file=None, log_file=None):
    """Which engine profile is chosen, read without touching any switcher: each unit's systemd state; with a
    profile switcher's lock file, whether a switch holds it (looked up in /proc/locks, never taken); with its log,
    the target of the last `<date> <time> switch <profile>` line. Every part is optional; a host without systemd
    or without a switcher reports no units and no switch."""
    result = {'units': {}, 'switching': None, 'target': None, 'since': None}
    if units:
        try:
            states = subprocess.run(['systemctl', '--user', 'is-active', *units], capture_output=True, text=True,
                                    timeout=3).stdout.split()
        except (OSError, subprocess.SubprocessError):
            states = []
        if len(states) == len(units):
            result['units'] = dict(zip(units, states))
    if lock_file:
        try:
            inode = str(Path(os.path.expanduser(lock_file)).stat().st_ino)
            locks = [line.split() for line in Path('/proc/locks').read_text().splitlines()]
            result['switching'] = any(len(f) >= 6 and f[1] == 'FLOCK' and f[5].rsplit(':', 1)[-1] == inode
                                      for f in locks)
        except OSError:
            pass
    if log_file:
        try:
            with open(os.path.expanduser(log_file), 'rb') as log:
                log.seek(max(0, log.seek(0, 2) - 8192))
                text = log.read().decode('utf-8', 'replace')
            switches = re.findall(r'^(\S+ \S+) switch (\S+)', text, re.M)
            if switches:
                result['since'], result['target'] = switches[-1]
        except OSError:
            pass
    return result


def scan_listeners(configured_ports=()):
    return inference_listeners(listening(), configured_ports)


def stream(endpoints, discover=True, discover_engine_logs=False, profile_lock=None, profile_log=None):
    lock = threading.Lock()
    def send(topic, data):
        with lock:
            print(json.dumps([topic, data], allow_nan=False), flush=True)

    def endpoints_loop(topic, config, retired):
        log = EngineLog(config['port'])
        journal = GufoJournal()
        try:
            while not retired.is_set():
                data = poll_endpoint(config)
                engine = owners.get(config['port'])
                if engine and not data.get('key_error'):
                    data['engine'] = engine
                    if pids.get(config['port']):
                        data['owner_pid'] = pids[config['port']]     # tells a restart from the same server
                if engine == 'gufo' and not data.get('key_error'):
                    records = journal.sample(pids.get(config['port']))
                    if records is not None:
                        data['journal'] = records
                else:
                    journal.close()
                if config['adapter'] == 'llama.cpp' and config.get('engine_log'):
                    if data.get('key_error') or any(data.get(k) in (401, 403) for k in
                                                    ('model_status', 'health_status', 'slots_status', 'metrics_status')):
                        log.close()
                    else:
                        data.update(log.sample(data.get('health') == 'ok'))
                if not retired.is_set():
                    send(topic, data)
                # A busy server is polled every second, so short phases (a decode of a few seconds) are not missed;
                # an idle one every three seconds.
                busy = any(s.get('is_processing') for s in data.get('slots') or [])
                retired.wait(1 if busy else 3)
        finally:
            log.close()
            journal.close()

    def start(topic, config):
        retired = threading.Event()
        threading.Thread(target=endpoints_loop, args=(topic, config, retired), daemon=True).start()
        return retired

    def second_loop():
        # Once per second on its own clock (the full hardware sample comes every three seconds): CPU load, GPU load
        # and storage, so every graph of the overview has the same one-second samples. A skipped tick is not made up;
        # rates use the interval actually measured.
        storage = StorageSampler()
        if not storage.disks and psi_full(Path('/proc/pressure/io')) is None:
            storage = None
        cpu_previous = None
        gpus = list(amdgpu_devices())
        tick = time.monotonic()
        while True:
            # The engine whose I/O stalls are shown: the first configured endpoint with a known owner, else any.
            ports = [e['port'] for e in endpoints] + sorted(pids)
            port = next((p for p in ports if pids.get(p)), None)
            try:
                cpu, cpu_previous = cpu_load(cpu_previous)
                sample = dict(cpu=cpu, gpu_util=gpu_loads(gpus),
                              storage=storage.sample(time.monotonic(), pids.get(port), owners.get(port)) if storage else None)
            except (OSError, ValueError):
                sample = None                                   # an unreadable tick is skipped, not fatal
            if sample is not None:
                send('!second', sample)
            tick += 1
            delay = tick - time.monotonic()
            if delay < 0:
                tick, delay = time.monotonic(), 0
            time.sleep(delay)

    owners, pids = {}, {}   # port -> engine / PID; replaced by the scan below, read by the endpoint threads
    # The hardware heartbeat also detects a closed SSH channel while engines are idle.
    for endpoint in endpoints:
        start(endpoint['name'], endpoint)
    threading.Thread(target=second_loop, daemon=True).start()
    configured = {e['port'] for e in endpoints}
    endpoint_ports = set(configured)    # configured and discovered inference ports, for the GPU process rows
    workers = {}
    next_scan = 0
    previous = None
    gpu_processes = GPUProcessSampler()
    while True:
        sample, previous = hardware(previous)
        if Path('/dev/dri').is_dir():
            sample['gpu_processes'] = attach_ports(gpu_processes.sample(time.monotonic()), pids, endpoint_ports)
        send(None, sample)
        if (discover or endpoints) and time.monotonic() >= next_scan:
            next_scan = time.monotonic() + 5
            units = sorted({unit for e in endpoints for unit in (e.get('profiles') or {}).values()})
            if units or profile_lock or profile_log:
                send('!profiles', profile_state(units, profile_lock, profile_log))
            try:
                listing = listening()
                owners, pids = port_owners(listing), port_pids(listing)
                targets = inference_listeners(listing, configured)
                endpoint_ports = configured | {port for port, _, _, _ in targets}
            except (OSError, subprocess.SubprocessError):
                if discover:
                    send('!discovery', {'available': False})
            else:
                if discover:
                    for key in workers.keys() - targets.keys():
                        workers.pop(key).set()
                    send('!discovery', {'available': True, 'listeners': list(targets.items())})
                    for key in sorted(targets.keys() - workers.keys()):
                        workers[key] = start(key, dict(targets[key], engine_log=discover_engine_logs))
        time.sleep(3)


if __name__ == '__main__':
    try:
        options = json.loads(base64.b64decode(sys.argv[1]))
        if isinstance(options, dict):
            stream(**options)
        else:
            stream(options, discover=False)
    except BrokenPipeError:
        os._exit(0)
