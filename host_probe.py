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
                        model = Path(os.fsdecode(args[i+1])).name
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


def hardware(previous, include_gpu=True):
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('MemTotal', 'MemAvailable'):
            mem[key] = int(value.split()[0]) * 1024
    times = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    total, idle = sum(times), sum(times[3:5])
    cpu = None
    if previous and total > previous[0]:
        cpu = 100 * (1 - (idle - previous[1]) / (total - previous[0]))
    result = dict(ram_total=mem.get('MemTotal'), ram_available=mem.get('MemAvailable'), cpu=cpu, gpus=[])
    result['cpu_thermal'] = cpu_thermal()
    if not include_gpu:
        return result, (total, idle)
    for card in sorted(Path('/sys/class/drm').glob('card[0-9]*')):
        dev = card / 'device'
        if not card.name[4:].isdigit() or (dev / 'driver').resolve().name != 'amdgpu':
            continue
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
    return result, (total, idle)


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
    if status is None or config['adapter'] != 'llama.cpp':
        return result
    health_status, health = read('/health')
    result.update(health_status=health_status, health=health.get('status') if isinstance(health, dict) else None)
    if status in (401, 403):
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
        result['metrics'] = '\n'.join(line for line in metrics.splitlines() if line.startswith('llamacpp:'))
    return result


class EngineLog:
    """Follow regular stdout/stderr files owned by the llama-server listening on this port."""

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

    def attach(self):
        listing = subprocess.run(['ss', '-Hltnp', f'sport = :{self.port}'], capture_output=True, timeout=2)
        pids = set(re.findall(rb'"llama-server",pid=(\d+)', listing.stdout))
        if len(pids) != 1:
            return
        proc = Path('/proc') / pids.pop().decode()
        candidates = [proc/'fd'/'2', proc/'fd'/'1']
        args = (proc/'cmdline').read_bytes().split(b'\0')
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
        try:
            if self.handle is not None and online:
                if not self.fd_path.exists() or not os.path.samestat(self.fd_path.stat(), os.fstat(self.handle.fileno())):
                    self.close()
            if self.handle is None and online and time.monotonic() >= self.recheck:
                self.recheck = time.monotonic()+5
                self.attach()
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
            result = dict(log_id=self.identity, log_lines=lines, kv_pool=self.pool)
            if not online:
                self.close()
            return result
        except (OSError, subprocess.SubprocessError):
            self.close()
            return {}

    def close(self):
        if self.handle is not None:
            self.handle.close()
        self.handle = self.identity = self.pool = None
        self.partial = b''


def inference_listeners(listing, configured_ports):
    """One poll target per loopback-accessible inference listener owned by a known process."""
    adapters = {'llama-server': 'llama.cpp', 'ollama': 'openai', 'ninfer-serve': 'openai'}
    targets = {}
    for line in listing.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        address, _, port_text = fields[3].rpartition(':')
        address = address.strip('[]')
        address = {'0.0.0.0': '127.0.0.1', '::': '::1', '*': '::1'}.get(address, address)
        if address not in ('127.0.0.1', '::1') or not port_text.isdecimal():
            continue
        port = int(port_text)
        owners = set(re.findall(r'"([^"]+)",pid=(\d+)', fields[5]))
        if port in configured_ports or len(owners) != 1:
            continue
        process, pid = owners.pop()
        if process in adapters:
            identity = (port, address, process, int(pid))
            targets[identity] = dict(port=port, address=address, name=f'{process} :{port}', adapter=adapters[process])
    # A process can bind both loopbacks. Prefer IPv4 for the same process and port.
    for port, address, process, pid in list(targets):
        if address == '::1' and (port, '127.0.0.1', process, pid) in targets:
            del targets[(port, address, process, pid)]
    return targets


def scan_listeners(configured_ports=()):
    result = subprocess.run(['ss', '-Hltnp'], capture_output=True, text=True, timeout=2, check=True)
    return inference_listeners(result.stdout, configured_ports)


def stream(endpoints, discover=True, discover_engine_logs=False):
    lock = threading.Lock()
    def send(topic, data):
        with lock:
            print(json.dumps([topic, data], allow_nan=False), flush=True)

    def endpoints_loop(topic, config, retired):
        log = EngineLog(config['port'])
        try:
            while not retired.is_set():
                data = poll_endpoint(config)
                if config['adapter'] == 'llama.cpp' and config.get('engine_log'):
                    if data.get('key_error') or any(data.get(k) in (401, 403) for k in
                                                    ('model_status', 'health_status', 'slots_status', 'metrics_status')):
                        log.close()
                    else:
                        data.update(log.sample(data.get('health') == 'ok'))
                if not retired.is_set():
                    send(topic, data)
                retired.wait(3)
        finally:
            log.close()

    def start(topic, config):
        retired = threading.Event()
        threading.Thread(target=endpoints_loop, args=(topic, config, retired), daemon=True).start()
        return retired

    # The hardware heartbeat also detects a closed SSH channel while engines are idle.
    for endpoint in endpoints:
        start(endpoint['name'], endpoint)
    configured = {e['port'] for e in endpoints}
    workers = {}
    next_scan = 0
    previous = None
    gpu_processes = GPUProcessSampler()
    while True:
        sample, previous = hardware(previous)
        if Path('/dev/dri').is_dir():
            sample['gpu_processes'] = gpu_processes.sample(time.monotonic())
        send(None, sample)
        if discover and time.monotonic() >= next_scan:
            next_scan = time.monotonic() + 5
            try:
                targets = scan_listeners(configured)
            except (OSError, subprocess.SubprocessError):
                send('!discovery', {'available': False})
            else:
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
