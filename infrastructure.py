"""Host inventory and SSH transport for InferDeck's optional infrastructure view."""
import base64
import collections
import json
from pathlib import Path
import platform
import re
import socket
import subprocess
import threading
import time


PROBE = Path(__file__).with_name('host_probe.py')
STALE_SECONDS = 15
RECENT_KEEP = 6                 # finished requests kept across a replaced tracker (the overview lists six)
TREND_LENGTH = 120              # one sample per second per host and series
PROCESS_ROWS = 2                # GPU process rows per host that reports processes; they keep their place


def slot_rates(host):
    """Summed live decode and prefill rates of the host's busy slots. (None, None) when no endpoint reports
    slots, so a host without slot data draws gaps rather than an idle zero."""
    decode = prefill = None
    for ep in host.get('endpoints', []):
        for slot in ep.get('slots') or []:
            if decode is None:
                decode = prefill = 0.0
            if not slot.get('observed', slot.get('running')):
                continue
            phase = slot.get('activity') or slot.get('phase')
            if phase == 'decode' and slot.get('decode_rate') is not None:
                decode += slot['decode_rate']
            elif phase == 'prefill' and slot.get('prefill_rate') is not None:
                prefill += slot['prefill_rate']
    return decode, prefill


class HostTrends:
    """Per-host history for the overview: GPU load and summed slot rates once per second, and the lowest
    available RAM since start. Host views are rebuilt for every frame; this keeps what must outlive one frame."""

    def __init__(self, length=TREND_LENGTH):
        self.length = length
        self.clear()

    def clear(self):
        self.series, self.lows, self.last = {}, {}, {}
        self.processes, self.more = {}, {}

    def track_processes(self, name, current, now):
        """Fixed rows of GPU processes: a process keeps its row while it runs, an ended one stays (with its end
        time) until a new process needs the row. `current` is None while the host sends no list."""
        rows = self.processes.setdefault(name, [None]*PROCESS_ROWS)
        if current is None:
            return
        live = {p['pid']: p for p in current if p.get('activity') != 'last seen'}
        for index, row in enumerate(rows):
            if row is None:
                continue
            if row['pid'] in live:
                rows[index] = dict(live.pop(row['pid']), ended=None)
            elif row.get('ended') is None:
                rows[index] = dict(row, ended=now)
        waiting = sorted(live.values(), key=lambda p: (p.get('activity') != 'active', p['pid']))
        for process in list(waiting):
            free = [i for i, row in enumerate(rows) if row is None]
            ended = sorted((i for i, row in enumerate(rows) if row is not None and row.get('ended') is not None),
                           key=lambda i: rows[i]['ended'])
            target = (free + ended or [None])[0]
            if target is None:
                break
            rows[target] = dict(process, ended=None)
            waiting.remove(process)
        self.more[name] = len(waiting)

    def annotate(self, hosts, now):
        for host in hosts:
            name = host['name']
            hw = host.get('hardware') or {}
            gpus = hw.get('gpus') or []
            util = gpus[0].get('util') if gpus else None
            decode, prefill = slot_rates(host)
            series = self.series.setdefault(name, {key: collections.deque(maxlen=self.length)
                                                   for key in ('util', 'decode', 'prefill')})
            if now - self.last.get(name, float('-inf')) >= 1:
                self.last[name] = now
                for key, value in (('util', util), ('decode', decode), ('prefill', prefill)):
                    series[key].append(value)
            ram = hw.get('ram_available')
            low = self.lows.get(name)
            if ram is not None and (low is None or ram < low[0]):
                self.lows[name] = (ram, now)
            host['trend'] = dict({key: list(values) for key, values in series.items()}, ram_low=self.lows.get(name))
            if 'gpu_processes' in hw or name in self.processes:      # Linux hosts report their GPU processes
                self.track_processes(name, hw.get('gpu_processes'), now)
                host['process_rows'] = list(self.processes[name])
                host['process_more'] = self.more.get(name, 0)


def inventory(path):
    config = json.loads(Path(path).read_text(encoding='utf-8-sig')) if path else {}
    config.setdefault('local', socket.gethostname())
    config.setdefault('hosts', [])
    def name(value):
        return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,62}', value)
    if not name(config.get('local')) or not isinstance(config.get('hosts'), list):
        raise ValueError('Expected a local name and a hosts list')
    names = {config['local'].casefold()}
    aliases = set()
    for host in config['hosts']:
        if not name(host['name']) or host['name'].casefold() in names or not name(host['ssh']) or host['ssh'] in aliases:
            raise ValueError('Invalid or duplicate host name / SSH alias')
        names.add(host['name'].casefold())
        aliases.add(host['ssh'])
        for flag in ('unified_memory', 'discover_engine_logs'):
            if not isinstance(host.get(flag, False), bool):
                raise ValueError(f'{flag} must be a boolean')
        endpoints = set()
        for endpoint in host.setdefault('endpoints', []):
            if (not name(endpoint['name']) or endpoint['name'] in endpoints
                    or endpoint['adapter'] not in ('openai', 'llama.cpp')
                    or type(endpoint['port']) is not int or not 0 < endpoint['port'] < 65536
                    or not isinstance(endpoint.get('engine_log', False), bool)
                    or endpoint.get('address', '127.0.0.1') not in ('127.0.0.1', '::1')
                    or ('key_file' in endpoint and not isinstance(endpoint['key_file'], str))):
                raise ValueError('Invalid or duplicate endpoint')
            endpoints.add(endpoint['name'])
    return config


def endpoint_status(data, adapter):
    if data.get('key_error'):
        return 'key unavailable'
    statuses = [data.get(k) for k in ('model_status', 'health_status', 'slots_status', 'metrics_status')]
    if any(s in (401, 403) for s in statuses):
        if data.get('health') == 'ok':
            denied = [label for label, s in zip(('models', 'health', 'slots', 'metrics'), statuses) if s in (401, 403)]
            return 'health OK · access denied (' + ', '.join(denied) + ')'
        return 'access denied'
    if not any(statuses):
        return 'API unreachable'
    if data.get('health_status') == 503:
        return 'not ready (503)'
    if adapter == 'openai':
        return 'models listed · readiness unknown' if data.get('models') else 'readiness unknown'
    if data.get('health') != 'ok':
        return 'readiness unknown'
    if not isinstance(data.get('slots'), list):
        return 'ready · slots unavailable'
    if not data.get('metrics'):
        return 'ready · metrics unavailable'
    return 'ready'


def direct_endpoint(server, processes):
    age = server.get('sample_age')
    fresh = age is not None and age <= STALE_SECONDS
    state, slots = server['state'], None
    if state == 'online' and server.get('slots_status') == 'ok':
        state = 'ready' if fresh else 'slots stale'
        if fresh:
            slots = [dict(s, observed=s.get('observed', s.get('running'))) for s in server['slots']]
    elif state == 'online' and 'models' in server:
        state = 'models listed · readiness unknown' if fresh else 'stale'
    elif state == 'online':
        state = 'API online · ' + (server.get('slots_status') or 'slots unavailable')
    engine = server.get('engine') or server['kind']
    owner = processes.get(server['port'], {}) if server['local_machine'] else {}
    if engine == 'Strata' and str(owner.get('name') or '').lower().startswith('strata-poly'):
        engine = 'PolyStrata'
    models = [server['model']] if server.get('model') else [m['name'] for m in server.get('models', []) if m.get('name')]
    if age is not None and not fresh:
        models = []
    return dict(name=server['label'], port=server['port'], adapter=engine, models=models, state=state, age=age,
                model_file=server.get('model_file'),         # kept while stale: the Weights row stays
                slots=slots, rates=server.get('recent_rates', {}) if fresh and server.get('metrics_status') == 'ok' else {},
                history=server.get('history', []), kv_pool=server.get('kv_pool') if fresh else None)


def direct_hosts(name, snap):
    now = snap['now']
    at = snap['memory_at']
    age = None if at is None else max(0, now-at)
    hw = dict(snap['system']) if age is not None and age <= STALE_SECONDS else {}
    if snap.get('sensors_at') is not None and now-snap['sensors_at'] <= STALE_SECONDS:
        hw['cpu_thermal'] = snap['cpu']
    if snap['gpu_at'] is not None and now-snap['gpu_at'] <= STALE_SECONDS:
        hw['gpus'] = list(hw.get('gpus', [])) + snap['gpus']
    local = dict(name=name, platform=platform.system(), state='', age=age, hardware=hw,
                 endpoints=[], candidates=[], unified_memory=False)
    unassigned = []
    for server in snap['servers']:
        if server['quiet']:
            if server['local_machine']:
                local['candidates'].append(server['label'])
            continue
        ep = direct_endpoint(server, snap['processes'])
        (local['endpoints'] if server['local_machine'] else unassigned).append(ep)
    result = [local]
    if unassigned:
        result.append(dict(name='Endpoint / host unassigned', platform=None, state='', age=None, hardware={},
                           endpoints=unassigned, unified_memory=False))
    return result


class RemoteEndpoint:
    def __init__(self, config, source_factory, parse_metrics):
        self.config = config
        self.new_source = lambda: source_factory(f"http://127.0.0.1:{config['port']}", interval=3)
        self.parse_metrics = parse_metrics
        self.source = self.new_source()
        self.data = {}
        self.at = None
        self.valid = False
        self.log_id = None
        self.recent = []
        self.carried = []           # finished requests from before the tracker was last replaced
        self.slots_at, self.last_slots = None, None
        self.gone = False           # a discovered listener that has ended; its block stays until replaced

    def ingest(self, now, data):
        slots = isinstance(data.get('slots'), list)
        log_id = data.get('log_id')
        changed = log_id is not None and log_id != self.log_id
        gap = self.slots_at is None or now - self.slots_at > STALE_SECONDS     # a single failed read is not a gap
        if (changed or (slots and (not self.valid or now - self.at > STALE_SECONDS
                                   or data.get('models') != self.data.get('models') or gap))):
            # A fresh tracker for a new server or a long gap. Its finished requests stay listed until newer
            # ones replace them; only the live slot state starts over.
            kept = [r for r in self.recent + self.carried if r.get('end') is not None]
            self.carried = sorted(kept, key=lambda r: r['end'], reverse=True)[:RECENT_KEEP]
            self.source = self.new_source()
            self.recent = []
        self.log_id = log_id
        self.data, self.at = data, now
        self.valid = True
        if slots:
            self.slots_at, self.last_slots = now, data['slots']
            metrics = self.parse_metrics(data.get('metrics', ''))
            self.source.ingest(now, dict(slots=(200, data['slots'], None),
                                         metrics=(data.get('metrics_status'), metrics or None, None)))
        if log_id:
            self.source.set_log(log_id, None)
            if data.get('log_lines'):
                self.source.ingest_log_events(data['log_lines'], now)
        else:
            self.source.log = None
        if slots or log_id:
            self.recent = list(self.source.history)
        if data.get('key_error') or any(data.get(k) in (401, 403) for k in ('model_status','health_status','slots_status','metrics_status')):
            self.recent, self.carried = [], []
            self.slots_at, self.last_slots = None, None          # nothing from before is shown after a refusal

    def view(self, now, connected):
        age = None if self.at is None else max(0, now - self.at)
        state = endpoint_status(self.data, self.config['adapter'])
        fresh = self.valid and connected and age is not None and age <= STALE_SECONDS and not self.gone
        if self.gone:
            state = 'offline'
        elif not fresh:
            state = 'stale' if age is not None else 'awaiting sample'
        result = dict(name=self.config['name'], adapter=self.config['adapter'], port=self.config['port'], age=age, state=state,
                      models=self.data.get('models') if fresh else None, slots=None, rates={},
                      kv_pool=self.data.get('kv_pool') if fresh and self.data.get('health') == 'ok' else None,
                      history=[r for r in self.recent + self.carried if r.get('end') is not None])
        # A single /slots read that fails (a busy server can miss the 3 s timeout) keeps the last slot rows for up
        # to STALE_SECONDS, so the block does not collapse and reappear; the state line names the gap.
        recent_slots = self.slots_at is not None and 0 <= now - self.slots_at <= STALE_SECONDS
        if fresh and (isinstance(self.data.get('slots'), list) or recent_slots):
            view = self.source.view(now)
            current = self.data['slots'] if isinstance(self.data.get('slots'), list) else self.last_slots
            observed = {s['id']: s.get('is_processing') for s in current}
            result['slots'] = [dict(s, phase=s['activity'], observed=observed.get(s['id'])) for s in view['slots']]
            if self.data.get('metrics'):
                result['rates'] = view['recent_rates']
        elif self.last_slots:
            # Unreachable, stale or ended: keep the slot rows the endpoint last reported, without values, so the
            # block and its LED fields keep their place.
            phase = 'offline' if self.gone or state in ('API unreachable', 'stale') else 'no data'
            result['slots'] = [dict(id=s['id'], n_ctx=s.get('n_ctx'), occupancy=None, observed=None, running=None,
                                    phase=phase, activity=phase) for s in self.last_slots]
        return result


class RemoteHost:
    def __init__(self, config, source_factory, parse_metrics, discover=True, read_logs=True):
        self.config = config
        self.make_endpoint = lambda e: RemoteEndpoint(e, source_factory, parse_metrics)
        self.endpoints = {e['name']: self.make_endpoint(e) for e in config['endpoints']}
        self.discover = discover
        self.read_logs = read_logs
        self.discovery_available = None
        self.lock = threading.Lock()
        self.state = 'connecting'
        self.at, self.hardware, self.process = None, {}, None

    def ingest(self, topic, data, now):
        with self.lock:
            self.state = 'connected'
            if topic is None:
                self.at, self.hardware = now, data
            elif topic == '!discovery':
                self.discovery_available = data['available']
                if self.discovery_available:
                    current = {tuple(key): config for key, config in data['listeners']}
                    for key, endpoint in self.endpoints.items():
                        if isinstance(key, tuple):
                            endpoint.gone = key not in current
                    for key, config in current.items():
                        if key in self.endpoints:
                            continue
                        # A new listener takes the block of one that ended, the same port first, so the blocks
                        # below do not move. Only when none has ended does a block appear.
                        gone = [k for k, e in self.endpoints.items() if isinstance(k, tuple) and e.gone]
                        old = ([k for k in gone if k[0] == key[0]] + gone or [None])[0]
                        endpoint = self.make_endpoint(config)
                        if old is None:
                            self.endpoints[key] = endpoint
                        else:
                            self.endpoints = {(key if k == old else k): (endpoint if k == old else e)
                                              for k, e in self.endpoints.items()}
            else:
                key = tuple(topic) if isinstance(topic, list) else topic
                if key in self.endpoints:
                    self.endpoints[key].ingest(now, data)

    def view(self, now):
        with self.lock:
            age = None if self.at is None else max(0, now - self.at)
            connected = self.state == 'connected'
            return dict(name=self.config['name'], platform='Linux', state=self.state, age=age,
                        discovery_available=self.discovery_available if connected else None,
                        unified_memory=self.config.get('unified_memory', False),
                        hardware=self.hardware if connected and age is not None and age <= STALE_SECONDS else {},
                        endpoints=[e.view(now, connected) for e in self.endpoints.values()])

    def run(self, stop):
        endpoints = [dict(e, engine_log=self.read_logs and e.get('engine_log', False)) for e in self.config['endpoints']]
        options = dict(endpoints=endpoints, discover=self.discover,
                       discover_engine_logs=self.read_logs and self.config.get('discover_engine_logs', False))
        config = base64.b64encode(json.dumps(options).encode()).decode()
        command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'ConnectTimeout=4', '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
                   self.config['ssh'], 'python3', '-I', '-B', '-u', '-', config]
        while not stop.is_set():
            try:
                with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                    with self.lock:
                        self.process = process
                    try:
                        if stop.is_set():
                            return
                        process.stdin.write(PROBE.read_bytes())
                        process.stdin.close()
                        for line in process.stdout:
                            if stop.is_set():
                                break
                            topic, data = json.loads(line)
                            self.ingest(topic, data, time.monotonic())
                    finally:
                        process.kill()
                        process.wait()
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                with self.lock:
                    self.process = None
                    self.state = 'SSH disconnected'
                    self.hardware = {}
                    for endpoint in self.endpoints.values():
                        endpoint.valid = False
            if stop.wait(5):
                break

    def close(self):
        with self.lock:
            if self.process is not None:
                self.process.kill()
