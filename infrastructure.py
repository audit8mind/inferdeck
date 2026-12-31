"""Host inventory and SSH transport for InferDeck's optional infrastructure view."""
import base64
import datetime
import collections
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import signal
import socket
import subprocess
import sys
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


PROBE = Path(__file__).with_name('host_probe.py')
STALE_SECONDS = 15
CRUCIBLE_LIVE_SECONDS = 4  # a busy poll plus slack, also covers the idle poll interval
RECENT_KEEP = 10                # finished requests kept across a replaced tracker (the overview lists ten)
DOWN_STATES = ('API unreachable', 'stale', 'awaiting sample', 'offline')   # an endpoint that is not answering
TREND_LENGTH = 120              # one sample per second per host and series
PROCESS_ROWS = 2                # GPU process rows per host that reports processes; they keep their place
CLIENT_INTERVAL = 5             # seconds between two checks of an endpoint's client URL from this computer
CLIENT_TIMEOUT = 4              # Windows retries a refused loopback connection for about two seconds
BOUNDARY_KEEP = 3               # server changes remembered per endpoint for the recent table
PER_TOKEN_WINDOW = 5            # seconds of uninterrupted decode behind the bytes-per-token figure
READING_FRESH = 2.5             # seconds after which a one-second reading no longer stands for now


def slot_rates(host):
    """Summed live rates of busy slots excluding CPU helpers. (None, None) when no endpoint reports
    slots, or only slot rows without a reading, so a host without slot data draws gaps rather than an idle zero.

    A sum is also None while a slot is in that phase without a rate: a request that has just started to decode has
    emitted too few tokens for one, and its tokens are not zero. The sum of the other slots would be too low, so
    the second is unknown rather than a part of the truth."""
    decode = prefill = None
    unknown = set()
    for ep in host.get('endpoints', []):
        if ep.get('cpu_helper') or ep.get('embedding') or ep.get('standby'):
            continue
        for slot in ep.get('slots') or []:
            phase = slot.get('activity') or slot.get('phase')
            observed = slot.get('observed', slot.get('running'))
            if (ep.get('aggregate') or ep.get('strata') or ep.get('missing_telemetry')) and (
                    observed is None or (observed and phase not in ('prefill', 'decode'))):
                return None, None
            if observed is None or phase in ('offline', 'no data'):
                continue        # a slot row kept in place without a reading says nothing about the rate
            if decode is None:
                decode = prefill = 0.0
            if not observed:
                continue
            if phase in ('decode', 'prefill'):
                if slot.get(phase + '_rate') is None:
                    unknown.add(phase)
                elif phase == 'decode':
                    decode += slot['decode_rate']
                else:
                    prefill += slot['prefill_rate']
        outside = ep.get('outside')
        if outside and outside.get('rate') is not None:
            # A Strata request served outside its slots: the slots read idle, the engine is not.
            decode, prefill = decode or 0.0, prefill or 0.0
            if outside['phase'] == 'prefill':
                prefill += outside['rate']
            else:
                decode += outside['rate']
    return (None if 'decode' in unknown else decode), (None if 'prefill' in unknown else prefill)


def slot_activity(host):
    """How many of the host's slots decode, prefill or are busy in a phase not known (`other`) right now, summed
    over its endpoints; None when no endpoint reports slots."""
    counts = None
    for ep in host.get('endpoints', []):
        for slot in ep.get('slots') or []:
            phase = slot.get('activity') or slot.get('phase')
            observed = slot.get('observed', slot.get('running'))
            if observed is None or phase in ('offline', 'no data'):
                continue
            counts = counts or dict(decode=0, prefill=0, other=0)
            if observed:
                # CPU helpers share host bandwidth. Their work invalidates GB/token for the main engine.
                counts[phase if not ep.get('cpu_helper') and phase in ('decode', 'prefill') else 'other'] += 1
        outside = ep.get('outside')
        if outside and outside.get('rate') is not None:
            counts = counts or dict(decode=0, prefill=0, other=0)
            counts['prefill' if outside['phase'] == 'prefill' else 'decode'] += 1
    return counts


def bytes_per_token(series, window=PER_TOKEN_WINDOW):
    """Gigabytes the whole host read from memory per emitted token over the last `window` seconds, and how far the
    figure can be read: dict(value, decoding, why, window).

    The bandwidth is the host's, the tokens are those of all decoding requests together. So the figure exists only
    while that pairing holds for every second of the window: at least one request decodes, none prefills or is in
    an unknown phase (their reads would be counted as decode's), no second GPU process works, the bandwidth is
    known. Otherwise `value` is None and `why` names the first reason; `why` is None when nothing decodes (there is
    nothing to relate). `decoding` is the (fewest, most) requests decoding in the window: with more than one the
    figure is per token of all of them, lower than one request's because they share each pass over the weights.
    `window` is the number of seconds behind the figure. The overview names it beside the figure, because the values
    in its `now` column are the last second's and their quotient is another number."""
    rows = {key: list(series.get(key) or [])[-window:]
            for key in ('mem', 'decode', 'decoding', 'prefilling', 'unclear', 'gpu_active')}
    nothing = dict(value=None, decoding=None, why=None, window=window)
    if min(len(values) for values in rows.values()) < window or not all(rows['decoding']):
        return nothing
    result = dict(value=None, decoding=(min(rows['decoding']), max(rows['decoding'])), why=None, window=window)
    if any(rows['prefilling']):
        result['why'] = 'prefill'
    elif any(rows['unclear']):
        result['why'] = 'other request'
    elif any(count is None for count in rows['gpu_active']):
        result['why'] = 'no process list'
    elif any(count > 1 for count in rows['gpu_active']):
        result['why'] = 'other GPU work'
    elif any(value is None for value in rows['mem']):
        result['why'] = 'bandwidth unknown'
    elif all(rows['decode']):                       # a rate for every second; a slot that just started has none yet
        result['value'] = sum(rows['mem']) / sum(rows['decode'])
    return result


class HostTrends:
    """Per-host history for the overview: GPU and CPU load, summed slot rates, the share of time the engine stalled
    on I/O and disk throughput, once per second, and the lowest available RAM since start. Host views are rebuilt for every frame; this keeps what must outlive one frame."""

    def __init__(self, length=TREND_LENGTH):
        self.length = length
        self.clear()

    def clear(self):
        self.series, self.lows, self.last, self.thermals, self.gpus = {}, {}, {}, {}, {}
        self.processes, self.more = {}, {}
        self.io_sources = {}
        self.flows, self.mem_peaks = set(), {}
        self.power_limits = {}          # per host: the GPUs that have reported an enforced power limit
        self.clocks = {}                # per host: the APU clocks beside the GPU's that it has reported

    def flow(self, host, second):
        """What an AMD APU reports about memory traffic and limits right now, or None for a host that never has.

        The source is the probe's `apu` reading: the DRAM read bandwidth of the whole SoC in GB/s and the share of
        the last second the SoC spent at a firmware power or temperature limit. Other hosts get no such rows; why
        an NVML host has none is in `flow_rows` in inferdeck.py.
        Once a host has reported a reading, its rows stay; a reading older than `READING_FRESH` is not passed on
        as now."""
        name = host['name']
        age = host.get('second_age')
        apu = second.get('apu') if second and age is not None and age <= READING_FRESH else None
        if apu is not None or host.get('apu_seen'):
            self.flows.add(name)
        if name not in self.flows:
            return None
        # The memory and the fabric clock stand beside the GPU's clock once the host has reported them, and keep
        # that place while a reading is missing. A table that never fills them (0 MHz is no clock) shows neither.
        clocks = self.clocks.setdefault(name, [])
        clocks += [key for key in ('uclk_mhz', 'fclk_mhz') if apu and apu.get(key) and key not in clocks]
        flow = dict(mem=None, write=None, state='no reading', gap=None, limit=None, limit_by=None, watts=None,
                    clock=None, memory_clock=None, fabric_clock=None, clocks_seen=tuple(clocks),
                    ceiling=host.get('dram_ceiling'))
        if apu is not None:
            limits = apu.get('limits')
            flow.update(mem=None if apu.get('read') is None else apu['read'] / 1000,
                        write=None if apu.get('write') is None else apu['write'] / 1000,
                        state=apu.get('state') or 'no reading', gap=apu.get('gap'), watts=apu.get('watts'),
                        clock=apu.get('gfx_mhz'), memory_clock=apu.get('uclk_mhz') or None,
                        fabric_clock=apu.get('fclk_mhz') or None)
            # The largest share counts and names the limit. A counter that could not be read leaves it unknown.
            if limits and all(share is not None for share in limits.values()):
                largest, flow['limit'] = max(limits.items(), key=lambda item: item[1])
                flow['limit_by'] = largest if flow['limit'] else None
        return flow

    def track_processes(self, name, current, now):
        """Fixed rows of active GPU processes: a process keeps its row while it runs; once its PID has ended the
        row is empty (the height stays) until a new process needs it. `current` is None while the host sends no
        list."""
        rows = self.processes.setdefault(name, [None]*PROCESS_ROWS)
        if current is None:
            return
        live = {p['pid']: p for p in current if p.get('activity') != 'last seen'}
        for index, row in enumerate(rows):
            if row is not None:
                rows[index] = live.pop(row['pid'], None)
        waiting = sorted(live.values(), key=lambda p: (p.get('activity') != 'active', p['pid']))
        for process in list(waiting):
            free = [i for i, row in enumerate(rows) if row is None]
            if not free:
                break
            rows[free[0]] = process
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
                                                   for key in ('util', 'cpu', 'decode', 'prefill', 'io_stall',
                                                               'read_bps', 'write_bps', 'mem', 'limit', 'limit_by',
                                                               'decoding', 'prefilling', 'unclear',
                                                               'gpu_active', 'available', 'swap_free', 'psi_full')})
            cpu = hw.get('cpu')
            second = host.get('second')
            if second:                  # the probe's one-second readings, when fresh, over the 3-s hardware sample
                cpu = second.get('cpu')
                if second.get('gpu_util'):
                    util = second['gpu_util'][0] if gpus else None
            storage = host.get('storage') or {}
            # The engine's stall share when its cgroup is readable, else the host's (the row names which one).
            stall = storage.get('engine_stall') if storage.get('engine') else storage.get('host_stall')
            source = (storage.get('engine'), storage.get('engine_pid'), storage.get('engine_birth'))
            if self.io_sources.get(name) != source:
                series['io_stall'].clear()  # never relabel another engine's or the host's history
                self.io_sources[name] = source
            flow = self.flow(host, second)
            activity = slot_activity(host) or {}
            trace = (host.get('hybrid') or {}).get('live') or {}
            memory = trace.get('memory') or {}
            processes = hw.get('gpu_processes')
            active = None if processes is None else sum(p.get('activity') == 'active' for p in processes)
            if now - self.last.get(name, float('-inf')) >= 1:
                self.last[name] = now
                for key, value in (('util', util), ('cpu', cpu), ('decode', decode), ('prefill', prefill),
                                   ('io_stall', stall), ('read_bps', storage.get('read_bps')),
                                   ('write_bps', storage.get('write_bps')),
                                   ('mem', flow and flow['mem']), ('limit', flow and flow['limit']),
                                   ('limit_by', flow and flow['limit_by']),
                                   ('decoding', activity.get('decode')), ('prefilling', activity.get('prefill')),
                                   ('unclear', activity.get('other')), ('gpu_active', active),
                                   ('available', memory.get('MemAvailable')), ('swap_free', memory.get('SwapFree')),
                                   ('psi_full', (trace.get('change') or {}).get('full_pct'))):
                    series[key].append(value)
            if flow:
                flow['per_token'] = bytes_per_token(series)
                known = [value for value in series['mem'] if value is not None]
                self.mem_peaks[name] = max([self.mem_peaks.get(name, 0.0)] + known)
                flow['peak'] = self.mem_peaks[name]
                host['flow'] = flow
            # The RAM bar and its minimum must refer to the same tick as the available-memory graph.
            if (host.get('hybrid') or {}).get('passive'):
                reading = series['available'][-1] if series['available'] else None
                host['hardware'] = hw = dict(hw, ram_available=reading * 2**20 if reading is not None else None)
            ram = hw.get('ram_available')
            low = self.lows.get(name)
            if ram is not None and (low is None or ram < low[0]):
                self.lows[name] = (ram, now)
            host['trend'] = dict({key: list(values) for key, values in series.items()}, ram_low=self.lows.get(name))
            # The temperature sensors a host has shown, so their LED fields keep their place while readings are missing.
            seen = self.thermals.setdefault(name, [])
            labels = [('GPU' if len(gpus) == 1 else f'GPU{i}') for i, g in enumerate(gpus)
                      if g.get('temp', g.get('temperature')) is not None]
            labels += ['CPU'] if (hw.get('cpu_thermal') or {}).get('temp') is not None else []
            seen += [label for label in labels if label not in seen]
            host['thermal_seen'] = list(seen)
            # The GPUs a host has shown, so their rows keep their place (as —) while the host sends no readings.
            if gpus:
                self.gpus[name] = [dict(name=g.get('name'), device=g.get('device'), **({'gtt_total': None} if 'gtt_total' in g else {}))
                                   for g in gpus]
            host['gpus_seen'] = list(self.gpus.get(name) or [])
            # An NVML GPU reports the power limit its driver enforces. Once it has, the limit keeps its place beside
            # the draw in the GPU row and reads — while a reading is missing.
            limits = self.power_limits.setdefault(name, set())
            limits.update(index for index, g in enumerate(gpus) if g.get('power_limit'))
            host['power_limit_seen'] = sorted(limits)
            if 'gpu_processes' in hw or name in self.processes:      # Linux hosts report their GPU processes
                self.track_processes(name, hw.get('gpu_processes'), now)
                host['process_rows'] = list(self.processes[name])
                host['process_more'] = self.more.get(name, 0)
                # No list from the host (disconnected or stale): the rows stay in place and are marked as old.
                host['process_stale'] = 'gpu_processes' not in hw


def inventory(path):
    config = json.loads(Path(path).read_text(encoding='utf-8-sig')) if path else {}
    config.setdefault('hosts', [])
    def name(value):
        return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,62}', value)
    if 'local' not in config:
        local = socket.gethostname()
        if not name(local):
            hosts = config['hosts'] if isinstance(config['hosts'], list) else []
            used = {str(h.get('name')).casefold() for h in hosts if isinstance(h, dict)}
            local, suffix = 'local', 1
            while local in used:
                local = f'local-{suffix}'
                suffix += 1
        config['local'] = local
    if not name(config.get('local')) or not isinstance(config.get('hosts'), list):
        raise ValueError('Expected a local name and a hosts list')
    names = {config['local'].casefold()}
    aliases = set()
    for entry in [config, *config['hosts']]:
        paths = Path if entry is config else PurePosixPath
        rules = entry.get('discovery_keys', {})
        if not isinstance(rules, dict) or not all(
                re.fullmatch(r'[1-9][0-9]{0,4}', port) and int(port) <= 65535 and isinstance(rule, dict)
                and set(rule) == {'key_file', 'executable'} and all(
                    isinstance(v, str) and v and v.isprintable() for v in rule.values())
                and paths(rule['executable']).is_absolute()
                and (paths(rule['key_file']).is_absolute() or rule['key_file'].startswith('~/'))
                for port, rule in rules.items()):
            raise ValueError('discovery_keys requires a port, absolute executable and absolute or ~/ key_file')
    for host in config['hosts']:
        if not name(host['name']) or host['name'].casefold() in names or not name(host['ssh']) or host['ssh'] in aliases:
            raise ValueError('Invalid or duplicate host name / SSH alias')
        names.add(host['name'].casefold())
        aliases.add(host['ssh'])
        for flag in ('unified_memory', 'discover_engine_logs', 'follow_listeners'):
            if not isinstance(host.get(flag, False), bool):
                raise ValueError(f'{flag} must be a boolean')
        for key in ('profile_lock', 'profile_log'):
            if key in host and not isinstance(host[key], str):
                raise ValueError(f'{key} must be a path')
        if 'hybrid' in host:
            ports = host['hybrid']
            if (not isinstance(ports, dict) or set(ports) != {'primary', 'specialist', 'gateway'}
                    or not all(type(p) is int and 0 < p < 65536 for p in ports.values())
                    or len(set(ports.values())) != 3):
                raise ValueError('hybrid needs distinct primary, specialist and gateway ports')
        if 'hybrid_history' in host:
            path_on_host = host['hybrid_history']
            if (not host.get('hybrid') or not isinstance(path_on_host, str) or not path_on_host.startswith('/')
                    or '..' in path_on_host.split('/') or not path_on_host.isprintable()):
                raise ValueError('hybrid_history needs a hybrid host and an absolute run directory on it')
        ceiling = host.get('dram_ceiling')
        if ceiling is not None and (type(ceiling) not in (int, float) or not 0 < ceiling < 100000):
            raise ValueError('dram_ceiling must be the measured memory bandwidth in GB/s')
        log = host.get('dram_log')
        if log is not None:
            # The file a host's DRAM outages are kept in. A relative path stands beside the inventory. The folder
            # must exist: a log that cannot be written would lose what it is there to keep, without a sign.
            if not isinstance(log, str) or not log.strip():
                raise ValueError('dram_log must be a file path')
            target = Path(os.path.expanduser(log))
            target = target if target.is_absolute() else Path(path).resolve().parent / target
            if not target.parent.is_dir() or target.is_dir():
                raise ValueError(f'dram_log: {target.parent} must be an existing folder and {target.name} a file')
            host['dram_log'] = str(target)
        led_ports = host.get('led_ports')
        if led_ports is not None and (not isinstance(led_ports, list)
                                      or not all(type(p) is int and 0 < p < 65536 for p in led_ports)):
            raise ValueError('led_ports must be a list of port numbers')
        endpoints = set()
        for endpoint in host.setdefault('endpoints', []):
            if (not name(endpoint['name']) or endpoint['name'] in endpoints
                    or endpoint['adapter'] not in ('openai', 'llama.cpp', 'gufo', 'crucible')
                    or type(endpoint['port']) is not int or not 0 < endpoint['port'] < 65536
                    or not isinstance(endpoint.get('engine_log', False), bool)
                    or not isinstance(endpoint.get('cpu_helper', False), bool)
                    or endpoint.get('address', '127.0.0.1') not in ('127.0.0.1', '::1')
                    or ('key_file' in endpoint and not isinstance(endpoint['key_file'], str))
                    or ('group' in endpoint and not name(endpoint['group']))
                    or ('client_url' in endpoint and not client_url_valid(endpoint['client_url']))
                    or not isinstance(endpoint.get('profiles', {}), dict)
                    or not all(name(k) and isinstance(u, str) and re.fullmatch(r'[A-Za-z0-9_.@-]{1,120}\.service', u)
                               for k, u in endpoint.get('profiles', {}).items())):
                raise ValueError('Invalid or duplicate endpoint')
            endpoints.add(endpoint['name'])
    return config


def client_url_valid(url):
    """An http(s) URL with a host, as a client on this computer is configured to reach the endpoint."""
    if not isinstance(url, str) or len(url) > 300 or any(not c.isprintable() or c.isspace() for c in url):
        return False
    try:
        parts = urllib.parse.urlsplit(url)
        parts.port                                      # raises on a port that is not a number
    except ValueError:
        return False
    return parts.scheme in ('http', 'https') and bool(parts.hostname) and not parts.username and not parts.password


def client_check_url(url, adapter):
    """The light request InferDeck makes for a client URL: the server's own health route for llama.cpp and Gufo,
    the model list for other OpenAI-style servers. A client URL may name a full route (`/v1/chat/completions`);
    the check uses the part before `/v1`, the way a client builds its routes on a base URL."""
    parts = urllib.parse.urlsplit(url)
    path = parts.path
    base = path[:path.find('/v1')] if '/v1' in path else path
    route = '/health' if adapter in ('llama.cpp', 'gufo') else '/v1/models'
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, base.rstrip('/') + route, '', ''))


def client_target(url):
    """host:port as the check line shows it."""
    parts = urllib.parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme == 'https' else 80)
    host = f'[{parts.hostname}]' if ':' in parts.hostname else parts.hostname
    return f'{host}:{port}'


def failure_text(error, timeout):
    """What went wrong on the way, as the operating system reported it; no guess about the cause."""
    reason = getattr(error, 'reason', error)
    if isinstance(reason, ssl.SSLCertVerificationError):
        return 'TLS certificate not trusted'
    if isinstance(reason, ssl.SSLError):
        return 'TLS failed'
    if isinstance(reason, ConnectionRefusedError):
        return 'connection refused'
    if isinstance(reason, ConnectionResetError):
        return 'connection reset'
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return f'no answer within {timeout} s'
    if isinstance(reason, socket.gaierror):
        return 'name not resolved'
    if isinstance(reason, OSError) and reason.strerror:
        return reason.strerror.rstrip('.').lower()[:60]
    return type(reason).__name__


def check_client(url, adapter, timeout=CLIENT_TIMEOUT):
    """One GET from this computer to the endpoint's client URL, without credentials and without a proxy from the
    environment. Any HTTP answer below 500 means the API was reached (401 and 403 too: no key is sent)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(client_check_url(url, adapter), headers={'User-Agent': 'InferDeck'})
    start = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as response:
            code = response.status
    except urllib.error.HTTPError as error:
        with error:
            code = error.code
    except (urllib.error.URLError, OSError, ValueError) as error:
        return dict(ok=False, code=None, ms=None, text=failure_text(error, timeout))
    return dict(ok=code < 500, code=code, ms=round(1000 * (time.monotonic() - start)), text=None)


def journal_row(record, now):
    """Keep the journal clock for display and the monotonic estimate for ordering."""
    stamp = re.sub(r'(\.\d{6})\d+', r'\1', record['completed'])
    try:
        wall = datetime.datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp()
        end = wall - (time.time() - now)
        if record.get('recovered'):
            wall = None  # The redirected stream had no timestamp for this earlier completion.
    except (OSError, OverflowError, ValueError):
        wall, end = None, now
    finish, outcome = record.get('finish'), record.get('outcome')
    if finish == 'cancelled' or outcome not in (None, 'completed'):
        status = 'cancelled'
    else:
        status = {'stop': 'done', 'length': 'length', 'tool_calls': 'done'}.get(finish, 'ended')
    ms = lambda key: record[key] / 1000 if isinstance(record.get(key), (int, float)) else None
    task = record['request'][1:]
    if record.get('kind') == 'image':
        failed = not isinstance(record.get('status'), int) or record['status'] >= 400 or outcome not in (None, 'completed')
        return dict(slot='–', task=int(task) if task.isdigit() else record['request'], end=end, end_wall=wall, source='journal',
                    kind='image', status='failed' if failed else 'image', server_elapsed=ms('duration_ms'),
                    error=record.get('error') or (str(record.get('status')) if failed else None),
                    image_size=record.get('size'), image_steps=record.get('steps'), image_mode=record.get('mode'),
                    image_references=record.get('references'), encode_s=ms('prompt_ms'), denoise_s=ms('denoise_ms'),
                    vae_s=ms('vae_ms'))
    row = dict(slot='–', task=int(task) if task.isdigit() else record['request'], end=end, end_wall=wall, source='journal',
               status=status, input=record.get('prompt_tokens'), cached=record.get('cached_tokens'),
               new=record.get('prefill_tokens'), output=record.get('completion_tokens', record.get('generated_tokens')),
               output_exact=record.get('output_exact', True), server_elapsed=ms('duration_ms'),
               engine_first_token_s=ms('ttft_ms'), prefill_rate=record.get('prefill_tps') or None,
               prefill_exact=record.get('prefill_exact', True), decode_rate=(record.get('decode_tps') if 'completion_tokens' in record
                            else record.get('decode_tps') or None),
               decode_exact=record.get('decode_exact', True))
    for key in ('ctx_end', 'slot_context', 'cache_bytes', 'acceptance_pct', 'decoders_per_pass',
                'queue_s', 'stall_s', 'restore_s', 'also_retired'):
        if key in record:
            row[key] = record[key]
    if 'draft_proposed' in record:
        row['drafts'] = (record.get('draft_accepted'), record['draft_proposed'])
    return row


def strata_row(record, now):
    """A finished request as Strata recorded it (/metrics "requests"). `time` is the request's start on the wall
    clock; `end` goes onto this process's monotonic clock like the Gufo journal rows."""
    wall = record['time'] + (record.get('duration_s') or 0)
    end = wall - (time.time() - now)
    # PolyStrata names a cancelled request `cancel`, Strata `cancelled`: both read `cancel` in the table.
    status = {'stop': 'done', 'length': 'length', 'tool_calls': 'done', 'cancelled': 'cancelled',
              'cancel': 'cancelled'}.get(record.get('finish'), 'ended')
    prompt, reused = record.get('prompt_tokens'), record.get('reused')
    new = prompt - reused if type(prompt) is int and type(reused) is int and 0 <= reused <= prompt else None
    seconds = record['prompt_ms'] / 1000 if isinstance(record.get('prompt_ms'), (int, float)) and record['prompt_ms'] > 0 else None
    return dict(slot='–', task=str(record.get('id', ''))[:6], end=end, end_wall=wall, source='strata', status=status,
                input=prompt, cached=reused, new=new, output=record.get('output_tokens'), output_exact=True,
                server_elapsed=record.get('duration_s'), engine_first_token_s=record.get('first_engine_token_s'),
                prefill_rate=round(new / seconds, 1) if new and seconds else None, prefill_exact=True,
                drafts=(record.get('drafts_accepted'), record.get('drafts_offered')),
                decode_rate=record.get('decode_tok_s') or None, decode_exact=True)


def crucible_gauges(data):
    """Use only unique, unlabelled gauges. Summing per-segment samples would double-count."""
    values = {}
    if data.get('metrics_status') != 200 or not isinstance(data.get('metrics'), str):
        return values
    names = {'active_requests': 'active', 'queued_requests': 'queued', 'sessions': 'sessions',
             'context_tokens': 'context', 'up': 'up'}
    for line in data['metrics'].splitlines():
        match = re.fullmatch(r'crucible_([a-z_]+)\s+([0-9]{1,15})(?:\.0+)?\s*', line)
        if match and match[1] in names:
            field = names[match[1]]
            values[field] = None if field in values else int(match[2])
    return {k: v for k, v in values.items() if v is not None}


def crucible_snapshot(data, age):
    """Retire old engine snapshots independently of transport health."""
    pool = data.get('crucible_kv_pool')
    code = data.get('crucible_kv_status', 200)
    warning = None
    if code in (401, 403):
        warning = f'KV denied ({code})'
    elif code in (404, 405, 501):
        warning = 'KV unsupported'
    elif code != 200 or not isinstance(pool, dict):
        warning = 'KV unavailable'
    elif pool.get('unsupported_schema'):
        warning = 'KV schema unsupported'
    elif pool.get('supported') is False:
        warning = 'KV unsupported'
    else:
        sessions = pool.get('sessions') or {}
        items = sessions.get('items') or []
        sample_age = pool.get('sample_age_s')
        active = data['crucible'].get('active')
        # A cached pool may still describe a request that finished before the
        # health read. A later pool can legitimately contain a new admission.
        ended = {r.get('request') for r in data.get('journal') or []
                 if r.get('completed') and (data.get('owner_pid') is None
                                            or r.get('instance') in (None, data['owner_pid']))}
        ended.update(data.get('retired_requests', ()))
        resumed = {e.get('request_id') for e in data.get('crucible_live') or []}
        streams = sessions.get('active_streams')
        # Older state can miss an admission as well as a completion. A partial
        # item list alone never proves a smaller number of active streams.
        conflict = (active is not None and (len(items) > active or
                    (type(streams) is int and streams != active)))
        ids = {crucible_request_id(i.get('id')) for i in items}
        if not (items or any(k != 'items' for k in sessions)
                or any(pool.get(k) for k in ('tokens', 'segments', 'stats'))):
            warning = 'KV unavailable'
        elif type(sample_age) not in (int, float) or not math.isfinite(sample_age):
            warning = 'KV unavailable (no age)'
        elif (sample_age < -.001 or max(0, sample_age) + age > CRUCIBLE_LIVE_SECONDS
              or (pool.get('before_health') and conflict)
              or any(f'r{i}' in ended for i in ids - resumed)):
            warning = 'KV stale'
    if warning:
        return dict(data, crucible_kv_pool=None), warning
    return data, None


def observed_decoders(slots, limit, active=None):
    """active_decoders is a single engine-wide sample repeated on several request events."""
    observations = [(row['decoder_age'], row.get('active_decoders')) for row in slots or []
                    if 'decoder_age' in row]
    if not observations:
        return None
    newest = min(age for age, _ in observations)
    counts = {v for age, v in observations if age == newest}
    if len(counts) == 1 and None not in counts:
        value = counts.pop()
        # Occupancy is only an upper bound. Prefilling and paused sessions
        # cannot decode. Never substitute a row count for the measured gauge.
        decoding = [r for r in slots if r.get('phase') == 'decode']
        if value < len(decoding) and any('decoder_age' not in r for r in decoding):
            return None  # A new decoder may have joined since the last event.
        bounds = [n for n in (limit, active) if n is not None]
        if bounds:
            excluded = sum(r.get('phase') in ('prefill', 'paused') for r in slots)
            if value > min(bounds) - excluded:
                return None
        return value
    return None


def crucible_slots(data):
    """Aggregate Crucible health as stable slot rows; never invent per-request assignments."""
    info = data.get('crucible') if isinstance(data.get('crucible'), dict) else {}
    sessions = info.get('sessions')
    if type(sessions) not in (int, float) or not math.isfinite(sessions) or sessions < 0:
        return None
    if int(sessions) != sessions or sessions > 4096:
        return None
    sessions = int(sessions)
    active = info.get('active')
    if type(active) in (int, float) and math.isfinite(active) and active >= 0:
        active = int(active) if int(active) == active and active <= sessions else None
    else:
        active = None
    context = info.get('context')
    context = int(context) if type(context) in (int, float) and math.isfinite(context) and context > 0 else None
    rows = []
    for slot in range(sessions):
        busy = slot < active if active is not None else None
        phase = 'busy' if busy else 'idle' if busy is False else 'unknown'
        rows.append(dict(id=None, request_label='—', slot=None, n_ctx=context, occupancy=None, cached=None, processed=None,
                         observed=busy, running=busy, phase=phase, activity=phase, task=None,
                         decode_rate=None, prefill_rate=None))
    return rows


def crucible_request_id(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r'(?:req-)?([0-9]{1,20})', value)
        if match:
            return int(match.group(1))
    return None


def crucible_request_slots(data, event_age=0.0):
    """Request-keyed Crucible rows; never assign a request to a physical slot number."""
    def count(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    health = data.get('crucible') if isinstance(data.get('crucible'), dict) else {}
    pool = data.get('crucible_kv_pool') if isinstance(data.get('crucible_kv_pool'), dict) else {}
    sessions = pool.get('sessions') if isinstance(pool.get('sessions'), dict) else {}
    items = sessions.get('items') if isinstance(sessions.get('items'), list) else []
    live = data.get('crucible_live') if isinstance(data.get('crucible_live'), list) else []
    live_by_id = {}
    for entry in live:
        if not isinstance(entry, dict):
            continue
        request_id = crucible_request_id(entry.get('request_id'))
        if request_id is not None:
            live_by_id[request_id] = entry
    context = health.get('context') if count(health.get('context')) and health['context'] > 0 else None
    base_age = event_age if count(event_age) else 0.0

    def event_rate(request_id, phase):
        entry = live_by_id.get(request_id)
        if not entry or entry.get('phase') != phase:
            return None
        age = base_age + (entry.get('age_s') if count(entry.get('age_s')) else 0.0)
        # Decode streams continuously, so an estimate older than a few seconds is a stall,
        # not throughput. Prefill advances in whole chunks (observed: 16K-token chunks arrive
        # ~9 s apart at ~1.8K tok/s), and the stored rate is the last chunk's completed
        # counter delta, not a running estimate: keep it while the pool still reports the
        # request in prefill, until a fresh event or a state change supersedes it.
        if age > (30.0 if phase == 'prefill' else CRUCIBLE_LIVE_SECONDS):
            return None
        value = entry.get(phase + '_rate')
        return value if count(value) else None

    def event_phase(request_id):
        entry = live_by_id.get(request_id)
        if not entry or entry.get('phase') not in ('prefill', 'decode'):
            return None
        age = base_age + (entry.get('age_s') if count(entry.get('age_s')) else 0.0)
        return entry['phase'] if age <= CRUCIBLE_LIVE_SECONDS else None

    def make_row(request_id, phase, item=None, event=None):
        item = item or {}
        event = event or {}
        prompt = item.get('prompt_tokens') if count(item.get('prompt_tokens')) else event.get('prompt_tokens')
        generated = item.get('generated_tokens') if count(item.get('generated_tokens')) else event.get('generated_tokens')
        if not count(prompt):
            prompt = None
        if not count(generated):
            generated = None
        # The engine reserves the full prompt up front. A row progress event is not
        # a measurement of physical occupancy, and done includes restored tokens.
        occupancy = prompt + generated if phase == 'decode' and None not in (prompt, generated) else None
        row = dict(id=request_id, request_label=f'req-{request_id}', slot=None, task=request_id,
                   observed=True, running=True, phase=phase, activity=phase, n_ctx=context,
                   occupancy=occupancy,
                   input=prompt, decoded=generated, cached=None, processed=None,
                   decode_rate=None, prefill_rate=None, decode_exact=False, prefill_exact=False)
        for key in ('age_s', 'private_pages', 'shared_prefix_pages', 'spilled_pages'):
            if count(item.get(key)):
                row[key] = item[key]
        age = base_age + (event.get('age_s') if count(event.get('age_s')) else 0.0)
        if phase == 'prefill' and event.get('phase') == phase and age <= 30:
            done = event.get('done')
            if count(done) and prompt is not None and done <= prompt and event.get('prompt_tokens') == prompt:
                row['progress'] = done
        if phase == 'decode' and event.get('phase') == phase and age <= CRUCIBLE_LIVE_SECONDS:
            decoders = event.get('active_decoders')
            if count(event.get('age_s')):
                row['decoder_age'] = age
                if type(decoders) is int and decoders >= 0:
                    row['active_decoders'] = decoders
        rate = event_rate(request_id, phase)
        if rate is not None:
            row[phase + '_rate'] = rate
        return row

    # Health describes occupancy and is sampled milliseconds apart from the pool, so at a
    # request boundary the counts can disagree for one poll. Pool items are the server's own
    # request-keyed session rows: keep them (the pool is the more specific source) instead of
    # dropping the whole table and falling back to anonymous aggregate rows, which read as the
    # live display vanishing mid-request. A recent journal delta alone still cannot override
    # explicit idle.
    active = health.get('active')
    active = int(active) if count(active) and int(active) == active else None
    rows, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        request_id = crucible_request_id(item.get('id'))
        if request_id is None or request_id in seen:
            continue
        # A fresh journal event supplies the phase and rate even when the pool state is missing or merely busy;
        # without one, the row stays busy/unknown instead of inventing a physical slot or a numeric rate.
        event = live_by_id.get(request_id)
        state = item.get('state')
        phase = state if state in ('prefill', 'decode', 'paused') else event_phase(request_id) or 'busy'
        # A cached snapshot can predate the first generation event. A paused request
        # always needs a positive resume signal from the pool.
        if (phase in ('prefill', 'decode') and event_phase(request_id) == 'decode'
                and count(pool.get('sample_age_s')) and count(event.get('age_s'))
                and event['age_s'] < pool['sample_age_s']
                and count(event.get('generated_tokens'))
                and (not count(item.get('generated_tokens'))
                     or event['generated_tokens'] > item['generated_tokens'])):
            phase = 'decode'
            item = dict(item, generated_tokens=event['generated_tokens'])
        rows.append(make_row(request_id, phase, item=item, event=event))
        seen.add(request_id)
    # Never fill gaps in a partial pool with uncorroborated journal identities, and never
    # override health's explicit idle (active 0) with a late journal delta.
    if not items and active != 0 and (not pool or active is not None):
        for request_id, entry in live_by_id.items():
            phase = entry.get('phase')
            if request_id in seen or phase not in ('prefill', 'decode'):
                continue
            age = base_age + (entry.get('age_s') if count(entry.get('age_s')) else 0.0)
            if age > CRUCIBLE_LIVE_SECONDS:
                continue
            rows.append(make_row(request_id, phase, event=entry))
            seen.add(request_id)
    if not rows:
        return []
    maximum = health.get('sessions') if count(health.get('sessions')) else sessions.get('max_streams')
    if active is not None and len(rows) > active and not items:
        return []  # Journal events alone cannot agree with health; let the caller use aggregate rows.
    if count(maximum):
        if len(rows) > maximum or maximum > 4096 or int(maximum) != maximum:
            return []
        for _ in range(max(0, int(maximum) - len(rows))):
            busy = len(rows) < active if active is not None else None
            phase = 'busy' if busy else 'idle' if busy is False else 'unknown'
            rows.append(dict(id=None, request_label='—', slot=None, task=None, observed=busy, running=busy,
                             phase=phase, activity=phase, n_ctx=context, occupancy=None, input=None,
                             decoded=None, cached=None, processed=None, decode_rate=None, prefill_rate=None))
    return rows


def crucible_has_live_requests(data):
    pool = data.get('crucible_kv_pool') if isinstance(data.get('crucible_kv_pool'), dict) else {}
    sessions = pool.get('sessions') if isinstance(pool.get('sessions'), dict) else {}
    items = sessions.get('items') if isinstance(sessions.get('items'), list) else []
    return bool(items or data.get('crucible_live'))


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
    if data.get('crucible') and data.get('health') == 'ok':
        return 'ready'
    if adapter == 'openai':
        return 'models listed · readiness unknown' if data.get('models') else 'readiness unknown'
    if data.get('health') != 'ok':
        return 'readiness unknown'
    if data.get('image'):
        return 'ready · image generation'
    if not isinstance(data.get('slots'), list):
        return 'ready · slots unavailable'
    if data.get('strata_live'):
        return 'ready'
    if data.get('embedding') and not data.get('metrics'):
        return 'ready · embeddings'
    if not data.get('metrics'):
        if data.get('metrics_status') in (404, 405, 501):
            return 'ready · metrics unsupported'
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
    if state == 'unrecognized API':
        engine = 'HTTP'
    owner = processes.get(server['port'], {}) if server['local_machine'] else {}
    if engine == 'Strata' and state == 'ready' and server.get('metrics_status') != 'ok':
        state = 'ready · ' + ('metrics denied' if server.get('metrics_status') == 'access denied' else 'no telemetry')
        for slot in slots or []:
            if slot.get('observed'):
                slot.update(activity='busy', phase='busy', decode_rate=None, prefill_rate=None)
    if engine == 'llama.cpp' and state == 'ready' and server.get('metrics_status') not in (None, 'ok'):
        status = server['metrics_status']
        if status == 'access denied':
            state = 'ready · metrics denied'
        elif status.startswith('disabled'):
            state = 'ready · metrics disabled'
        else:
            state = 'ready · metrics unavailable'
    if engine == 'Strata' and str(owner.get('name') or '').lower().startswith('strata-poly'):
        engine = 'PolyStrata'
    models = [server['model']] if server.get('model') else [m['name'] for m in server.get('models', []) if m.get('name')]
    if age is not None and not fresh:
        models = []
    address = server['label'] if not server['local_machine'] or '/' in server['label'] else None
    return dict(name=server['label'], port=server['port'], adapter=engine, models=models, state=state, age=age,
                address=address, embedding=bool(server.get('embedding')),
                model_file=server.get('model_file'),         # kept while stale: the Weights row stays
                slots=slots, rates=server.get('recent_rates', {}) if fresh and server.get('metrics_status') == 'ok' else {},
                history=server.get('history', []), kv_pool=server.get('kv_pool') if fresh else None,
                detail=server.get('detail') if fresh and state.startswith('ready') else None,
                missing_telemetry=state in ('ready · metrics denied', 'ready · no telemetry'),
                ram_reports=server.get('ram_reports') if fresh else None)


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
                 endpoints=[], candidates=[], unknown=snap.get('unknown', []),
                 unified_memory=False, discover=snap.get('discover'))
    unassigned = []
    for server in snap['servers']:
        if server['quiet']:
            if server['local_machine']:
                local['candidates'].append(server['label'])
            continue
        ep = direct_endpoint(server, snap['processes'])
        (local['endpoints'] if server['local_machine'] else unassigned).append(ep)
    for old in snap.get('retired', []):
        # A stopped local server: no slots, only what it finished while it ran.
        local['endpoints'].append(dict(name=old['label'], port=old['port'], adapter=old['engine'],
                                       models=[old['model']] if old.get('model') else [],
                                       state='stopped ' + time.strftime('%H:%M', time.localtime(old['stopped'])),
                                       age=None, model_file=old.get('model_file'), slots=None, rates={},
                                       history=old['history'], kv_pool=None))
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
        self.engine = None          # the engine that owned the port at the last sample, kept while it is stale
        self.journal = None         # finished requests from the engine's own journal (Gufo), newest first
        self.instance = None        # (engine, PID) of the process that last owned the port, where the probe sees it
        self.boundaries = []        # newest first: when another process took the port, and which engine it replaced
        self.strata = False         # the server has shown Strata's live block once; its "outside slots" row stays
        self.crucible_request_mode = False
        self.pool_rows = 0

    def retire_turns(self, records, pid):
        """Invalidate the preceding poll immediately, even during a blocked HTTP read."""
        if not self.data.get('crucible') or pid is None or pid != self.data.get('owner_pid'):
            return
        ended = set(self.data.get('retired_requests', ()))
        for r in records:
            if r.get('instance') == pid and r.get('completed'):
                ended.add(r.get('request'))
                ended.update(r.get('also_retired', ()))
        if not ended:
            return
        self.data = self.with_retirements(self.data, ended, asynchronous=True)

    @staticmethod
    def with_retirements(data, ended, asynchronous=False):
        live = data.get('crucible_live') or []
        if not asynchronous:
            # The follower clears live entries on completion under its lock.
            # A live entry in the same batch as its turn was observed afterwards.
            batch = {r.get('request') for r in data.get('journal') or []
                     if r.get('instance') == data.get('owner_pid')}
            ended.difference_update(f"r{e.get('request_id')}" for e in live
                                    if f"r{e.get('request_id')}" in batch)
        items = ((data.get('crucible_kv_pool') or {}).get('sessions') or {}).get('items') or []
        ids = {crucible_request_id(i.get('id')) for i in items}
        ids.update(e.get('request_id') for e in live)
        overlap = any(f'r{i}' in ended for i in ids)
        if overlap:
            # Health can already include another request. Never subtract one to
            # manufacture a new count. An explicit zero is still informative.
            live = [dict(e, active_decoders=None) for e in live if f"r{e.get('request_id')}" not in ended]
            data = dict(data, crucible_live=live)
            if asynchronous and data['crucible'].get('active'):
                data['crucible'] = dict(data['crucible'], active=None)
        return dict(data, retired_requests=list(ended))

    def completed(self, records, instance, now):
        """A completion never refreshes API health, slots or the hardware sample."""
        rows = {r.get('identity', ('previous', i)): r for i, r in enumerate(self.journal or [])}
        for record in records:
            if not isinstance(record, dict) or not record.get('completed') or not record.get('request'):
                continue
            key = (record.get('instance', instance), record['request'], record['completed'])
            if key not in rows:
                rows[key] = dict(journal_row(record, now), identity=key)
        self.journal = sorted(rows.values(), key=lambda r: r['end'], reverse=True)[:RECENT_KEEP]

    def ingest(self, now, data):
        crucible = isinstance(data.get('crucible'), dict)
        if crucible:
            gauges = crucible_gauges(data)
            health = dict(data['crucible'])
            fallback = []

            def valid(name, value):
                return (type(value) is int and 0 <= value < 2**64
                        and (name != 'sessions' or value <= 4096)
                        and (name != 'context' or value > 0))

            for name in ('sessions', 'context', 'active', 'queued'):
                if not valid(name, health.get(name)):
                    candidate = gauges.get(name)
                    health[name] = candidate if valid(name, candidate) else None
                    if health[name] is not None:
                        fallback.append(name)
            data = dict(data, crucible=health, gauge_fields=fallback, has_gauges=bool(gauges))
        slots = isinstance(data.get('slots'), list) or crucible
        pid = data.get('owner_pid')
        # Slot and request IDs can restart at one across models or engine children.
        if self.strata and ((pid and self.instance and pid != self.instance[1]) or
                            (data.get('models') and self.data.get('models') and data['models'] != self.data['models'])):
            self.journal = None
            self.valid = False
            self.last_slots = None
        switched = ((data.get('engine') and self.engine and data['engine'] != self.engine)
                    or (pid and self.instance and pid != self.instance[1]))
        if switched:
            if self.journal is not None and not crucible and not isinstance(data.get('journal'), list):
                # A replacement can be a standalone Gufo without a journal, even on the
                # same port. The predecessor's journal must not mask new slot results.
                self.carried = self.journal + self.carried
                self.recent = []
                self.journal = None
            self.strata = False
            self.valid = self.crucible_request_mode = False
            self.slots_at, self.last_slots = None, None
            self.pool_rows = 0
        if crucible:
            # A worker can return the same cached pool on successive polls after a
            # completion. Only reuse completion evidence from this exact process.
            if pid:
                retired = set()
                for row in self.journal or []:
                    if row.get('identity') and row['identity'][0] == pid:
                        retired.add(row['identity'][1])
                        retired.update(row.get('also_retired', ()))
                for r in data.get('journal') or []:
                    if r.get('completed') and r.get('instance') == pid:
                        retired.add(r.get('request'))
                        retired.update(r.get('also_retired', ()))
                data = self.with_retirements(data, retired)
            current, _ = crucible_snapshot(data, 0)
            pool = current.get('crucible_kv_pool')
            if pool:
                self.pool_rows = 1 + bool(pool.get('segments')) + bool(pool.get('stats'))
        log_id = data.get('log_id')
        changed = log_id is not None and log_id != self.log_id
        gap = self.slots_at is None or now - self.slots_at > STALE_SECONDS     # a single failed read is not a gap
        if (changed or switched or (slots and (not self.valid or now - self.at > STALE_SECONDS
                                   or data.get('models') != self.data.get('models') or gap))):
            # A fresh tracker for a new server or a long gap. Its finished requests stay listed until newer
            # ones replace them; only the live slot state starts over.
            kept = [r for r in self.recent + self.carried if r.get('end') is not None]
            self.carried = sorted(kept, key=lambda r: r['end'], reverse=True)[:RECENT_KEEP]
            self.source = self.new_source()
            self.recent = []
        self.log_id = log_id
        self.data, self.at = data, now
        if data.get('engine'):
            self.engine = data['engine']
        if data.get('engine') and type(data.get('owner_pid')) is int:
            instance = (data['engine'], data['owner_pid'])
            if self.instance is not None and instance != self.instance:
                # Another process answers on this port: a restart, or another engine. The requests that ended
                # before now belong to its predecessor; the recent table marks the place.
                self.boundaries = ([dict(at=now, engine=self.instance[0], same=instance[0] == self.instance[0])]
                                   + self.boundaries)[:BOUNDARY_KEEP]
            self.instance = instance
        if isinstance(data.get('strata_live'), dict):
            self.strata = True
        if isinstance(data.get('journal'), list):
            # The engine's own record replaces the poll-derived rows: exact counts, rates and cancellations.
            self.completed(data['journal'], self.instance, now)
        if isinstance(data.get('strata_requests'), list):
            # Strata reports its last requests on every poll: merge by request id, newest first.
            rows = {r['task']: r for r in self.journal or []}
            for record in data['strata_requests']:
                if isinstance(record.get('time'), (int, float)) and record.get('id'):
                    row = strata_row(record, now)
                    rows.setdefault(row['task'], row)
            self.journal = sorted(rows.values(), key=lambda r: r['end'], reverse=True)[:RECENT_KEEP]
        self.valid = True
        if slots:
            self.slots_at = now
            if crucible and crucible_has_live_requests(current):
                self.last_slots = crucible_request_slots(current)
                self.crucible_request_mode = bool(self.last_slots)
                if not self.last_slots:
                    self.last_slots = crucible_slots(data)
            else:
                self.last_slots = data['slots'] if isinstance(data.get('slots'), list) else crucible_slots(data)
                self.crucible_request_mode = False
            if not crucible:
                metrics = self.parse_metrics(data.get('metrics', ''))
                raw = dict(engine=(self.engine or self.config['adapter']).lower(), slots=(200, data['slots'], None),
                           metrics=(data.get('metrics_status'), metrics or None, None))
                live = data.get('strata_live')
                if live and len(data['slots']) == 1 and not live.get('outside_slots'):
                    # Reuse the direct slot adapter for absolute prefill progress.
                    raw['strata'] = dict(live=live)
                self.source.ingest(now, raw)
        if log_id:
            self.source.set_log(log_id, None)
            self.source.embedding = bool(data.get('embedding'))
            if data.get('log_lines'):
                self.source.ingest_log_events(data['log_lines'], now)
        else:
            self.source.log = None
        if (slots and not crucible) or log_id:
            self.recent = list(self.source.history)
        if data.get('key_error') or any(data.get(k) in (401, 403) for k in ('model_status','health_status','slots_status','metrics_status')):
            self.recent, self.carried = [], []
            self.journal = None
            self.slots_at, self.last_slots = None, None          # nothing from before is shown after a refusal
            self.crucible_request_mode = False

    def view(self, now, connected):
        age = None if self.at is None else max(0, now - self.at)
        state = endpoint_status(self.data, self.config['adapter'])
        fresh = self.valid and connected and age is not None and age <= STALE_SECONDS and not self.gone
        if self.gone:
            state = 'offline'
        elif not fresh:
            state = 'stale' if age is not None else 'awaiting sample'
        result = dict(name=self.config['name'], adapter=self.config['adapter'], engine=self.engine,
                      port=self.config['port'], age=age, state=state, image=bool(self.data.get('image')),
                      strata=self.strata, outside=None, group=self.config.get('group'),
                      detail=self.data.get('strata_detail') if fresh and state.startswith('ready') else None, gone=self.gone,
                      cpu_helper=self.config.get('cpu_helper', False),
                      embedding=bool(self.data.get('embedding')), last_models=self.data.get('models'),
                      profiles=self.config.get('profiles') or {}, boundaries=list(self.boundaries),
                      models=self.data.get('models') if fresh else None, slots=None, rates={},
                      kv_pool=self.data.get('kv_pool') if fresh and self.data.get('health') == 'ok' else None,
                      request_mode=self.crucible_request_mode, crucible_kv_pool=None,
                      history=self.journal if self.journal is not None else
                      [r for r in self.recent + self.carried if r.get('end') is not None])
        # Preserve slot positions during gaps, never the last busy count or decode rate.
        if fresh and self.data.get('crucible') and state == 'ready':
            current, warning = crucible_snapshot(self.data, age)
            result['crucible_kv_pool'] = current.get('crucible_kv_pool')
            result['gauge_fields'] = self.data.get('gauge_fields', [])
            if 'metrics_status' in current and not current.get('has_gauges'):
                code = current['metrics_status']
                if code == 200 and current.get('metrics'):
                    result['metrics_warning'] = 'metrics incomplete'
                else:
                    result['metrics_warning'] = 'metrics unsupported' if code in (404, 405, 501) else 'metrics unavailable'
            if warning:
                result['kv_warning'] = warning
                result['pool_rows'] = self.pool_rows
            else:
                result['pool_age'] = max(0, result['crucible_kv_pool']['sample_age_s']) + age
            if crucible_has_live_requests(current):
                result['slots'] = crucible_request_slots(current, event_age=age)
                result['request_mode'] = True
            else:
                result['slots'] = crucible_slots(self.data)
                result['request_mode'] = False
            if not result['slots']:
                result['slots'] = crucible_slots(self.data)
                result['request_mode'] = False
            result['aggregate'] = True
            result['queued'] = self.data['crucible'].get('queued')
            result['requests_processing'] = self.data['crucible'].get('active')
            result['n_ctx'] = self.data['crucible'].get('context')
            result['total_slots'] = self.data['crucible'].get('sessions')
            active = result['requests_processing']
            if active is None and result['crucible_kv_pool']:
                active = (result['crucible_kv_pool'].get('sessions') or {}).get('active_streams')
            result['active_decoders'] = observed_decoders(result['slots'], result['total_slots'], active)
        elif fresh and isinstance(self.data.get('slots'), list) and state.startswith('ready'):
            view = self.source.view(now)
            current = self.data['slots']
            observed = {s['id']: s.get('is_processing') for s in current}
            result['slots'] = [dict(s, phase=s['activity'], observed=observed.get(s['id'])) for s in view['slots']]
            live = self.data.get('strata_live')
            per_slot = {e['slot']: e for e in live.get('slots') or [] if isinstance(e, dict)} if live else {}
            if any(e.get('state') not in (None, 'idle') for e in per_slot.values()):
                # Strata reports each slot's state and rate in its live block (/slots has no n_decoded). Its per-slot
                # tok_s is the mean since the request started (generated / elapsed), hence marked as not exact.
                reading = [e for e in per_slot.values() if e.get('state') in ('reading', 'prefill', 'prefilling')]
                for slot in result['slots']:
                    entry = per_slot.get(slot['id'])
                    if not entry or not slot['observed']:
                        continue
                    if entry in reading:
                        # The live block's prefill rate is the running prompt's; it belongs to a slot only when one reads.
                        rate = live.get('prefill_tok_s_mean') if len(reading) == 1 else None
                        slot.update(phase='prefill', activity='prefill', prefill_rate=rate or None)
                    elif entry.get('state') in ('decoding', 'generating'):
                        slot.update(phase='decode', activity='decode', decode_rate=entry.get('tok_s') or None,
                                    decode_exact=False)
            elif live and len(result['slots']) == 1 and result['slots'][0]['observed']:
                # Strata serves one request at a time and reports its phase and rate itself (no n_decoded in /slots).
                reading = live.get('state') in ('reading', 'prefill', 'prefilling')
                rate = live.get('prefill_tok_s_mean') if reading else live.get('tok_s') or live.get('tok_s_mean')
                writing = live.get('state') in ('decode', 'decoding', 'generating', 'writing')
                phase = 'prefill' if reading else 'decode' if writing else 'busy'
                result['slots'][0].update(phase=phase, activity=phase, cached=live.get('reused'),
                                          prefill_rate=(rate or None) if reading else None,
                                          decode_rate=(rate or None) if writing else None)
            if self.data.get('metrics'):
                result['rates'] = view['recent_rates']
        elif self.last_slots:
            # Unreachable, stale or ended: keep the slot rows the endpoint last reported, without values, so the
            # block and its LED fields keep their place.
            phase = 'offline' if self.gone or state in ('API unreachable', 'stale') else 'no data'
            if (self.engine or '').lower() == 'crucible' or self.data.get('crucible'):
                result['kv_warning'] = 'KV stale' if not fresh else 'KV unavailable'
            result['slots'] = []
            for slot in self.last_slots:
                row = dict(id=slot['id'], n_ctx=slot.get('n_ctx'), occupancy=None, observed=None, running=None,
                           phase=phase, activity=phase)
                if self.crucible_request_mode:
                    row.update(id=None, task=None, request_label='—', slot=None)
                else:
                    for key in ('request_label', 'task', 'slot'):
                        if key in slot:
                            row[key] = slot[key]
                result['slots'].append(row)
        live = self.data.get('strata_live') if fresh and state.startswith('ready') else None
        if live:
            result['queued'] = live.get('queued') or None
            for slot in result.get('slots') or []:
                if not slot.get('observed'):
                    slot.update(prefill_rate=None, decode_rate=None)
        if self.strata and fresh and not live and state.startswith('ready'):
            result['state'] = 'ready · no telemetry'
            for slot in result.get('slots') or []:
                if slot.get('observed'):
                    slot.update(activity='busy', phase='busy', decode_rate=None, prefill_rate=None)
        if live and live.get('running') and live.get('outside_slots'):
            # Strata can serve a request outside its slots (no slot id): /slots then reads idle while the engine works.
            reading = live.get('state') == 'reading'
            result['outside'] = dict(
                state=live.get('state'), detail=live.get('phase'), phase='prefill' if reading else 'decode',
                rate=(live.get('prefill_tok_s_mean') if reading else live.get('tok_s') or live.get('tok_s_mean')) or None,
                mean=live.get('tok_s_mean'), prompt=live.get('prompt_tokens'), read=live.get('prompt_read'),
                total=live.get('prompt_total'), generated=live.get('generated'), max_tokens=live.get('max_tokens'),
                reused=live.get('reused'), count=live['outside_slots'])
        return result


def descendants(root):
    """PIDs below `root`, read from /proc."""
    parents = {}
    for entry in os.listdir('/proc'):
        if entry.isdigit():
            try:
                stat = Path('/proc', entry, 'stat').read_text()
                parents[int(entry)] = int(stat[stat.rindex(')')+2:].split()[1])
            except (OSError, ValueError):
                continue
    found, todo = [], [root]
    while todo:
        pid = todo.pop()
        children = [child for child, parent in parents.items() if parent == pid]
        found += children
        todo += children
    return found


def end_probe(process, local=False):
    """Stop a probe. Over SSH the closing session ends the followers the probe started (`podman logs -f`,
    `journalctl -f`); a probe started on this computer has no session of its own, so they are ended here."""
    followers = []
    if local and os.path.isdir('/proc'):
        try:
            os.kill(process.pid, signal.SIGSTOP)         # no new follower while the list is read
        except OSError:
            pass
        followers = descendants(process.pid)
    process.kill()
    for pid in followers:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


class DramOutages:
    """Keeps a host's DRAM outages in a file, when the inventory names one for the host (`dram_log`).

    An outage is the time in which an AMD APU's memory bandwidth is unknown after it had been known: a reading came
    late or failed, or the readings did not fit. The overview shows that state for as long as it lasts; this writes
    it down once. Two lines are appended per outage and none in between: one when it begins (the time, why, how long
    the host went without a reading, the last known bandwidth and its age, the GPU's load of that second), and one
    when the bandwidth is known again (how long that took) or when the probe that lost it has ended.

    Every value is one the overview already has; nothing is read for the log. The probe reports once per second and
    the times are this computer's, so they are exact to about a second. Without a file nothing is kept, and a file
    that cannot be written does not disturb the overview (`failed` counts the lines lost)."""

    WHY = {'gap': 'late reading', 'inconsistent': 'readings do not fit', 'no reading': 'no reading'}

    def __init__(self, host, path=None):
        self.host, self.path = host, path
        self.last = None            # (wall time, MB/s) of the last known read bandwidth
        self.lost = None            # wall time at which the open outage began
        self.failed = 0

    @staticmethod
    def stamp(wall):
        """Local time with its offset from UTC, to the second."""
        utc = datetime.datetime.fromtimestamp(wall, datetime.timezone.utc)
        return utc.astimezone().isoformat(timespec='seconds')

    def note(self, apu, gpu_util, wall):
        """One of the probe's one-second readings at `wall`. Returns the lines to append: none in almost every
        second, one when an outage begins or ends."""
        if not self.path or not apu:
            return []
        state, read = apu.get('state'), apu.get('read')
        if state == 'ok' and read is not None:
            lines = self.close('resumed', wall)
            self.last = (wall, read)
            return lines
        if state == 'zero point':
            # No idle second seen yet: a probe that has just started. What the one before knew does not carry over.
            lines = self.close('ended', wall, how='probe started anew')
            self.last = None
            return lines
        if self.lost is None and self.last is not None and state in self.WHY:
            self.lost = wall
            gap = apu.get('gap')
            why = 'failed reading' if state == 'gap' and gap is None else self.WHY[state]
            return [dict(event='lost', host=self.host, at=self.stamp(wall), why=why, gap_s=gap,
                         last_read_gbs=round(self.last[1] / 1000, 1), last_read_age_s=round(wall - self.last[0], 1),
                         gpu_util=gpu_util)]
        return []

    def close(self, event, wall, **more):
        """The closing line of the open outage, if there is one."""
        if self.lost is None:
            return []
        lost, self.lost = self.lost, None
        return [dict(event=event, host=self.host, at=self.stamp(wall), lost_at=self.stamp(lost),
                     after_s=round(wall - lost, 1), **more)]

    def write(self, lines):
        if not lines or not self.path:
            return
        try:
            with open(self.path, 'a', encoding='utf-8', newline='\n') as handle:
                handle.write(''.join(json.dumps(line, ensure_ascii=False) + '\n' for line in lines))
        except OSError:
            self.failed += len(lines)


class HybridHistory:
    """A run is identified by the gateway listening timestamp. Reconnects replay the same jobs."""
    def __init__(self):
        self.rows = {}
        self.caps = []
        self.unmatched = {}
        self.archive_missing = False
        self.reset()

    def reset(self):
        self.live = self.at = None

    def sample(self, packet, now):
        self.live, self.at = packet, now
        if not packet:
            return
        self.caps = packet['caps']
        if packet.get('retired'):
            self.merge(packet['retired'])
        if 'rows' in packet:
            self.merge(packet)

    def merge(self, packet):
        self.unmatched[packet['run']] = packet['unmatched']
        for row in packet['rows']:
            key = packet['run'], row['id']
            old = self.rows.get(key, {})
            updated = dict(row, run=packet['run'])
            # A reconnect may see only the tail of a rotated memory or engine log.
            if old.get('low') is not None:
                updated['low'] = min(old['low'], updated.get('low', old['low']))
            if old.get('memory', {}).get('seconds', 0) > row.get('memory', {}).get('seconds', 0):
                updated['memory'] = old['memory']
            if row['kind'] == 'glimmer' and 'engine' in old and 'engine' not in row:
                updated['engine'] = old['engine']
            self.rows[key] = updated
        ordered = sorted(self.rows.items(), key=lambda pair: -pair[1]['ended'])
        self.rows = dict(ordered[:256])
        self.rows.update([pair for pair in ordered if pair[1]['kind'] == 'glimmer'][:8])
        runs = {key[0] for key in self.rows}
        self.unmatched = {run: rows for run, rows in self.unmatched.items() if run in runs}

    def view(self, now, connected):
        live = self.live if connected and self.at is not None and now - self.at <= 3 else None
        loose = [row for run in sorted(self.unmatched, reverse=True) for row in self.unmatched[run]]
        return dict(passive=True, live=live, caps=self.caps, rows=list(self.rows.values()), unmatched=loose,
                    archive_missing=self.archive_missing)


class RemoteHost:
    """A host read through the probe: over SSH, or, with `local` in its config, started on this computer."""

    def __init__(self, config, source_factory, parse_metrics, discover=True, read_logs=True, origin=None,
                 include_ollama=True, include_gpu=True, include_cpu_sensors=True):
        if config.get('hybrid'):
            # Do not probe client tunnels or send any endpoint configuration to this host.
            config = dict(config, endpoints=[])
            discover = False
        self.config = config
        self.local = bool(config.get('local'))
        self.origin = origin or socket.gethostname()     # the computer InferDeck runs on, where client URLs are checked
        self.clients = {e['name']: None for e in config['endpoints'] if e.get('client_url')}
        self.make_endpoint = lambda e: RemoteEndpoint(e, source_factory, parse_metrics)
        self.endpoints = {e['name']: self.make_endpoint(e) for e in config['endpoints']}
        self.retired = {}           # compact, bounded results only, never a live source or slot
        self.hybrid = HybridHistory() if config.get('hybrid') else None
        self.discover = discover
        self.read_logs = read_logs
        self.include_ollama = include_ollama
        self.include_gpu = include_gpu
        self.include_cpu_sensors = include_cpu_sensors
        self.local_ports = self.on_listeners = None
        self.discovery_available = None
        self.bindings = None
        self.unknown = []
        self.listening = None
        self.shown = {}             # group -> names of the endpoints shown last
        self.profiles, self.profiles_at = None, None     # the profile switcher's state as the probe read it
        self.last_profile = {}      # endpoint -> the profile chosen when the switcher's state was last known
        self.lock = threading.Lock()
        self.state = 'starting' if self.local else 'connecting'
        self.at, self.hardware, self.process = None, {}, None
        # CPU and GPU load and storage, once per second from the probe (the full hardware sample comes every three
        # seconds); `storage_seen` keeps the storage rows in place once a host has reported them.
        self.second, self.second_at, self.storage_last, self.storage_seen = None, None, None, False
        self.apu_seen = False       # the probe reads an AMD APU's bandwidth and limits: their rows stay
        self.outages = DramOutages(config['name'], config.get('dram_log'))

    def remember(self, key, rows):
        for row in rows:
            if row.get('end') is None or row.get('status') in ('lost', 'unseen'):
                continue
            identity = row.get('identity') or (key, row.get('slot'), row.get('task'), row['end'])
            self.retired.setdefault(identity, dict(row, port=key[0]))
        self.retired = dict(sorted(self.retired.items(), key=lambda p: p[1]['end'], reverse=True)[:RECENT_KEEP])

    def ingest(self, topic, data, now):
        outage = []
        # The callback takes the monitor lock. Never call it while holding the host lock.
        if topic == '!discovery' and self.on_listeners is not None:
            self.on_listeners(now, data)
        with self.lock:
            self.state = 'connected'
            if topic is None:
                self.at, self.hardware = now, data
            elif topic == '!profiles':
                self.profiles, self.profiles_at = data, now
            elif topic == '!history' and self.hybrid:
                self.hybrid.archive_missing = data is None
                if data:
                    self.hybrid.merge(data)
            elif topic == '!journal':
                key = data['endpoint']
                if isinstance(key, list):
                    key = tuple(key)
                endpoint = self.endpoints.get(key)
                if endpoint is not None and not endpoint.gone:
                    endpoint.completed(data['journal'], data['instance'], now)
                    if data.get('engine') == 'crucible':
                        endpoint.retire_turns(data['journal'], data.get('pid'))
                elif isinstance(key, tuple):
                    # The discovery message may have replaced this worker before its EOF.
                    for record in data['journal']:
                        identity = (data['instance'], record['request'], record['completed'])
                        self.remember(key, [dict(journal_row(record, now), identity=identity)])
            elif topic == '!second':
                self.second, self.second_at = data, now
                if self.hybrid:
                    self.hybrid.sample(data.get('trace'), now)
                if data.get('storage') is not None:
                    self.storage_last, self.storage_seen = data['storage'], True
                self.apu_seen = self.apu_seen or data.get('apu') is not None
                outage = self.outages.note(data.get('apu'), (data.get('gpu_util') or [None])[0], time.time())
            elif topic == '!discovery':
                self.discovery_available = data['available']
                self.unknown = data.get('unknown', []) if data['available'] else []
                self.listening = data.get('listening') if data['available'] else None
                if self.discovery_available:
                    current = {tuple(key): config for key, config in data['listeners']}
                    self.bindings = dict(data['bindings']) if 'bindings' in data else None
                    for key, endpoint in self.endpoints.items():
                        if isinstance(key, tuple):
                            if key not in current and not endpoint.gone:
                                self.remember(key, endpoint.view(now, False)['history'])
                                endpoint.valid = False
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
                if key in self.endpoints and not self.endpoints[key].gone:
                    self.endpoints[key].ingest(now, data)
        self.outages.write(outage)          # outside the lock: at most two lines per outage

    def view(self, now):
        with self.lock:
            age = None if self.at is None else max(0, now - self.at)
            connected = self.state == 'connected'
            second = (self.second if connected and self.second_at is not None
                      and now - self.second_at <= STALE_SECONDS else None)
            # A remote host's readings are taken on that host: the label says so, because they tell nothing about
            # whether a client here reaches it (that is the client line under an endpoint).
            state = '' if self.local and connected else 'SSH connected' if connected else self.state
            views = self.endpoint_views(now, connected, connected and self.profiles_at is not None
                                        and now - self.profiles_at <= STALE_SECONDS)
            visible = {r.get('identity') for v in views if not v['gone'] for r in v['history']}
            hardware = self.hardware if connected and age is not None and age <= STALE_SECONDS else {}
            if hardware.get('gpu_processes') and self.discovery_available:
                # Hardware can precede discovery by one heartbeat. Join the current listener
                # snapshot by exact PID, without editing a sample retained by another frame.
                ports = collections.defaultdict(list)
                if self.bindings is not None:
                    for port, pid in self.bindings.items():
                        ports[pid].append(port)
                else:
                    for key, ep in self.endpoints.items():
                        if isinstance(key, tuple) and not ep.gone:
                            ports[key[3]].append(key[0])
                        elif not isinstance(key, tuple) and ep.valid and ep.data.get('owner_pid'):
                            ports[ep.data['owner_pid']].append(ep.config['port'])
                hardware = dict(hardware, gpu_processes=[
                    dict(row, ports=sorted(ports[row['pid']])) for row in hardware['gpu_processes']])
            return dict(name=self.config['name'], platform='Linux', age=age, state=state,
                        retired=[row for key, row in self.retired.items() if key not in visible],
                        hybrid=self.hybrid.view(now, connected) if self.hybrid else None,
                        discovery_available=self.discovery_available if connected else None,
                        unknown=self.unknown if connected else [],
                        unified_memory=self.config.get('unified_memory', False),
                        led_ports=self.config.get('led_ports'),
                        hardware=hardware,
                        second=second, storage=(second or {}).get('storage'),
                        second_age=None if second is None else now - self.second_at,
                        apu_seen=self.apu_seen, dram_ceiling=self.config.get('dram_ceiling'),
                        storage_seen=self.storage_seen, storage_last=self.storage_last,     # labels while stale
                        endpoints=views)

    def endpoint_views(self, now, connected, profiles_fresh=False):
        units = (self.profiles or {}).get('units') or {} if profiles_fresh else {}
        target = self.profiles.get('target') if profiles_fresh and self.profiles.get('switching') else None
        views = []
        for key, endpoint in self.endpoints.items():
            view = endpoint.view(now, connected)
            # The chosen profile is the switcher's (its systemd unit runs), shown beside the engine's observed state.
            states = {name: units.get(unit) for name, unit in view['profiles'].items()}
            view.update(discovered=isinstance(key, tuple), standby=False, alternatives=[], switching=None, no_profile=False,
                        profile=next((n for n, s in states.items() if s in ('active', 'activating', 'reloading')), None),
                        profile_states=states, client=None)
            # While the switcher's state is unknown (disconnected, stale) the title keeps the profile last seen.
            if profiles_fresh:
                self.last_profile[key] = view['profile']
            view['profile_last'] = None if profiles_fresh else self.last_profile.get(key)
            if key in self.clients:
                url = endpoint.config['client_url']
                result = self.clients[key]
                view['client'] = dict(origin=self.origin, target=client_target(url),
                                      age=None if result is None else max(0, now - result['at']),
                                      **(result or dict(ok=None, code=None, ms=None, text=None)))
            if (connected and self.config.get('follow_listeners') and self.listening is not None
                    and not view['discovered'] and view['state'] == 'API unreachable'):
                if view['port'] not in self.listening:
                    view.update(state='offline', client=None)
                else:
                    view.update(state='listening · no telemetry')
            if view['discovered'] and view['state'] == 'API unreachable':
                view['state'] = 'listening · no telemetry'
            views.append(view)
        groups = {}
        for view in views:
            if view['group'] and not view['discovered']:
                groups.setdefault(view['group'], []).append(view)
        for group, members in groups.items():
            # Profiles that cannot run at the same time (one engine replaces the other) share one place. The one that
            # answers is shown with its slots and LEDs; the others are one standby line. While none answers (a switch
            # in progress, the host unreachable), the one shown last keeps its place.
            # The switcher's choice decides when it is known; an engine that answers is shown in any case. During a
            # switch the endpoint shown before keeps its place and height and says where the switch goes.
            chosen = [v['name'] for v in members if v['profile'] or v['state'] not in DOWN_STATES]
            switching = target and any(target in v['profiles'] for v in members)
            if chosen and not switching:
                self.shown[group] = chosen
            # Every unit read and none runs, nothing answers and no switch is under way: no profile is chosen (an engine
            # stopped on purpose, e.g. for a test server). The group is then not shown at all, unless a unit failed.
            known = any(s is not None for v in members for s in v['profile_states'].values())
            idle = known and not chosen and not switching
            kept = [n for n in self.shown.get(group, []) if any(v['name'] == n for v in members)]
            shown = kept or chosen or [members[0]['name']]
            for view in members:
                view['standby'] = idle or view['name'] not in shown
            # Profiles at rest are not named on the live screen; one whose unit is in another state (failed, stopping)
            # is, because only then does the switcher's state tell something.
            alternatives = []
            for v in members:
                if v['standby']:
                    alternatives += [f"{v['name']} :{v['port']} ({n} {s})" for n, s in v['profile_states'].items()
                                     if s not in (None, 'inactive')]
            if idle:
                if alternatives:
                    members[0].update(standby=False, no_profile=True, alternatives=alternatives)
                continue
            last = [v for v in members if not v['standby']][-1]
            last['alternatives'] = alternatives
            if switching:
                last['switching'] = target
        if self.config.get('follow_listeners') and any(
                v['state'] not in DOWN_STATES and not (v['embedding'] or v['cpu_helper'] or v['standby']) for v in views):
            for v in views:
                if v['state'] == 'offline' and not v['no_profile']:
                    v['standby'] = True
        return views

    def watch_clients(self, stop, check=check_client):
        """Checks each client URL from this computer, independent of the probe: the probe can be connected while a
        client here cannot reach the API (a missing tunnel), and the other way round."""
        configs = {e['name']: e for e in self.config['endpoints'] if e['name'] in self.clients}
        while not stop.is_set():
            for name, config in configs.items():
                result = check(config['client_url'], config['adapter'])
                with self.lock:
                    self.clients[name] = dict(result, at=time.monotonic())
            if stop.wait(CLIENT_INTERVAL):
                break

    def run(self, stop):
        if self.clients:
            threading.Thread(target=self.watch_clients, args=(stop,), name='clients ' + self.config['name'],
                             daemon=True).start()
        config = base64.b64encode(json.dumps(self.probe_options()).encode()).decode()
        command = self.command(config)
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
                        end_probe(process, self.local)
                        process.wait()
            except (OSError, ValueError, KeyError, TypeError):
                pass
            finally:
                with self.lock:
                    self.process = None
                    self.state = 'probe stopped' if self.local else 'SSH disconnected'
                    self.hardware = {}
                    self.profiles_at = self.second_at = None
                    self.listening = self.discovery_available = None
                    self.unknown = []
                    if self.hybrid:
                        self.hybrid.reset()
                    for endpoint in self.endpoints.values():
                        endpoint.valid = False
                    # The probe that lost the DRAM reading is gone: its outage ends here, without a resumption.
                    outage = self.outages.close('ended', time.time(),
                                                how='InferDeck closed' if stop.is_set() else 'probe ended')
                    self.outages.last = None
                self.outages.write(outage)
            if stop.wait(5):
                break

    def probe_options(self):
        """What the probe on the host is told. The client URL is this computer's business; the host never sees it."""
        endpoints = [dict({k: v for k, v in e.items() if k != 'client_url'},
                          engine_log=self.read_logs and e.get('engine_log', False)) for e in self.config['endpoints']]
        return dict(endpoints=endpoints, discover=self.discover, local_ports=self.local_ports,
                    discovery_keys=self.config.get('discovery_keys') if self.discover else None,
                    include_ollama=self.include_ollama, include_gpu=self.include_gpu,
                    include_cpu_sensors=self.include_cpu_sensors, journal_logs=self.read_logs,
                    hybrid=self.config.get('hybrid'), hybrid_logs=self.read_logs,
                    hybrid_history=self.config.get('hybrid_history') if self.read_logs else None,
                    discover_engine_logs=self.read_logs and self.config.get('discover_engine_logs', False),
                    profile_lock=self.config.get('profile_lock'), profile_log=self.config.get('profile_log'))

    def command(self, config):
        """The probe's command line: the same interpreter flags and stdin feed here and over SSH."""
        if self.local:
            return [sys.executable, '-I', '-B', '-u', '-', config]
        return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                '-o', 'ConnectTimeout=4', '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=2',
                self.config['ssh'], 'python3', '-I', '-B', '-u', '-', config]

    def close(self):
        with self.lock:
            if self.process is not None:
                end_probe(self.process, self.local)
