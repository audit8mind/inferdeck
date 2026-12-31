#!/usr/bin/env python3
"""InferDeck: a compact terminal monitor for local LLM inference on Linux and Windows.

Shows what a local llama.cpp server is doing (phase, prompt cache reuse, prefill and decode speed,
context use, recent requests), next to NVIDIA GPU telemetry (NVML), WDDM dedicated and shared GPU
memory, and Windows RAM, commit and per-process memory. Ollama models are listed too.

Telemetry and display are separated: each source has its own cadence, the screen is redrawn at
4 FPS and only changed lines are written. Standard library only. Press q to quit, ? for help.
"""
import argparse
import collections
import ctypes
import datetime
import http.client
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import threading
import time
import urllib.parse
from ctypes import byref, c_double, c_int, c_longlong, c_size_t, c_uint, c_ulong, c_ulonglong, c_ushort, c_void_p, c_wchar_p, sizeof

VERSION = '0.9.0'
WINDOWS = sys.platform == 'win32'
LINUX = sys.platform.startswith('linux')
if WINDOWS:
    from ctypes import wintypes
GIB = 1024**3
MIB = 1024**2
SERIES = 160                     # one sample per second per graph; the widest graph uses 40
CPUS = os.cpu_count() or 1


# ---------------------------------------------------------------- formatting

def tok(value):
    """Token counts with Swiss thousands separators: 45'709."""
    if value is None:
        return '—'
    return f'{int(value):,}'.replace(',', "'")


def gib(value, digits=1):
    return '—' if value is None else f'{value/GIB:.{digits}f}'


def duration(seconds, approx=False):
    if seconds is None:
        return '—'
    seconds = max(0.0, seconds)
    prefix = '~' if approx else ''
    if seconds < 10:
        return f'{prefix}{seconds:.1f} s'
    if seconds < 60:
        return f'{prefix}{seconds:.0f} s'
    seconds = int(seconds)
    if seconds < 3600:
        return f'{prefix}{seconds//60}:{seconds % 60:02d}'
    return f'{prefix}{seconds//3600}:{seconds % 3600//60:02d}:{seconds % 60:02d}'


def rate_text(value):
    if value is None:
        return '—'
    return f'{value:.1f}' if value < 999.95 else f'{value:.0f}'      # 999.96 reads 1000, not 1000.0


def reuse_percent(cached, total, digits=1):
    """Reserve the two extremes for exact counts. Keep the result within six columns."""
    if cached is None or not total or not 0 <= cached <= total:
        return None
    value = 100.0 * cached / total
    text = f'{value:.{digits}f}%'
    if 0 < cached < total:
        if text == f'{100:.{digits}f}%':
            precise = f'{value:.2f}%'
            return precise if precise != '100.00%' else '>99.9%'
        if text == f'{0:.{digits}f}%':
            return '<0.1%' if value < 0.1 else f'{value:.1f}%'
    return text


def clock(wall):
    try:
        return '—' if wall is None else datetime.datetime.fromtimestamp(wall).strftime('%H:%M:%S')
    except (OSError, OverflowError, ValueError):
        return '—'


def completion_clock(row, offset):
    if 'end_wall' in row:
        return clock(row['end_wall'])
    return clock(row['end'] + offset) if row.get('end') is not None else '—'


def as_int(value):
    """An integer field from JSON, or None when it is missing, null, boolean or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value)


def parse_prometheus(text):
    """{metric name: value} for the samples of a Prometheus text page; labelled series are summed."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        match = re.match(r'^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfINFNa]+)', line)
        if not match:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        values[match.group(1)] = values.get(match.group(1), 0.0)+value
    return values


# ---------------------------------------------------------------- rate estimation

class StepRate:
    """Throughput of a token counter that advances continuously (decode) or in blocks (prompt batches).

    A point is recorded only when the counter changes. The estimate spans the changes of the last
    `window` seconds and at least one complete step, so a counter that jumps by 256 every 3.3 s
    reads 78 tok/s instead of alternating between 0 and 512 tok/s at a 0.5 s poll interval. When
    the counter waits clearly longer than its recent step interval, the estimate becomes the
    average up to now: a stall pulls the number down instead of freezing the last value.
    """

    def __init__(self, window=4.0, min_steps=1, reach=15.0, horizon=30.0):
        self.window, self.min_steps, self.reach, self.horizon = window, min_steps, reach, horizon
        self.points = collections.deque()
        self.last = None

    def reset(self):
        self.points.clear()
        self.last = None

    def add(self, now, count):
        if count is None:
            return
        if self.last is not None and count < self.last:
            self.reset()                                    # counter restarted: never a negative rate
        if self.last is None or count != self.last:
            self.points.append((now, count))
            self.last = count
        while len(self.points) > 2 and self.points[1][0] < now-self.horizon:
            self.points.popleft()

    def rate(self, now):
        if len(self.points) < 2:
            return None
        t_last, c_last = self.points[-1]
        start, steps = len(self.points)-2, 1
        while start > 0:
            earlier = self.points[start-1][0]
            if earlier < t_last-self.reach or (earlier < t_last-self.window and steps >= self.min_steps):
                break
            start, steps = start-1, steps+1
        t_first, c_first = self.points[start]
        span = t_last-t_first
        if span <= 0:
            return None
        step = span/(len(self.points)-1-start)
        if now-t_last > max(1.5*step, 1.0):
            return (c_last-c_first)/(now-t_first)
        return (c_last-c_first)/span

    def waiting(self, now):
        """Seconds since the counter last moved (None before the first point)."""
        return None if not self.points else now-self.points[-1][0]


# ---------------------------------------------------------------- llama.cpp server log (optional)

LOG_LINE = re.compile(rb'^(?:(\d+)\.(\d\d)\.(\d\d\d)\.(\d\d\d) )?(?:([A-Z]) )?slot +[^:\n]+: id +(\d+) \| task (\d+) \| ([^\n]*)',
                      re.M)
LOG_ANSI = re.compile(rb'\x1b\[[0-9;]*m')
LOG_PATTERNS = dict(
    new=re.compile(rb'new prompt, n_ctx_slot = (\d+), n_keep = (\d+), task\.n_tokens = (\d+)'),
    cached=re.compile(rb'cached n_tokens = (\d+)'),
    progress=re.compile(rb'prompt processing, n_tokens = +(\d+), progress = ([\d.]+), t = +([\d.]+) s'),
    prompt_time=re.compile(rb'prompt eval time = +([\d.]+) ms / +(\d+) tokens'),
    eval_time=re.compile(rb'^ *eval time = +([\d.]+) ms / +(\d+) tokens'),
    release=re.compile(rb'stop processing: n_tokens = (\d+), truncated = (\d+)'))


class PolyPressureLog:
    """Count new PolyStrata RAM notices. Older builds can repeat the same release.
    The byte counts are claims by the engine, never an estimate of free Windows RAM."""
    notice = re.compile(rb'^strata-poly: host RAM pressure \(avail=\d+ MiB < soft_floor=\d+ MiB\): '
                        rb'released (\d{1,9}) MiB of engine host buffers\s*$')

    def __init__(self, path):
        self.path = path
        self.offset = self.identity = None
        self.partial = b''
        self.count = 0

    def read(self):
        """Ignore pre-existing bytes. Keep at most one partial line, never a whole log."""
        try:
            if not os.path.isfile(self.path) or os.path.islink(self.path):
                return None
            with open(self.path, 'rb') as stream:
                stat = os.fstat(stream.fileno())
                identity = stat.st_dev, stat.st_ino
                if self.offset is None:
                    self.offset, self.identity = stat.st_size, identity
                    return None
                if stat.st_size < self.offset or identity != self.identity:
                    self.offset, self.identity, self.partial = 0, identity, b''
                stream.seek(self.offset)
                chunk = stream.read(128 * 1024)
                self.offset = stream.tell()
        except OSError:
            return None
        lines = (self.partial + chunk).split(b'\n')
        self.partial = lines.pop()[:256]
        last = None
        for line in lines:
            match = self.notice.fullmatch(line)
            if match:
                self.count += 1
                last = int(match[1])
        return (self.count, last) if last is not None else None


def poly_run_log(argv):
    """The standard Windows launcher puts strata.log next to config.json. Never open the config."""
    for i, arg in enumerate(argv or []):
        if arg == '--config' and i+1 < len(argv):
            path = os.path.normpath(argv[i+1])
            if (os.path.isabs(path) and os.path.basename(path).lower() == 'config.json'
                    and (not WINDOWS or re.match(r'^[A-Za-z]:\\', path))):
                return os.path.join(os.path.dirname(path), 'strata.log')
    return None


class LlamaLog:
    """Incremental reader of a llama-server log file for per-request facts /slots does not expose.

    The original input length of a request (task.n_tokens) is only logged, so during prefill this is
    the one source for real progress. Only appended bytes are read. At attach time the reader steps
    back in 4 MiB blocks until it has seen WANT finished requests (at most BACKFILL_MAX), so a verbose
    log is never scanned in full. Matching is by task id; nothing is invented when a line is missing.
    """

    STEP = 1*MIB
    BACKFILL_MAX = 64*MIB
    WANT = 12
    CHUNK = 2*MIB                        # small reads keep the transient allocations (and private bytes) low
    KEEP = 64

    def __init__(self, path, base_time=None):
        self.path = path
        self.pos = None
        self.partial = b''
        self.tasks = collections.OrderedDict()
        self.base = base_time            # monotonic time of log offset 0 (process start until live lines refine it)
        self.base_live = False
        self.shared_pool = None
        self.context_total = None
        self.state = 'attaching'
        self.error = None
        self.bytes_read = 0
        self.lines = 0                   # slot lines seen; with no request recognised the format is unknown
        self.catch_up = None             # file size at attach time: bytes before it are history

    def _start_offset(self, handle, size):
        start, found = size, 0
        while start > 0 and size-start < self.BACKFILL_MAX and found < self.WANT:
            start = max(0, start-self.STEP)
            handle.seek(start)
            found += handle.read(min(self.STEP, size-start)).count(b'stop processing: n_tokens')
        return start

    def read(self):
        """(new bytes, is_history) since the last call, or None. File access only; parsing is separate."""
        try:
            size = os.stat(self.path).st_size
        except OSError as error:
            self.state, self.error = 'missing', str(error)
            return None
        try:
            with open(self.path, 'rb') as handle:
                if self.pos is None or size < self.pos:          # attach, or the file was truncated/replaced
                    self.pos = self._start_offset(handle, size) if self.pos is None else 0
                    self.catch_up, self.partial, skip = size, b'', self.pos > 0
                else:
                    skip = False
                if size <= self.pos:
                    self.state = 'ok'
                    return None
                handle.seek(self.pos)
                data = handle.read(min(size-self.pos, self.CHUNK))
        except OSError as error:
            self.state, self.error = 'unreadable', str(error)
            return None
        self.pos += len(data)
        self.bytes_read += len(data)
        self.state = 'ok'
        history = self.catch_up is not None and self.pos <= self.catch_up
        if skip:
            cut = data.find(b'\n')
            data = data[cut+1:] if cut >= 0 else b''
        return data, history

    def parse(self, data, now, live):
        """Parse complete lines; an incomplete last line waits for the next call. No large copies."""
        self.state = 'ok'
        start = 0
        if self.partial:
            first = data.find(b'\n')
            if first < 0:
                self.partial = (self.partial+data)[-65536:]
                return
            self._parse_block(self.partial+data[:first+1], 0, first+1+len(self.partial), now, live)
            start = first+1
        cut = data.rfind(b'\n')
        self.partial = data[cut+1:] if cut+1 < len(data) else b''
        if len(self.partial) > 65536:
            self.partial = b''
        if cut >= start:
            self._parse_block(data, start, cut+1, now, live)

    def _parse_block(self, data, start, end, now, live):
        for match in re.finditer(rb'llama_context: (n_ctx|kv_unified)\s+= (\d+|true|false)\b', data[start:end]):
            key, value = match.groups()
            if key == b'n_ctx' and value.isdigit():
                self.context_total, self.shared_pool = int(value), None
            elif key == b'kv_unified':
                self.shared_pool = self.context_total if value == b'true' else None
        if b'\x1b' in data[start:end]:
            data, start, end = LOG_ANSI.sub(b'', data[start:end]), 0, None
        newest = None
        for match in (LOG_LINE.finditer(data, start, end) if end is not None else LOG_LINE.finditer(data)):
            level_name = match.group(5)
            if level_name not in (None, b'I'):
                continue
            offset = None
            if match.group(1) is not None:
                minutes, seconds, millis, micros = (int(g) for g in match.group(1, 2, 3, 4))
                offset = minutes*60+seconds+millis/1e3+micros/1e6
                newest = offset
            self._message(int(match.group(6)), int(match.group(7)), match.group(8).rstrip(b'\r'), offset)
        if live and newest is not None:
            base = now-newest                    # a line is written before it is read: never too early
            self.base = base if not self.base_live or self.base is None else min(self.base, base)
            self.base_live = True

    def _record(self, task):
        record = self.tasks.get(task)
        if record is None:
            record = self.tasks[task] = dict(task=task)
            while len(self.tasks) > self.KEEP:
                self.tasks.popitem(last=False)
        return record

    def _message(self, slot, task, message, offset):
        patterns = LOG_PATTERNS
        self.lines += 1
        if message.startswith(b'processing task'):
            # First line of a request in every build seen so far. Builds from b12651 on no longer log
            # 'new prompt … task.n_tokens', so the record must not depend on that line.
            if task in self.tasks and self.tasks[task].get('done'):
                del self.tasks[task]                     # task ids start again after a server restart
            self._record(task).update(slot=slot, start=offset, assigned=offset)
            return
        if message.startswith(b'new prompt'):
            match = patterns['new'].search(message)
            if match:
                if task in self.tasks and self.tasks[task].get('done'):
                    del self.tasks[task]
                record = self._record(task)
                record.update(slot=slot, n_ctx=int(match.group(1)), input=int(match.group(3)))
                record.setdefault('start', offset)
            return
        record = self.tasks.get(task)
        if record is None and message.lstrip().startswith((b'prompt eval time', b'eval time')):
            record = self._record(task)
            record['slot'] = slot
        if record is None:
            return
        if message.startswith(b'cached n_tokens'):
            match = patterns['cached'].search(message)
            if match and 'cached' not in record:
                record['cached'] = int(match.group(1))
        elif message.startswith(b'prompt processing'):
            match = patterns['progress'].search(message)
            if match:
                record.update(progress_new=int(match.group(1)), progress_t=float(match.group(3)), progress_at=offset)
                # (new tokens done, fraction of the whole input incl. cache, two decimals): bounds the input length
                points = record.setdefault('progress_points', [])
                points.append((int(match.group(1)), float(match.group(2))))
                del points[:-48]
        elif message.startswith(b'init sampler'):
            record['prefill_end'] = offset
        elif message.startswith(b'prompt eval time'):
            match = patterns['prompt_time'].search(message)
            if match:
                record.update(prompt_ms=float(match.group(1)), prompt_new=int(match.group(2)))
                rate = re.search(rb'([\d.]+) tokens per second\)', message)
                if rate:
                    record['prompt_rate'] = float(rate[1])
        elif b'eval time' in message[:24]:
            match = patterns['eval_time'].search(message)
            if match:
                record.update(eval_ms=float(match.group(1)), eval_tokens=int(match.group(2)))
                rate = re.search(rb'([\d.]+) tokens per second\)', message)
                if rate:
                    record['eval_rate'] = float(rate[1])
        elif message.startswith(b'stop processing'):
            match = patterns['release'].search(message)
            if match:
                record.update(ctx_end=int(match.group(1)), truncated=match.group(2) != b'0', end=offset, done=True)
                if 'input' not in record and record.get('eval_tokens') is not None:
                    # Without 'new prompt': the slot keeps input + output - 1 tokens (the last sampled one is not kept).
                    # Used only for requests the poller never saw; marked as derived there.
                    record['input_derived'] = record['ctx_end']-record['eval_tokens']+1

    def to_mono(self, offset):
        return None if offset is None or self.base is None else self.base+offset


def input_bounds(cached, points):
    """(low, high) for a request's input length from logged prefill progress, or None.

    Each point is (new tokens processed, fraction of the whole input incl. the cached prefix); the
    server prints the fraction with two decimals, so every line bounds the total and the bounds
    tighten as lines arrive.
    """
    if cached is None or not points:
        return None
    low, high = max(cached+done for done, _ in points), math.inf
    for done, fraction in points:
        low = max(low, (cached+done)/(fraction+0.005))
        if fraction > 0.005:
            high = min(high, (cached+done)/(fraction-0.005))
    if high is math.inf or low > high:
        return None
    return math.ceil(low), math.floor(high)


# ---------------------------------------------------------------- llama.cpp slot tracking

def basalt_number(value):
    """Seconds, rates and timestamps in Basalt's JSON. A missing reading is not zero."""
    if type(value) in (float, int) and 0 <= value < math.inf:
        return value
    return None


def slot_values(raw):
    """Typed view of one /slots entry; missing or malformed fields stay None (never 0)."""
    if not isinstance(raw, dict):
        return None
    head = raw.get('next_token')
    head = head[0] if isinstance(head, list) and head and isinstance(head[0], dict) else {}
    params = raw.get('params') if isinstance(raw.get('params'), dict) else {}
    processing = raw.get('is_processing')
    # A released slot may discard its request ID. This is not a server counter reset.
    task = as_int(raw.get('id_task'))
    released = processing is False and raw.get('id_task') == -1
    return dict(id=raw.get('id'), task=task if task is not None and task >= 0 else None,
                released=released, n_ctx=as_int(raw.get('n_ctx')),
                processing=processing if isinstance(processing, bool) else None,
                occupancy=as_int(raw.get('n_prompt_tokens')),               # prompt.tokens.size(): includes generated
                processed=as_int(raw.get('n_prompt_tokens_processed')),     # new prompt tokens of this task
                cached=as_int(raw.get('n_prompt_tokens_cache')),            # prompt tokens reused from the slot cache
                decoded=as_int(head.get('n_decoded')), remain=as_int(head.get('n_remain')),
                n_predict=as_int(params.get('n_predict', params.get('max_tokens'))))


def gufo_context(values):
    """Gufo reports the full prompt from admission onwards, not the number of occupied KV cells."""
    if not values['processing']:
        return
    prompt = values['occupancy']
    cached, fresh, decoded = values['cached'], values['processed'], values['decoded']
    used = None
    if prompt is not None and prompt >= 0:
        values['input'] = prompt
        if decoded is not None and decoded > 0:
            used = prompt + decoded
        elif decoded == 0 and cached is not None and fresh is not None and min(cached, fresh) >= 0:
            if cached + fresh <= prompt:
                used = cached + fresh
    limit = values['n_ctx']
    values['occupancy'] = used if limit is None or used is None or used <= limit else None


class SlotTracker:
    """Phase, timing and live rates of one slot across polls; finished requests become history rows.

    llama.cpp semantics, verified on build b12588 against its source and a live capture:
    n_prompt_tokens is the slot's token count (cached prefix + processed prompt + the prompt batch
    in flight + generated tokens), not the request length. n_prompt_tokens_cache and
    n_prompt_tokens_processed split the input once prefill is done; during prefill the full input
    length is not exposed. When a request ends, the slot reports zeros for processed, cached and
    decoded but keeps n_prompt_tokens (prompt + output kept in the cache), so the final counts are
    taken from the last busy sample and from that occupancy.
    """

    MIN_POLLED_SPAN = 2.0            # seconds a polled prefill must last before a rate is derived from it

    def __init__(self, slot_id):
        self.id = slot_id
        self.values = None           # last sample
        self.busy_values = None      # last sample of the running task
        self.task = None
        self.done = True
        self.since = None            # first observation of the running task
        self.start_seen = False      # first observed before any prompt batch had completed
        self.phase = None
        self.phase_since = None
        self.progress_at = self.observed_at = None
        self.first_decode = None     # (time, count) of the first observation with output
        self.last_decode = None      # (time, count) of the latest change of the output counter
        self.prefill_end = None
        self.prefill = StepRate(window=5.0, min_steps=2)
        self.decode = StepRate(window=4.0)

    @staticmethod
    def phase_of(values):
        if values is None or values['processing'] is None:
            return 'unknown'
        if values['processing'] is False:
            return 'idle'
        if values.get('phase'):
            return values['phase']               # stated by the engine (see SlotAdapter)
        if values['decoded'] is None:
            return 'busy'
        return 'decode' if values['decoded'] > 0 else 'prefill'

    def update(self, now, values):
        """Apply one sample; returns the history rows of requests that ended (possibly none)."""
        finished = []
        task = values['task']
        phase = self.phase_of(values)
        running = phase in ('prefill', 'decode', 'busy')
        previous = self.values or {}
        if not running:
            self.progress_at = None
        elif (self.progress_at is None or previous.get('task') != task or
              any(values.get(k) != previous.get(k) for k in ('processed', 'decoded'))):
            self.progress_at = now
        self.observed_at = now
        if task != self.task and (task is not None or values.get('released')):
            if self.task is not None and not self.done and self.busy_values:
                # A successor or a released slot can replace a task without its final counters.
                finished.append(self._row(now, self.busy_values, None, None, end_seen=False))
            first = self.task is None
            self.task, self.done = task, not running
            self.prefill.reset()
            self.decode.reset()
            self.first_decode = self.last_decode = self.prefill_end = self.busy_values = None
            self.since = now if running else None
            if running:
                self.start_seen = bool(values.get('fresh')) or (
                    (values['processed'] or 0) == 0 and (values['decoded'] or 0) == 0)
            elif phase == 'idle' and not first and task is not None:
                finished.append(self._row(now, None, values, 'unseen'))     # began and ended between two polls
        if task == self.task and running and not self.done:
            self.busy_values = values
            if phase == 'prefill':
                self.prefill.add(now, values['processed'])
                if self.decode.last is not None:
                    self.decode.reset()                # a zero counter can restart below the polling interval
            if values['decoded']:
                if self.first_decode is None:
                    self.first_decode = (now, values['decoded'])
                    self.prefill_end = now
                if self.last_decode is None or values['decoded'] != self.last_decode[1]:
                    self.last_decode = (now, values['decoded'])
                self.decode.add(now, values['decoded'])
        if task == self.task and phase == 'idle' and not self.done:
            finished.append(self._row(now, self.busy_values, values, None))
            self.done = True
        if phase != self.phase or task != (self.values or {}).get('task'):
            self.phase, self.phase_since = phase, now
        self.values = values
        return finished

    def _row(self, now, busy, idle, status, end_seen=True):
        """History row from the last busy sample and (if seen) the idle sample after the request.
        `end_seen` is False when the request's end fell between two polls: its figures are those of the last
        busy sample (lower bounds, marked ~), and a later row for the same task may replace it."""
        busy = busy or {}
        cached, processed, decoded = busy.get('cached'), busy.get('processed'), busy.get('decoded')
        input_total = None if cached is None or processed is None or busy.get('decoded') in (None, 0) else cached+processed
        if busy.get('gufo'):
            input_total = busy.get('input')
            if not end_seen:
                status = 'ended'    # A poll cannot distinguish success, cancellation or a length stop.
        ctx_end = (idle or {}).get('occupancy') if idle else None
        output = decoded
        if ctx_end is not None and input_total is not None:
            kept = ctx_end-input_total                    # tokens added to the context; the last sampled one is not kept
            output = kept if output is None else max(output, kept)
        task = busy.get('task') if busy else (idle or {}).get('task')
        row = dict(task=task, slot=self.id, end=now, source='slots', input=input_total, cached=cached, new=processed,
                   output=output, ctx_end=ctx_end, n_predict=busy.get('n_predict'), prefill_s=None, decode_s=None,
                   prefill_rate=None, decode_rate=None, prefill_exact=False, decode_exact=False, output_exact=False)
        if busy and self.since is not None and self.start_seen and self.prefill_end is not None:
            row['prefill_s'] = self.prefill_end-self.since
            if processed and row['prefill_s'] >= self.MIN_POLLED_SPAN:
                # Both ends are poll times: over a shorter span the quotient is noise (617 tokens "in 0.12 s" read
                # as 4 949 tok/s on a server that does about 1 000). Exact figures replace this where a server has them.
                row['prefill_rate'] = processed/row['prefill_s']
        if busy and self.first_decode and self.last_decode and self.last_decode[0] > self.first_decode[0]:
            span = self.last_decode[0]-self.first_decode[0]
            row['decode_rate'] = (self.last_decode[1]-self.first_decode[1])/span
            row['decode_s'] = output/row['decode_rate'] if output and row['decode_rate'] else None
        if status is None:
            limit = busy.get('n_predict')
            status = 'limit' if limit and limit > 0 and (busy.get('remain') == 0 or (output or 0) >= limit) else 'done'
        row['status'] = status
        if busy.get('basalt_start') is not None:
            row['basalt_start'] = busy['basalt_start']
        row['end_seen'] = end_seen
        row['observed_span'] = now-self.since if busy and self.since is not None else None
        return row


class SlotAdapter:
    """Requests for engines whose /slots has no task id (NInfer, Strata): the tracker needs one per request.

    A request starts when is_processing turns true, or when the slot's prompt size or cached prefix
    changes while it stays true (two requests back to back between two polls). The ids are local
    to InferDeck and only count the requests it has seen.

    NInfer 2026-11-25.3, verified against its source and a live capture: while a request runs,
    /slots holds the request's prompt length (n_prompt_tokens, constant, without the output) and
    its reused prefix (n_prompt_tokens_cache). Progress is only in the server-wide counters of
    GET /stats (computed_prefill_tokens, committed_decode_tokens), which belong to one request only
    while a single request runs; the scheduler block there names the phase. With several requests
    running the progress of one slot is not reported, and the slot shows as busy without numbers.

    Every request record holds the fields of both readings (`kind` says which one last updated it), so a
    poll read the other way never fails on a missing field. A busy slot that changes reading without
    going idle keeps its request id: a Strata server is read without its /metrics on the first poll after
    a reconnect and whenever /metrics fails, and those polls must not end or restart the request. When
    the engine named for the port changes, the per-slot records are dropped; the count goes on, so the
    ids stay unique in the source's history.
    """

    def __init__(self, count=0):
        self.requests = {}               # slot id -> state of the request last seen there
        self.count = count
        self.previous = None             # (prefill counter, decode counter) of the previous sample
        self.was_idle = {}
        self.engine = None               # engine of the previous apply()

    def _start(self, key, kind, **fields):
        self.count += 1
        record = dict(task=self.count, kind=kind, fresh=self.was_idle.get(key) is True,   # seen idle just before
                      signature=None, base=None, total=None, elapsed=None)
        record.update(fields)
        self.requests[key] = record
        return record

    def apply(self, parsed, stats=None, engine=None):
        if engine is not None and engine != self.engine:
            if self.engine is not None:  # another engine on the port: its slot records do not carry over
                self.requests, self.was_idle, self.previous = {}, {}, None
            self.engine = engine
        if engine == 'Basalt' and isinstance(stats, list):
            return self._apply_basalt(parsed, stats)
        if isinstance(stats, dict) and isinstance(stats.get('live'), dict):
            return self._apply_strata(parsed, stats['live'])
        if engine == 'Strata':
            return self._hold(parsed)
        counters = stats.get('counters') if isinstance(stats, dict) and isinstance(stats.get('counters'), dict) else {}
        scheduler = stats.get('scheduler') if isinstance(stats, dict) and isinstance(stats.get('scheduler'), dict) else {}
        current = (as_int(counters.get('computed_prefill_tokens')), as_int(counters.get('committed_decode_tokens')))
        active = [values for values in parsed if values['processing']]
        alone = len(active) == 1 and (as_int(scheduler.get('running')) or 1) <= 1 and None not in current
        for values in parsed:
            key = values['id']
            state = self.requests.get(key)
            if values['processing'] is None or values['task'] is not None:
                continue                             # nothing to adapt: malformed, or the engine has task ids
            if not values['processing']:
                self.was_idle[key] = True
                values['task'] = state['task'] if state else None
                continue
            signature = (values['occupancy'], values['cached'])
            base = self.previous if self.previous and None not in self.previous else current
            if state is None or self.was_idle.get(key, True):
                state = self._start(key, 'counters', signature=signature, base=base)
            elif state['kind'] != 'counters':
                state.update(kind='counters', signature=signature, base=current)   # same request, read from here
            elif state['signature'] != signature:
                state = self._start(key, 'counters', signature=signature, base=base)
            self.was_idle[key] = False
            total, cached = values['occupancy'], values['cached']
            values.update(task=state['task'], fresh=state['fresh'], input=total, processed=None, decoded=None, phase='busy')
            if not alone or total is None or cached is None:
                continue
            if None in state['base']:
                state['base'] = current                          # first seen before the counters were read: count from here
            new_total = max(0, total-cached)
            decoded = max(0, current[1]-state['base'][1])
            if as_int(scheduler.get('decode_ready')) or (decoded and not as_int(scheduler.get('prefilling'))):
                phase, processed = 'decode', new_total           # prefill is complete once decoding starts
            else:
                phase, processed = 'prefill', min(new_total, max(0, current[0]-state['base'][0]))
                decoded = 0
            values.update(phase=phase, processed=processed, decoded=decoded, occupancy=total+decoded)
        self.previous = current
        return parsed

    def _apply_basalt(self, parsed, slots):
        """Basalt 0.9 reports per-slot progress, including the reused prefix in prefill_done.
        A second request can replace the first without an idle sample, even at the same length."""
        for values, slot in zip(parsed, slots):
            key = values['id']
            request = self.requests.get(key)
            started = basalt_number(slot.get('started'))
            values['occupancy'] = as_int(slot.get('ctx_used'))
            if values['processing'] is not True:
                if values['processing'] is False:
                    self.was_idle[key] = True
                values['task'] = request['task'] if request else None
                continue
            if (not request or self.was_idle.get(key) or
                    (started is not None and request['signature'] not in (None, started))):
                request = self._start(key, 'basalt')
            if started is not None:
                request['signature'] = started
            self.was_idle[key] = False
            phase = {'prefill': 'prefill', 'decoding': 'decode'}.get(slot.get('state'), 'busy')
            total, reused = as_int(slot.get('prompt_tokens')), as_int(slot.get('reused'))
            done = as_int(slot.get('prefill_done'))
            processed = done-reused if None not in (done, reused) and done >= reused else None
            rate = basalt_number(slot.get('tok_s'))
            values.update(task=request['task'], fresh=request['fresh'], phase=phase, input=total,
                          processed=processed, cached=reused, decoded=as_int(slot.get('generated')),
                          n_predict=as_int(slot.get('max_tokens')), basalt_start=request['signature'],
                          basalt_rate=rate if rate and phase == 'decode' else None,
                          basalt_ttft=basalt_number(slot.get('ttft_s')))
        return parsed

    def _apply_strata(self, parsed, live):
        """Strata and PolyStrata (verified against PolyStrata v0.2.20-poly.5, serve/server.py metrics()): /slots
        has four fields, the running request is in the `live` block of GET /metrics. state is reading (prompt),
        generating, idle or unloaded; prompt_tokens is the request's prompt, reused the prefix taken from the
        cache, prompt_read/prompt_total the engine's PP progress line (read counts from position 0, so it
        includes the reused tokens), generated the tokens produced so far. One request at a time: with parallel
        slots `live` describes only the newest request, so the other slots stay without progress."""
        state = live.get('state')
        busy = state in ('reading', 'generating')
        for values in parsed:
            key = values['id']
            request = self.requests.get(key)
            if values['task'] is not None or (len(parsed) > 1 and values['processing'] is not True):
                continue
            if not busy:
                self.was_idle[key] = True
                values.update(task=request['task'] if request else None,
                              processing=False if state in ('idle', 'unloaded') else values['processing'])
                continue
            total, reused = as_int(live.get('prompt_tokens')), as_int(live.get('reused'))
            elapsed = live.get('elapsed_s') if isinstance(live.get('elapsed_s'), (int, float)) else None
            if request is None or self.was_idle.get(key, True):
                request = self._start(key, 'strata', total=total)
            elif request['kind'] != 'strata' or request['total'] is None:
                request.update(kind='strata', total=total, elapsed=None)   # same request, first seen with /metrics
            elif request['total'] != total or (elapsed is not None and request['elapsed'] is not None
                                               and elapsed < request['elapsed']):
                request = self._start(key, 'strata', total=total)
            request['elapsed'] = elapsed
            self.was_idle[key] = False
            new_total = None if total is None else max(0, total-(reused or 0))
            if state == 'reading':
                read = as_int(live.get('prompt_read'))
                phase, decoded = 'prefill', 0
                processed = 0 if read is None else max(0, read-(reused or 0))
                if new_total is not None:
                    processed = min(processed, new_total)
            else:
                phase, processed, decoded = 'decode', new_total, as_int(live.get('generated')) or 0
            values.update(task=request['task'], fresh=request['fresh'], processing=True, input=total, cached=reused,
                          processed=processed, decoded=decoded, phase=phase,
                          occupancy=None if total is None else total+decoded)
        return parsed

    def _hold(self, parsed):
        """A Strata poll without the `live` block (first poll after a reconnect, /metrics failed or timed out):
        a busy slot keeps the request it had, or gets a new id if it was idle or its prompt size changed between
        two such polls; phase and progress stay unknown until /metrics answers again. The input is the slot's
        n_prompt_tokens, as for a Strata without JSON /metrics."""
        for values in parsed:
            key = values['id']
            request = self.requests.get(key)
            if values['task'] is not None or values['processing'] is None:
                continue
            if not values['processing']:
                self.was_idle[key] = True
                values['task'] = request['task'] if request else None
                continue
            signature = (values['occupancy'], values['cached'])
            if (request is None or self.was_idle.get(key, True)
                    or (request['signature'] is not None and request['signature'] != signature)):
                request = self._start(key, 'strata')
            request['signature'] = signature
            self.was_idle[key] = False
            values.update(task=request['task'], fresh=request['fresh'], input=values['occupancy'],
                          processed=None, decoded=None, phase='busy')
        return parsed


# ---------------------------------------------------------------- HTTP

def loopback_url(url):
    return urllib.parse.urlsplit(url).hostname in ('127.0.0.1', '::1', 'localhost')


def direct_url(url):
    """Validate before starting any collector. These clients only speak HTTP."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError('invalid server address or port') from None
    if parts.scheme != 'http':
        raise ValueError('direct server URLs require http:// (HTTPS is not supported)')
    if (not parts.hostname or parts.username is not None or port == 0 or parts.netloc.endswith(':')
            or '?' in url or '#' in url or any(c.isspace() or not c.isprintable() for c in url)
            or not parts.path.isascii()):
        raise ValueError('use http://HOST[:PORT][/path] without credentials, query or fragment')
    return parts


def server_url(value):
    try:
        direct_url(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return value.rstrip('/')


class HttpClient:
    """GET with one persistent HTTP/1.1 connection per server (no proxy, no per-request setup)."""

    CONNECT_TIMEOUT = 2.5

    def __init__(self, url):
        parts = direct_url(url)
        self.host, self.port = parts.hostname, parts.port or 80
        self.base = parts.path.rstrip('/')
        self.connection = None
        self.auth = None
        self.pending_since = None
        self.requests = 0
        self.ninfer_version = None       # NInfer names itself in a header of every reply, also while loading

    def close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except OSError:
                pass
        self.connection = None

    def get(self, path, timeout):
        """(status, body bytes, None) or (None, None, error text). Never raises."""
        for attempt in (0, 1):
            reused = self.connection is not None
            try:
                if self.connection is None:
                    self.connection = http.client.HTTPConnection(self.host, self.port, timeout=self.CONNECT_TIMEOUT)
                    self.connection.connect()
                self.connection.sock.settimeout(timeout)
                self.pending_since = time.monotonic()
                self.requests += 1
                if self.auth:
                    headers = self.auth(self.connection.sock)
                    if not headers:
                        self.close()
                        return 403, None, 'telemetry key or owner unavailable'
                    self.connection.request('GET', self.base+path, headers=headers)
                else:
                    self.connection.request('GET', self.base+path)
                response = self.connection.getresponse()
                body = response.read()
                self.ninfer_version = response.getheader('X-NInfer-Version')
                if response.will_close:
                    self.close()
                return response.status, body, None
            except socket.timeout:
                self.close()
                return None, None, 'timeout'
            except (http.client.HTTPException, OSError) as error:
                self.close()
                if reused and attempt == 0:
                    continue                    # a kept-alive connection the server closed: retry once
                return None, None, str(getattr(error, 'strerror', None) or error)
            finally:
                self.pending_since = None
        return None, None, 'failed'


def json_or_none(body):
    try:
        return json.loads(body)
    except (ValueError, TypeError, UnicodeDecodeError):
        return None


# ---------------------------------------------------------------- llama.cpp source

class LlamaCppSource:
    kind = 'llama.cpp'
    SLOTS_TIMEOUT = 15.0          # /slots waits for the end of the current prompt batch
    METRICS_EVERY = 2.0
    PROPS_EVERY = 60.0
    LOG_EVERY = 1.0
    OFFLINE_RETRY = 3.0

    def __init__(self, url, interval=0.5, log_path=None, events=None):
        self.url = url.rstrip('/')
        parts = direct_url(self.url)
        self.port = parts.port or 80
        self.label = f'{parts.hostname}:{self.port}{parts.path}'
        self.interval = interval
        self.client = HttpClient(self.url)
        self.emit = events or (lambda now, level, text: None)
        self.log_manual = log_path
        self.probe_log = None
        self.pressure_log = self.pressure_event = self.ram_reports = None
        self.next_pressure = 0.0
        self.log = None
        self.embedding = False           # server started with --embedding(s): its log requests carry no timing lines
        self.state = 'unknown'
        self.ever_online = False
        self.error = None
        self.history = collections.deque(maxlen=40)
        self.gen_series = collections.deque(maxlen=SERIES)
        self.prompt_series = collections.deque(maxlen=SERIES)
        self.slots_bytes = 0
        self.next_metrics = self.next_props = self.next_log = 0.0
        self._reset(None)
        if log_path:
            self.set_log(log_path, None)

    def _reset(self, now):
        self.props = None
        self.engine, self.engine_version = 'llama.cpp', None     # until the server says otherwise
        # The history outlives a reconnect, so InferDeck's own request numbers continue instead of restarting
        # at 1 (a repeated number would merge or drop history rows), and Strata requests already in the history
        # (random ids) are not added a second time when /metrics is read again.
        previous = getattr(self, 'adapter', None)
        self.adapter = SlotAdapter(previous.count if previous else 0)
        self.stats = None
        self.service = None          # /health "service" (Strata and PolyStrata say "strata")
        self.basalt_last = {}
        self.strata = None           # last GET /metrics of a Strata server (JSON)
        self.strata_ids = getattr(self, 'strata_ids', None)   # finished requests already in the history; None until first read
        self.trackers = {}
        self.slots_status = None
        self.slots_at = None
        self.metrics = None
        self.metrics_status = None
        self.finished = dict(gen=None, prompt=None)
        self.finished_at = {}
        self.metric_events = collections.deque(maxlen=12)
        self.exact_prefill = collections.OrderedDict()
        self._counters = None
        self._series_at = None
        self.next_metrics = self.next_props = 0.0

    def set_log(self, path, base_time):
        if path and (self.log is None or os.path.normcase(self.log.path) != os.path.normcase(path)):
            self.log = LlamaLog(path, base_time)
            self.next_log = 0.0

    # -- network part (no lock held)

    def fetch(self, now):
        raw = dict(at=now)
        began = time.monotonic()
        status, body, error = self.client.get('/slots', self.SLOTS_TIMEOUT)
        raw['slots_received'] = now+(time.monotonic()-began)          # on the caller's clock
        raw['slots'] = (status, json_or_none(body) if status == 200 else None, error)
        raw['ninfer_version'] = self.client.ninfer_version
        if status == 200:
            self.slots_bytes = len(body)
            if self.engine == 'NInfer':                  # progress and phase live in /stats, right after /slots
                s_status, s_body, _ = self.client.get('/stats', 5.0)
                raw['stats'] = json_or_none(s_body) if s_status == 200 else None
            elif self.engine == 'Strata':                # live phase and finished requests: JSON /metrics, every poll
                s_status, s_body, _ = self.client.get('/metrics', 5.0)
                raw['strata'] = json_or_none(s_body) if s_status == 200 else None
                raw['strata_status'] = s_status
        if status != 200:
            if status is None and error != 'timeout':
                return raw                               # refused or unreachable: no second connect attempt
            h_status, h_body, h_error = self.client.get('/health', 2.0)
            raw['health'] = (h_status, json_or_none(h_body) if h_body else None, h_error)
            if h_status is None:
                return raw
        # Recheck the server identity as soon as a working slots route disappears.
        lost_slots = self.slots_status == 'ok' and status is not None and (
            status != 200 or not isinstance(raw['slots'][1], list) or not raw['slots'][1])
        check_props = self.props is None or now >= self.next_props or lost_slots
        if (now >= self.next_metrics or (check_props and status != 200)) and self.engine != 'Strata':
            m_status, m_body, m_error = self.client.get('/metrics', 5.0)
            if m_status == 200 and m_body.lstrip().startswith(b'{'):
                payload = json_or_none(m_body)
                if isinstance(payload, dict) and isinstance(payload.get('requests'), list):
                    # Keep no conversations, paths, system details or model settings.
                    fields = ('time', 'slot', 'duration_s', 'prompt_tokens', 'reused', 'output_tokens',
                              'prompt_ms', 'decode_tok_s', 'ttft_s', 'finish', 'hit_rate',
                              'pcie_share', 'ssd_share', 'drafts_offered', 'drafts_accepted')
                    raw['request_rows'] = [{k: r[k] for k in fields if type(r.get(k)) in (float, int, str)}
                                           for r in payload['requests'][:40] if isinstance(r, dict)]
                raw['metrics'] = (m_status, None, m_error)
            else:
                raw['metrics'] = (m_status, parse_prometheus(m_body.decode('utf-8', 'replace')) if m_status == 200 else None, m_error)
        if check_props:
            p_status, p_body, p_error = self.client.get('/props', 5.0)
            raw['props'] = (p_status, json_or_none(p_body) if p_status == 200 else None, p_error)
            props = raw['props'][1] if isinstance(raw['props'][1], dict) else {}
            if 'health' not in raw and not props.get('build_info'):     # names the service (PolyStrata: no build_info)
                h_status, h_body, _ = self.client.get('/health', 2.0)
                raw['health_info'] = json_or_none(h_body) if h_status == 200 else None
        reader = self.pressure_log
        if reader is not None and now >= self.next_pressure:
            raw['pressure'] = reader, reader.read()
        if self.log is not None and not self.probe_log and now >= self.next_log:
            chunks = []
            for _ in range(4):                    # catching up: up to 4 blocks of 2 MiB per poll
                chunk = self.log.read()
                if chunk is None:
                    break
                chunks.append(chunk)
                if not chunk[1]:
                    break                         # live data: one read holds everything new
            raw['log'] = chunks
        return raw

    def next_poll(self, now):
        return now+(self.interval if self.state in ('online', 'loading') else self.OFFLINE_RETRY)

    # -- state update (monitor lock held)

    def ingest(self, now, raw):
        status, slots, error = raw['slots']
        health = raw.get('health')
        if status in (401, 403) or (health and health[0] in (401, 403)):
            if self.state != 'access denied':
                self._lose_running(now, 'lost')
                self._reset(now)
            self.state, self.error = 'access denied', 'HTTP access denied'
            return
        if status is None and (health is None or health[0] is None):
            if self.state != 'offline':
                if self.state in ('online', 'loading'):
                    self._lose_running(now, 'lost')
                    self.emit(now, 'warn', f'{self.engine} {self.label} offline ({error})')
                self._reset(now)
                self.client.ninfer_version = None
            self.state, self.error = 'offline', error
            return
        # A web server can return 404, its home page or generic metrics on every route.
        # Require engine evidence before claiming it is online, even on a default port.
        valid_slots = (status == 200 and isinstance(slots, list)
                       and all(isinstance(row, dict) and type(row.get('id')) is int for row in slots))
        if not valid_slots:
            slots = None
        props = raw.get('props', (None, None))[1]
        metrics = raw.get('metrics', (None, None))[1]
        info = raw.get('health_info') or (health and health[1])
        identified = (any('is_processing' in row or 'n_ctx' in row for row in slots or [])
                      or raw.get('ninfer_version')
                      or (isinstance(props, dict) and any(k in props for k in
                          ('build_info', 'model_alias', 'model_path', 'default_generation_settings', 'total_slots')))
                      or (metrics and any(k.startswith('llamacpp:') for k in metrics))
                      or (isinstance(info, dict) and info.get('service') in ('strata', 'basalt')))
        loading = status == 503 or (health is not None and health[0] == 503)
        # A transient timeout or a poll between identity checks is not a change of server.
        known = self.state == 'online' and (status is None or 'props' not in raw)
        if not (identified or loading or known):
            if self.state != 'unrecognized API':
                self._lose_running(now, 'lost')
                self._reset(now)
            self.state, self.error = 'unrecognized API', 'no compatible inference response'
            return
        came_online = self.state not in ('online', 'loading')
        if came_online:
            self._reset(now)
        self.state, self.error = ('loading' if loading else 'online'), None
        received = raw.get('slots_received', now)
        if 'props' in raw:
            if raw['props'][0] == 200 and isinstance(raw['props'][1], dict) and self.props:
                old, new = self.props, raw['props'][1]
                if any(old.get(k) and new.get(k) and old[k] != new[k] for k in ('model_path', 'model_alias')):
                    self._restart(now)
            self.next_props = now+self.PROPS_EVERY
            if raw['props'][0] == 200 and isinstance(raw['props'][1], dict):
                self.props = raw['props'][1]
            elif self.props is None:
                self.props = {}
                self.next_props = now+5.0
        for info in (raw.get('health_info'), (raw.get('health') or (None, None))[1]):
            if isinstance(info, dict) and info.get('service'):
                self.service = str(info['service'])
        if 'strata' in raw:
            self.strata = raw['strata'] if isinstance(raw['strata'], dict) else None
            self.metrics_status = ('ok' if self.strata and isinstance(self.strata.get('live'), dict)
                                   else 'access denied' if raw.get('strata_status') in (401, 403)
                                   else 'unavailable (GET /metrics)')
        self._identify(raw)
        self.last_engine = self.engine
        if 'pressure' in raw and raw['pressure'][0] is self.pressure_log:
            self.next_pressure = now+2.0
            notice = raw['pressure'][1]
            if notice and self.engine == 'Strata':
                self.ram_reports, mib = notice
                self.pressure_event(now, 'info', f'Poly :{self.port} RAM report {mib} MiB (#{self.ram_reports})')
        if came_online:
            self.emit(now, 'info', f'{self.engine} {self.label} ' + ('back online' if self.ever_online else 'online'))
            self.ever_online = True
        if 'stats' in raw:
            self.stats = raw['stats'] if isinstance(raw['stats'], dict) else None
        if 'engine_log' in raw:
            facts = raw['engine_log']
            if facts.get('log_id'):
                self.set_log(facts['log_id'], None)
                self.log.state = 'ok'
                self.log.shared_pool = facts.get('kv_pool')
                self.embedding = bool(facts.get('embedding'))
                if facts.get('log_lines'):
                    self.ingest_log_events(facts['log_lines'], now)
            else:
                self.log, self.embedding = None, False
        if 'log' in raw:
            chunks = raw.get('log') or []
            catching_up = bool(chunks) and chunks[-1][1]
            self.next_log = now+(0.0 if catching_up else self.LOG_EVERY)     # history: next blocks on the next poll
            for data, history in chunks:
                self.log.parse(data, received, live=not history)
            if any(history for _, history in chunks):
                self._backfill_history()
        if status == 200 and isinstance(slots, list):
            self._slots(received, slots, self.stats if 'stats' in raw else self.strata if 'strata' in raw else None)
            # A task counter reset inside _slots starts a new tracker with this very sample.
            self.slots_status, self.slots_at = 'ok', received
            if self.strata:
                self._strata_history(received)
        elif status in (501, 404):
            self.slots_status = 'disabled (start with --slots)'
        elif status == 200:
            self.slots_status = 'malformed response'
        elif status == 503:
            self.slots_status = 'model loading'
        else:
            self.slots_status = f'no reply ({error or status})'
        if 'metrics' in raw:                        # fetched after /slots: may already include what /slots showed
            self.next_metrics = now+self.METRICS_EVERY
            m_status, metrics, m_error = raw['metrics']
            if self.engine == 'Basalt' and 'request_rows' in raw:
                self._basalt_history(received, raw['request_rows'])
                self.metrics_status = 'ok'
            elif metrics is not None:
                self._metrics(now, metrics)
                self.metrics_status = 'ok'
            else:
                self.metrics = None
                self.metrics_status = ('access denied' if m_status in (401, 403)
                                       else 'disabled (start with --metrics)' if m_status == 501
                                       else f'unavailable ({m_status or m_error})')
        self._match_metrics(now)
        self._upgrade_history()
        self._push_series(now)

    def _identify(self, raw):
        """Name the engine from what it says about itself; several engines answer llama.cpp's routes."""
        build = str((self.props or {}).get('build_info') or '')
        words = build.split()
        version = raw.get('ninfer_version')
        if raw.get('engine') == 'gufo' or (words and words[0].lower() == 'gufo'):
            self.engine, self.engine_version = 'Gufo', None
        elif version or build.lower().startswith('ninfer'):
            self.engine, self.engine_version = 'NInfer', version or (words[1] if len(words) > 1 else None)
        elif (words and words[0].lower() == 'basalt') or (self.service or '').lower() == 'basalt':
            self.engine, self.engine_version = 'Basalt', words[1] if len(words) > 1 else None
        elif build.lower().startswith(('strata', 'polystrata')):
            self.engine, self.engine_version = 'Strata', ' '.join(words[1:]) or None
        elif (self.service or '').lower() == 'strata':
            engine = (self.strata or {}).get('engine')
            version = engine.get('version') if isinstance(engine, dict) else None
            self.engine, self.engine_version = 'Strata', str(version) if version else self.engine_version
        elif build:
            self.engine, self.engine_version = 'llama.cpp', build

    def _basalt_history(self, now, records):
        """Backfill short requests and replace polling estimates. Basalt restarts its request
        numbers on reload. Both APIs share the slot and the request's wall-clock start."""
        existing = {(r['slot'], r['basalt_start']): r for r in self.history if 'basalt_start' in r}
        active = {(t.id, t.busy_values.get('basalt_start')) for t in self.trackers.values()
                  if not t.done and t.busy_values}
        wall = time.time()
        def ended(r):
            return (basalt_number(r.get('time')) or 0) + (basalt_number(r.get('duration_s')) or 0)

        # The newest ten also cover requests completed before the monitor opened.
        recent = sorted(records, key=ended)[-10:]
        if recent:
            self.basalt_last = recent[-1]
        for record in recent:
            slot, start = as_int(record.get('slot')), basalt_number(record.get('time'))
            if slot is None or start is None or (slot, start) in active:
                continue                         # /slots still busy, /metrics already finished
            row = existing.get((slot, start))
            if row and row['source'] == 'metrics':
                continue
            total, cached = as_int(record.get('prompt_tokens')), as_int(record.get('reused'))
            new = total-cached if None not in (total, cached) and 0 <= cached <= total else None
            output = as_int(record.get('output_tokens'))
            seconds = basalt_number(record.get('duration_s'))
            ms = basalt_number(record.get('prompt_ms'))
            rate = basalt_number(record.get('decode_tok_s'))
            status = {'stop': 'done', 'tool_calls': 'done', 'length': 'limit', 'cancel': 'cancelled',
                      'cancelled': 'cancelled', 'error': 'error'}.get(record.get('finish'), 'ended')
            if row is None:
                self.adapter.count += 1
                row = dict(task=self.adapter.count, slot=slot, basalt_start=start, n_predict=None)
                existing[slot, start] = row
                self.history.appendleft(row)
            row.update(source='metrics', status=status, input=total, cached=cached, new=new, output=output,
                       output_exact=output is not None, end_seen=True, server_elapsed=seconds,
                       end=now-max(0, wall-start-seconds) if seconds is not None else row.get('end'),
                       ctx_end=total+output if None not in (total, output) else None,
                       engine_first_token_s=basalt_number(record.get('ttft_s')),
                       prefill_s=ms/1000 if ms else None, prefill_exact=bool(ms),
                       prefill_rate=new*1000/ms if new and ms else None,
                       decode_s=None, decode_rate=rate or None, decode_exact=bool(rate))

    def _strata_history(self, now):
        """Finished requests of a Strata server with the engine's own figures (GET /metrics `requests`, newest
        first; `time` is the request's start, wall clock). A request the slot tracker saw is completed in place;
        one that began and ended between two polls, or before InferDeck started, gets a row of its own."""
        records = [r for r in self.strata.get('requests') or [] if isinstance(r, dict) and r.get('id')]
        records.sort(key=lambda r: r.get('time') or 0)
        server_time = self.strata.get('time') if isinstance(self.strata.get('time'), (int, float)) else None
        backfill = self.strata_ids is None
        if backfill:                                     # requests from before InferDeck started: the last ten
            self.strata_ids = {r['id'] for r in records[:-10]}
        for record in records:
            if record['id'] in self.strata_ids:
                continue
            self.strata_ids.add(record['id'])
            total = as_int(record.get('prompt_total')) or as_int(record.get('prompt_tokens'))
            new, cached, output = as_int(record.get('prompt_read')), as_int(record.get('reused')), as_int(record.get('output_tokens'))
            prompt_ms, decode_ms = record.get('prompt_ms'), record.get('decode_ms')
            finish = record.get('finish')
            figures = dict(source='metrics', input=total, cached=cached, new=new, output=output, output_exact=output is not None,
                           ctx_end=None if total is None or output is None else total+output,
                           status='done' if finish in (None, 'stop', 'tool_calls') else
                           'cancelled' if finish == 'cancel' else str(finish),     # PolyStrata's word for it
                           hit_rate=record.get('hit_rate'), drafts=(as_int(record.get('drafts_accepted')), as_int(record.get('drafts_offered'))))
            if isinstance(record.get('duration_s'), (float, int)):
                figures['server_elapsed'] = record['duration_s']
            first_token = record.get('first_engine_token_s')
            if type(first_token) in (int, float) and first_token >= 0:
                figures['engine_first_token_s'] = first_token
            repeat = record.get('reasoning_repeat_coverage')
            if type(repeat) in (int, float) and 0 < repeat <= 1:
                figures['repeat_coverage'] = repeat
            if isinstance(prompt_ms, (int, float)) and prompt_ms > 0:
                figures.update(prefill_s=prompt_ms/1000, prefill_exact=True, prefill_rate=new*1000/prompt_ms if new else None)
            if isinstance(decode_ms, (int, float)) and decode_ms > 0:
                rate = record.get('decode_tok_s') if isinstance(record.get('decode_tok_s'), (int, float)) else None
                figures.update(decode_s=decode_ms/1000, decode_exact=True,
                               decode_rate=rate or (output*1000/decode_ms if output else None))
            row = None if backfill else next((r for r in list(self.history)[:4] if r['source'] == 'slots' and not r['decode_exact']
                                               and r['input'] in (None, total)), None)
            if row is None:
                self.adapter.count += 1
                end = None
                if server_time is not None and isinstance(record.get('time'), (int, float)):
                    end = now-max(0.0, server_time-record['time']-(record.get('duration_s') or 0))
                row = dict(task=self.adapter.count, slot=0, end=end, n_predict=None, prefill_s=None, decode_s=None,
                           prefill_rate=None, decode_rate=None, prefill_exact=False, decode_exact=False, end_seen=True)
                row.update(figures)
                self.history.appendleft(row)
            else:
                row.update(figures)

    def _metrics(self, now, metrics):
        """Counter deltas. In llama.cpp the prompt counters move once when a prefill ends and the
        generation counters once when a request is released, so a delta usually is one request.
        Other engines advance the same counters while a request runs (NInfer: per chunk and per
        token); a delta there is a slice of a request and is not used as a per-request figure."""
        keys = ('llamacpp:tokens_predicted_total', 'llamacpp:tokens_predicted_seconds_total',
                'llamacpp:prompt_tokens_total', 'llamacpp:prompt_seconds_total')
        current = tuple(metrics.get(key) for key in keys)
        last, self._counters = self._counters, current
        if last is not None and None not in current and None not in last:
            if any(c < l for c, l in zip(current, last)):
                self.emit(now, 'warn', f'{self.engine} {self.label}: counters went back (server restarted)')
                self._restart(now)
                self._counters = current
            elif self.engine == 'llama.cpp':
                for name, tokens, seconds in (('gen', 0, 1), ('prompt', 2, 3)):
                    added, spent = current[tokens]-last[tokens], current[seconds]-last[seconds]
                    if added > 0 and spent > 0:
                        self.finished[name] = added/spent
                        self.finished_at[name] = now
                        self.metric_events.append((name, int(round(added)), spent, now))
        self.metrics = metrics

    def _match_metrics(self, now):
        """Attach an exact counter delta to the one request it can belong to; ambiguous deltas stay unused."""
        for event in list(self.metric_events):
            kind, tokens, seconds, at = event
            if now-at > 30:
                self.metric_events.remove(event)
                continue
            if kind == 'prompt':
                tasks = {t.task for t in self.trackers.values()
                         if t.busy_values and t.first_decode and t.busy_values['processed'] == tokens}
                tasks |= {row['task'] for row in list(self.history)[:4] if row['new'] == tokens and not row['prefill_exact']}
                if len(tasks) == 1:
                    task = tasks.pop()
                    self.exact_prefill[task] = (tokens, seconds)
                    while len(self.exact_prefill) > 16:
                        self.exact_prefill.popitem(last=False)
                    for row in self.history:
                        if row['task'] == task:
                            self._apply_prefill(row)
                    self.metric_events.remove(event)
            else:
                rows = [row for row in list(self.history)[:4] if not row['decode_exact'] and row['output'] is not None
                        and abs(row['output']-tokens) <= 2 and row['end'] is not None and abs(row['end']-at) < 10]
                if len(rows) == 1:
                    row = rows[0]
                    row.update(output=tokens, decode_s=seconds, decode_rate=tokens/seconds,
                               decode_exact=True, output_exact=True)
                    if row['source'] == 'slots':
                        row['source'] = 'metrics'
                    self.metric_events.remove(event)

    def _apply_prefill(self, row):
        exact = self.exact_prefill.get(row['task'])
        if exact and not row['prefill_exact'] and exact[0] == row['new']:
            row.update(prefill_s=exact[1], prefill_rate=exact[0]/exact[1], prefill_exact=True)
            if row['source'] == 'slots':
                row['source'] = 'metrics'

    def _restart(self, now):
        self._lose_running(now, 'lost')
        self._reset(now)

    def on_process_change(self, now, old_pid, new_pid):
        self.emit(now, 'warn', f'{self.engine} {self.label}: server process changed (pid {old_pid} -> {new_pid})')
        self._restart(now)
        self.log = None if not self.log_manual else LlamaLog(self.log_manual)

    def _lose_running(self, now, status):
        for tracker in self.trackers.values():
            if tracker.task is not None and not tracker.done and tracker.busy_values:
                self._add_history(tracker._row(now, tracker.busy_values, None, status))
                tracker.done = True

    def _slots(self, now, slots, stats=None):
        if self.engine == 'Basalt':
            slots = stats = [s for s in slots if isinstance(s, dict) and type(s.get('id')) is int]
        gufo = self.engine == 'Gufo'
        parsed = [values for values in map(slot_values, slots) if values is not None]
        for values in parsed:
            tracker = self.trackers.get(values['id'])
            if tracker and tracker.task is not None and values['task'] is not None and values['task'] < tracker.task:
                self.emit(now, 'warn', f'{self.engine} {self.label}: task ids went back (server restarted)')
                self._restart(now)
                break
        if gufo:
            # A new counter epoch does not change the engine that supplied this sample.
            self.engine = 'Gufo'
            for values in parsed:
                values['gufo'] = True
                gufo_context(values)
        parsed = self.adapter.apply(parsed, stats, self.engine)     # engines without task ids; a no-op for llama.cpp
        seen = set()
        for values in parsed:
            key = values['id']
            seen.add(key)
            tracker = self.trackers.get(key)
            if tracker is None:
                tracker = self.trackers[key] = SlotTracker(key)
            for row in tracker.update(now, values):
                self._add_history(row)
        for key in set(self.trackers)-seen:
            del self.trackers[key]

    def _add_history(self, row):
        for index, old in enumerate(self.history):
            if old['task'] == row['task'] and old.get('slot') == row.get('slot'):
                if old.get('end_seen', True) and old['status'] != 'unseen':
                    return
                del self.history[index]
                break
        self._apply_prefill(row)
        self._apply_log(row)
        self.history.appendleft(row)

    def _apply_log(self, row):
        record = self.log.tasks.get(row['task']) if self.log else None
        if not record or not record.get('done') or record.get('slot') not in (None, row.get('slot')):
            return False
        row.update(source='log', input=record.get('input', row['input']), cached=record.get('cached', row['cached']),
                   new=record.get('prompt_new', row['new']), ctx_end=record.get('ctx_end', row['ctx_end']))
        if row['input'] is None and record.get('input_derived') is not None:     # never polled, no 'new prompt' line
            row['input'] = record['input_derived']
        if record.get('input') is not None and record.get('prompt_new') is not None:
            row['cached'] = max(0, record['input']-record['prompt_new'])
        elif row['cached'] is None and row['input'] is not None and row['new'] is not None:
            row['cached'] = max(0, row['input']-row['new'])
        if record.get('prompt_ms') is not None:
            seconds = record['prompt_ms']/1000
            row.update(prefill_s=seconds, prefill_exact=True,
                       prefill_rate=row['new']/seconds if row['new'] and seconds > 0 else None)
        if record.get('eval_ms') is not None:
            seconds, tokens = record['eval_ms']/1000, record.get('eval_tokens')
            row.update(decode_s=seconds, decode_exact=True, output=tokens, output_exact=tokens is not None,
                       decode_rate=tokens/seconds if tokens and seconds > 0 else None)
        if record.get('truncated'):
            row['status'] = 'truncated'
        for field, key in (('prefill_rate', 'prompt_rate'), ('decode_rate', 'eval_rate')):
            if key in record:
                row[field] = record[key] or None
        if record.get('assigned') is not None and record.get('end') is not None:
            row['server_elapsed'] = record['end'] - record['assigned']
        if self.embedding and record.get('prompt_ms') is None and record.get('eval_ms') is None and record.get('ctx_end') is not None:
            # An embedding request: the slot held exactly its input; nothing is generated. The latency is the
            # server's own span from 'processing task' to 'stop processing'.
            tokens, seconds = record['ctx_end'], row.get('server_elapsed')
            row.update(input=tokens, new=tokens, cached=0, output=0, output_exact=True, status='embed',
                       prefill_s=seconds, prefill_exact=seconds is not None,
                       prefill_rate=tokens/seconds if tokens and seconds else None)
        end = self.log.to_mono(record.get('end'))
        if end is not None:
            row['end'] = end
        return True

    def _upgrade_history(self):
        if not self.log:
            return
        for row in self.history:
            if row['source'] != 'log':
                self._apply_log(row)

    def ingest_log_events(self, lines, now):
        """Merge remote timing facts, including tasks that started and ended between polls."""
        self.log.parse(('\n'.join(lines)+'\n').encode('ascii'), now, live=True)
        self._upgrade_history()
        self._backfill_history()

    def _backfill_history(self):
        known = {row['task'] for row in self.history}
        rows = []
        for record in self.log.tasks.values():
            if record.get('done') and record['task'] not in known:
                row = dict(task=record['task'], slot=record.get('slot'), end=None, source='log', input=None, cached=None,
                           new=None, output=None, ctx_end=None, n_predict=None, prefill_s=None, decode_s=None,
                           prefill_rate=None, decode_rate=None, prefill_exact=False, decode_exact=False,
                           output_exact=False, status='done')
                self._apply_log(row)
                rows.append(row)
        for row in rows[-10:]:
            self.history.appendleft(row)
        ordered = sorted(self.history, key=lambda r: r['task'], reverse=True)
        self.history.clear()
        self.history.extend(ordered)

    def _push_series(self, now):
        if self._series_at is not None and now-self._series_at < 1.0:
            return
        self._series_at = now
        gen = prompt = None
        known = False
        for tracker in self.trackers.values():
            phase = tracker.phase
            if phase in ('idle', 'prefill', 'decode'):
                known = True
            if phase == 'decode':
                gen = (gen or 0.0)+(tracker.decode.rate(now) or 0.0)
            if phase == 'prefill':
                prompt = (prompt or 0.0)+(tracker.prefill.rate(now) or 0.0)
        stale = self.slots_at is None or now-self.slots_at > 3.0
        if known and not stale:
            gen, prompt = gen or 0.0, prompt or 0.0
        self.gen_series.append(None if stale else gen)
        self.prompt_series.append(None if stale else prompt)

    # -- view for rendering (monitor lock held)

    def view(self, now):
        props = self.props or {}
        settings = props.get('default_generation_settings') if isinstance(props.get('default_generation_settings'), dict) else {}
        model_file = re.split(r'[/\\]', str(props.get('model_path') or ''))[-1] or None
        model = props.get('model_alias') or model_file
        metrics = self.metrics or {}
        pending = self.client.pending_since
        stats_requests = (self.stats or {}).get('requests') if isinstance((self.stats or {}).get('requests'), dict) else {}
        waiting = as_int(stats_requests.get('waiting'))
        strata = None
        if self.engine == 'Strata' and self.strata:
            engine = self.strata.get('engine') if isinstance(self.strata.get('engine'), dict) else {}
            live = self.strata.get('live') if isinstance(self.strata.get('live'), dict) else {}
            last = next((row for row in self.history if row['source'] == 'metrics'), None)
            strata = dict(expert_slots=as_int(engine.get('expert_slots')), expert_cache_mib=as_int(engine.get('expert_cache_mib')),
                          drafting=engine.get('drafting'), hit_rate=last.get('hit_rate') if last else None,
                          drafts=last.get('drafts') if last else None, state=live.get('state'))
            waiting = as_int(live.get('queued')) if waiting is None else waiting
        view = dict(kind=self.kind, engine=self.engine, engine_version=self.engine_version,
                    url=self.url, label=self.label, port=self.port, state=self.state, error=self.error,
                    waiting=waiting if waiting is not None else as_int(metrics.get('llamacpp:requests_deferred')),
                    model=model, model_file=model_file, quant=(props.get('model_ftype') or '').split(' ')[0] or None,
                    n_ctx=as_int(settings.get('n_ctx')), total_slots=as_int(props.get('total_slots')),
                    build=props.get('build_info'), slots_status=self.slots_status, metrics_status=self.metrics_status,
                    embedding=self.embedding,
                    sample_age=None if self.slots_at is None else now-self.slots_at,
                    pending=None if pending is None else time.monotonic()-pending,
                    requests_processing=as_int(metrics.get('llamacpp:requests_processing')),
                    requests_deferred=as_int(metrics.get('llamacpp:requests_deferred')),
                    kv_usage=metrics.get('llamacpp:kv_cache_usage_ratio'),
                    metrics_last=dict(self.finished), history=[dict(row) for row in self.history],
                    recent_rates={key: self.finished[key] for key, at in self.finished_at.items() if now-at <= 15},
                    kv_pool=self.log.shared_pool if self.log else None,
                    gen_series=list(self.gen_series)[-40:], prompt_series=list(self.prompt_series)[-40:],
                    log=None if self.log is None else dict(
                        path=self.log.path, error=self.log.error,
                        state='no request lines' if self.log.state == 'ok' and self.log.lines >= 20 and not self.log.tasks
                        else self.log.state),
                    slots_bytes=self.slots_bytes, slots=[], strata=strata,
                    ram_reports=self.ram_reports if self.engine == 'Strata' else None,
                    basalt=self.basalt_last if self.engine == 'Basalt' else None)
        # Keep the trackers through a short interruption, but hide their live values immediately.
        live = (self.state == 'online' and self.slots_status == 'ok'
                and self.slots_at is not None and now - self.slots_at <= 15)
        if not live:
            view.update(recent_rates={}, waiting=None)
        elif strata and self.metrics_status == 'ok' and os.path.isfile(os.path.join(os.path.dirname(__file__), 'host_probe.py')):
            from host_probe import strata_detail
            view['detail'] = strata_detail(self.strata, getattr(self, 'draft_mode', None))
        for key in sorted(self.trackers, key=lambda k: (k is None, k if isinstance(k, int) else 0)):
            slot = self._slot_view(now, self.trackers[key])
            if not live:
                slot = {k: v if k in ('id', 'n_ctx', 'last') else None for k, v in slot.items()}
                slot.update(phase='no data', activity='no data')
            view['slots'].append(slot)
        return view

    def _slot_view(self, now, tracker):
        values = tracker.values or {}
        busy = tracker.busy_values or {}
        record = self.log.tasks.get(tracker.task) if self.log and tracker.task is not None else None
        if record and record.get('slot') not in (None, tracker.id):
            record = None
        phase = tracker.phase
        running = not tracker.done and phase in ('prefill', 'decode', 'busy')
        source = busy if running else values
        cached, processed, decoded = source.get('cached'), source.get('processed'), source.get('decoded')
        remaining, limit = values.get('remain'), values.get('n_predict')
        decode_rate = (source.get('basalt_rate') or tracker.decode.rate(now)) if phase == 'decode' else None
        decode_eta = None
        if (running and values.get('task') is not None and values['task'] == tracker.task
                and decode_rate is not None and 0 < decode_rate < math.inf
                and limit is not None and decoded is not None and 0 < decoded < limit
                and remaining is not None and 0 < remaining <= limit):
            freshness = max(3.0, 2*self.interval)       # allow slow polling without hiding the ETA between samples
            if (self.slots_status == 'ok' and self.slots_at is not None and now-self.slots_at <= freshness
                    and tracker.decode.waiting(now) <= freshness):
                decode_eta = remaining/decode_rate
        view = dict(id=tracker.id, phase=phase, task=tracker.task, running=running, observed=values.get('processing'),
                    phase_elapsed=None if tracker.phase_since is None else now-tracker.phase_since,
                    task_elapsed=None if tracker.since is None or not running else now-tracker.since,
                    start_seen=tracker.start_seen, n_ctx=values.get('n_ctx'), occupancy=values.get('occupancy'),
                    context_estimate=bool(running and values.get('gufo') and values.get('occupancy') is not None),
                    cached=cached, processed=processed, decoded=decoded, remain=remaining if running else None,
                    n_predict=limit, input=None, input_basis=None, input_partial=None, input_approx=False, progress=None,
                    new_total=None, ttft=None, ttft_exact=False, last=None, task_elapsed_exact=False,
                    decode_elapsed=None, decode_elapsed_lower=False,
                    prefill_rate=tracker.prefill.rate(now) if phase == 'prefill' else None,
                    decode_rate=decode_rate, decode_eta=decode_eta,
                    prefill_avg=None, decode_avg=None, prefill_wait=tracker.prefill.waiting(now) if phase == 'prefill' else None)
        view['unchanged'] = (tracker.observed_at-tracker.progress_at if tracker.progress_at is not None else None)
        view['activity'] = 'assigned' if running and processed == 0 and decoded == 0 else phase
        if processed is None and decoded is None:
            view['unchanged'] = None
        if not running:
            view['last'] = next((dict(row) for row in self.history if row['task'] == tracker.task), None)
            if values.get('released'):
                view['last'] = next((dict(row) for row in self.history if row.get('slot') == tracker.id), None)
            elif view['last'] is None and tracker.task is None and self.history:
                view['last'] = dict(self.history[0])     # requests from before InferDeck started (server-reported)
            return view
        if record and record.get('input') is not None:
            view['input'], view['input_basis'] = record['input'], 'log'
            if record.get('cached') is not None:
                view['new_total'] = record['input']-record['cached']
        elif busy.get('input') is not None:                      # the engine states the request length (SlotAdapter)
            view['input'], view['input_basis'] = busy['input'], 'engine'
            if cached is not None:
                view['new_total'] = max(0, busy['input']-cached)
        elif phase in ('decode', 'busy') and cached is not None and processed is not None and decoded:
            view['input'], view['input_basis'] = cached+processed, 'slots'
        elif phase == 'prefill':
            view['input_partial'] = values.get('occupancy')      # cached + processed + the batch in flight
            points = record.get('progress_points') if record else None
            bounds = input_bounds(cached, points)
            if points:
                view['progress'] = points[-1][1]                  # logged fraction of the whole input
            if bounds and bounds[1]-bounds[0] <= 0.03*bounds[1]:  # the logged fractions pin the length to 3 %
                estimate = (bounds[0]+bounds[1])//2
                view.update(input=estimate, input_basis='log', input_approx=True, new_total=max(0, estimate-cached))
        if phase == 'decode' and busy.get('basalt_ttft') is not None:
            view['ttft'], view['ttft_exact'] = busy['basalt_ttft'], True
        if tracker.since is not None:
            exact = self.exact_prefill.get(tracker.task)
            if record and record.get('start') is not None and self.log.to_mono(record['start']) is not None:
                view['task_elapsed'], view['task_elapsed_exact'] = now-self.log.to_mono(record['start']), True
                if record.get('prefill_end') is not None:
                    view['ttft'], view['ttft_exact'] = record['prefill_end']-record['start'], True
                    if phase == 'decode':
                        view['decode_elapsed'] = now-self.log.to_mono(record['prefill_end'])
            if phase == 'decode' and view['decode_elapsed'] is None and tracker.prefill_end is not None:
                view['decode_elapsed'] = now-tracker.prefill_end
                view['decode_elapsed_lower'] = tracker.prefill_end <= tracker.since     # first seen already decoding
            if view['ttft'] is None and exact:
                view['ttft'], view['ttft_exact'] = exact[1], True
            if view['ttft'] is None and tracker.prefill_end is not None and tracker.start_seen:
                view['ttft'] = tracker.prefill_end-tracker.since
            if exact:
                view['prefill_avg'] = exact[0]/exact[1]
            elif record and record.get('progress_t') and phase == 'prefill':
                view['prefill_avg'] = record['progress_new']/record['progress_t']
            else:
                elapsed = view['ttft'] if view['ttft'] is not None else (
                    now-tracker.since if phase == 'prefill' and tracker.start_seen else None)
                if processed and elapsed:
                    view['prefill_avg'] = processed/elapsed
            if tracker.first_decode and tracker.last_decode and tracker.last_decode[0] > tracker.first_decode[0]:
                view['decode_avg'] = (tracker.last_decode[1]-tracker.first_decode[1])/(tracker.last_decode[0]-tracker.first_decode[0])
        return view


# ---------------------------------------------------------------- Ollama source

class OllamaSource:
    kind = 'Ollama'
    OFFLINE_RETRY = 5.0

    def __init__(self, url, interval=2.0, events=None):
        self.url = url.rstrip('/')
        parts = direct_url(self.url)
        self.port = parts.port or 80
        self.label = f'{parts.hostname}:{self.port}{parts.path}'
        self.interval = interval
        self.client = HttpClient(self.url)
        self.emit = events or (lambda now, level, text: None)
        self.state, self.error, self.models = 'unknown', None, []
        self.sample_at = None

    def fetch(self, now):
        status, body, error = self.client.get('/api/ps', 3.0)
        return dict(at=now, ps=(status, json_or_none(body) if status == 200 else None, error))

    def next_poll(self, now):
        return now+(self.interval if self.state == 'online' else self.OFFLINE_RETRY)

    def ingest(self, now, raw):
        status, data, error = raw['ps']
        self.sample_at = now
        if status in (401, 403):
            self.state, self.error, self.models = 'access denied', 'HTTP access denied', []
            return
        if status is None:
            if self.state == 'online':
                self.emit(now, 'warn', f'Ollama {self.label} offline')
            self.state, self.error, self.models = 'offline', error, []
            return
        if status != 200 or not isinstance(data, dict) or not isinstance(data.get('models'), list):
            self.state, self.error, self.models = 'model list unavailable', f'GET /api/ps: HTTP {status}', []
            return
        if self.state == 'offline':
            self.emit(now, 'info', f'Ollama {self.label} online')
        self.state, self.error = 'online', None
        rows = []
        for model in (data or {}).get('models') or [] if isinstance(data, dict) else []:
            if not isinstance(model, dict):
                continue
            left = None
            if model.get('expires_at'):
                try:
                    left = datetime.datetime.fromisoformat(str(model['expires_at']).replace('Z', '+00:00')).timestamp()-time.time()
                except ValueError:
                    left = None
            details = model.get('details') if isinstance(model.get('details'), dict) else {}
            rows.append(dict(name=model.get('name'), size=as_int(model.get('size')), size_vram=as_int(model.get('size_vram')),
                             context=as_int(model.get('context_length')), expires_in=left,
                             parameters=details.get('parameter_size'), quant=details.get('quantization_level')))
        self.models = rows

    def view(self, now):
        return dict(kind=self.kind, url=self.url, label=self.label, port=self.port, state=self.state,
                    sample_age=None if self.sample_at is None else max(0, now-self.sample_at),
                    error=self.error, models=[dict(m) for m in self.models])


# ---------------------------------------------------------------- Pi configuration (optional, read-only)

def open_text(path):
    with open(path, encoding='utf-8') as handle:
        return handle.read()


class PiConfig:
    """Pi's own context window and compaction setting, read from its agent directory when given.

    Kept apart from llama.cpp's allocation: Pi decides compaction from its configured window and
    its own token estimate, which need not match the server's n_ctx or token count.
    """

    DEFAULT_RESERVE_TOKENS = 16_384  # Pi 1.6 settings-defaults.js

    def __init__(self, directory):
        self.directory = directory
        self.stamp = None
        self.value = None

    def read(self):
        paths = [os.path.join(self.directory, name) for name in ('settings.json', 'models.json')]
        try:
            stamp = tuple(os.stat(path).st_mtime for path in paths)
        except OSError as error:
            self.value = dict(error=str(error))
            return self.value
        if stamp == self.stamp:
            return self.value
        self.stamp = stamp
        try:
            settings, models = (json.loads(open_text(path)) for path in paths)
        except (OSError, ValueError) as error:
            self.value = dict(error=str(error))
            return self.value
        compaction = settings.get('compaction') if isinstance(settings.get('compaction'), dict) else {}
        provider_id, model_id = settings.get('defaultProvider'), settings.get('defaultModel')
        provider = (models.get('providers') or {}).get(provider_id) or {}
        model = next((m for m in provider.get('models') or [] if m.get('id') == model_id), {})
        window = as_int(model.get('contextWindow'))
        ordinary = compaction.get('reserveTokens', self.DEFAULT_RESERVE_TOKENS)
        overrides = compaction.get('modelOverrides')
        override = overrides.get(f'{provider_id}/{model_id}', {}) if isinstance(overrides, dict) else {}
        selected = override.get('reserveTokens', ordinary) if isinstance(override, dict) else None
        valid_reserves = all(type(value) in (int, float) and 0 <= value < 2**53 and value == int(value)
                             for value in (ordinary, selected))
        reserve = int(selected) if valid_reserves else None
        enabled = compaction.get('enabled', True) is not False
        self.value = dict(model=model_id, window=window, max_tokens=as_int(model.get('maxTokens')),
                          compaction=enabled, reserve=reserve,
                          threshold=window-reserve if enabled and window and reserve is not None else None)
        return self.value


# ---------------------------------------------------------------- Windows: memory, CPU, processes

if WINDOWS:
    class _MemoryStatus(ctypes.Structure):
        _fields_ = [('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD),
                    ('ullTotalPhys', c_ulonglong), ('ullAvailPhys', c_ulonglong),
                    ('ullTotalPageFile', c_ulonglong), ('ullAvailPageFile', c_ulonglong),
                    ('ullTotalVirtual', c_ulonglong), ('ullAvailVirtual', c_ulonglong),
                    ('ullAvailExtendedVirtual', c_ulonglong)]

    class _PerformanceInformation(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('CommitTotal', c_size_t), ('CommitLimit', c_size_t),
                    ('CommitPeak', c_size_t), ('PhysicalTotal', c_size_t), ('PhysicalAvailable', c_size_t),
                    ('SystemCache', c_size_t), ('KernelTotal', c_size_t), ('KernelPaged', c_size_t),
                    ('KernelNonpaged', c_size_t), ('PageSize', c_size_t), ('HandleCount', wintypes.DWORD),
                    ('ProcessCount', wintypes.DWORD), ('ThreadCount', wintypes.DWORD)]

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', c_size_t), ('WorkingSetSize', c_size_t),
                    ('QuotaPeakPagedPoolUsage', c_size_t), ('QuotaPagedPoolUsage', c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', c_size_t), ('QuotaNonPagedPoolUsage', c_size_t),
                    ('PagefileUsage', c_size_t), ('PeakPagefileUsage', c_size_t), ('PrivateUsage', c_size_t)]

    class _UnicodeString(ctypes.Structure):
        _fields_ = [('Length', c_ushort), ('MaximumLength', c_ushort), ('Buffer', c_void_p)]

    class _ProcessEntry(ctypes.Structure):            # PROCESSENTRY32W
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', ctypes.c_wchar*260)]


def _filetime(value):
    return (value.dwHighDateTime << 32) | value.dwLowDateTime


class WindowsSystem:
    """Memory, commit, CPU and per-process facts through kernel32/iphlpapi/ntdll; nothing is installed."""

    def __init__(self):
        self.kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        self.iphlpapi = ctypes.WinDLL('iphlpapi')
        self.ntdll = ctypes.WinDLL('ntdll')
        self.shell32 = ctypes.WinDLL('shell32')
        k = self.kernel32
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, c_void_p, wintypes.DWORD]
        k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, c_void_p]
        k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)]*4
        k.LocalFree.argtypes = [c_void_p]
        self.ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, c_int, c_void_p, c_ulong, ctypes.POINTER(c_ulong)]
        self.ntdll.NtQueryInformationProcess.restype = ctypes.c_long
        self.shell32.CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(c_int)]
        self.shell32.CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
        self.iphlpapi.GetExtendedTcpTable.argtypes = [c_void_p, ctypes.POINTER(wintypes.DWORD), wintypes.BOOL, c_ulong, c_uint, c_ulong]
        self._cpu_last = None

    def memory(self):
        status = _MemoryStatus()
        status.dwLength = sizeof(status)
        self.kernel32.GlobalMemoryStatusEx(byref(status))
        perf = _PerformanceInformation()
        perf.cb = sizeof(perf)
        result = dict(ram_total=status.ullTotalPhys, ram_available=status.ullAvailPhys)
        if self.kernel32.K32GetPerformanceInfo(byref(perf), sizeof(perf)):
            page = perf.PageSize
            result.update(commit_total=perf.CommitTotal*page, commit_limit=perf.CommitLimit*page,
                          commit_peak=perf.CommitPeak*page)
        return result

    def cpu(self):
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        if not self.kernel32.GetSystemTimes(byref(idle), byref(kernel), byref(user)):
            return None
        sample = (_filetime(idle), _filetime(kernel), _filetime(user))
        last, self._cpu_last = self._cpu_last, sample
        if last is None:
            return None
        total = (sample[1]-last[1])+(sample[2]-last[2])          # kernel time includes idle time
        return None if total <= 0 else max(0.0, min(100.0, 100.0*(1-(sample[0]-last[0])/total)))

    def listening_pids(self, peer_port=None):
        """Listener PIDs or the server PID for a connected IPv4 loopback peer."""
        result = {}
        ambiguous = set()
        # MIB_TCPROW_OWNER_PID: state, local addr, local port @8, remote addr, remote port, pid @20 (24 bytes).
        # MIB_TCP6ROW_OWNER_PID: local addr[16], scope id, local port @20, remote addr[16], scope id, remote port,
        # state, pid @52 (56 bytes).
        for family, row_size, port_offset, pid_offset in ((socket.AF_INET, 24, 8, 20), (23, 56, 20, 52)):
            if peer_port and family != socket.AF_INET:
                continue
            table = 4 if peer_port else 3  # TCP_TABLE_OWNER_PID_CONNECTIONS or LISTENER
            size = wintypes.DWORD(0)
            self.iphlpapi.GetExtendedTcpTable(None, byref(size), False, family, table, 0)
            if not size.value:
                continue
            buffer = ctypes.create_string_buffer(size.value+4096)
            size.value += 4096
            if self.iphlpapi.GetExtendedTcpTable(buffer, byref(size), False, family, table, 0) != 0:
                continue
            raw = buffer.raw
            for index in range(int.from_bytes(raw[:4], 'little')):
                row = 4+index*row_size
                if peer_port and (raw[row+4:row+8] != socket.inet_aton('127.0.0.1') or
                                  raw[row+12:row+16] != socket.inet_aton('127.0.0.1') or
                                  int.from_bytes(raw[row+16:row+18], 'big') != peer_port):
                    continue
                port = socket.ntohs(int.from_bytes(raw[row+port_offset:row+port_offset+4], 'little') & 0xFFFF)
                pid = int.from_bytes(raw[row+pid_offset:row+pid_offset+4], 'little')
                if result.setdefault(port, pid) != pid:
                    ambiguous.add(port)
        return {port: pid for port, pid in result.items() if port not in ambiguous}

    def _memory_of(self, handle):
        counters = _ProcessMemoryCounters()
        counters.cb = sizeof(counters)
        if self.kernel32.K32GetProcessMemoryInfo(handle, byref(counters), sizeof(counters)):
            return dict(working_set=counters.WorkingSetSize, working_set_peak=counters.PeakWorkingSetSize,
                        private=counters.PrivateUsage)
        return {}

    def process(self, pid, details=False):
        """Memory of a process; with details also image name, creation time and command line."""
        handle = self.kernel32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return dict(pid=pid, name=None)
        try:
            info = dict(pid=pid, **self._memory_of(handle))
            if details:
                size = wintypes.DWORD(1024)
                name = ctypes.create_unicode_buffer(1024)
                info['name'] = os.path.basename(name.value) if self.kernel32.QueryFullProcessImageNameW(handle, 0, name, byref(size)) else None
                times = [wintypes.FILETIME() for _ in range(4)]
                if self.kernel32.GetProcessTimes(handle, *[byref(t) for t in times]):
                    info['created'] = (_filetime(times[0])-116444736000000000)/1e7
                info['argv'] = self._argv(handle)
            return info
        finally:
            self.kernel32.CloseHandle(handle)

    def _argv(self, handle):
        size = c_ulong(0)
        self.ntdll.NtQueryInformationProcess(handle, 60, None, 0, byref(size))     # ProcessCommandLineInformation
        if not size.value or size.value > 1 << 20:
            return None
        buffer = ctypes.create_string_buffer(size.value)
        if self.ntdll.NtQueryInformationProcess(handle, 60, buffer, size, byref(size)) != 0:
            return None
        text = _UnicodeString.from_buffer(buffer)
        if not text.Buffer or not text.Length:
            return None
        line = ctypes.wstring_at(text.Buffer, text.Length//2)
        count = c_int(0)
        argv = self.shell32.CommandLineToArgvW(line, byref(count))
        if not argv:
            return None
        try:
            return [argv[i] for i in range(count.value)]
        finally:
            self.kernel32.LocalFree(argv)

    def own(self):
        return self._memory_of(self.kernel32.GetCurrentProcess())

    def process_table(self):
        """{pid: (parent pid, image file name)} of every process (one Toolhelp snapshot, a few milliseconds)."""
        snapshot = self.kernel32.CreateToolhelp32Snapshot(2, 0)                  # TH32CS_SNAPPROCESS
        if not snapshot or snapshot == c_void_p(-1).value:
            return {}
        try:
            entry = _ProcessEntry()
            entry.dwSize = sizeof(entry)
            table = {}
            more = self.kernel32.Process32FirstW(snapshot, byref(entry))
            while more:
                table[entry.th32ProcessID] = (entry.th32ParentProcessID, entry.szExeFile)
                more = self.kernel32.Process32NextW(snapshot, byref(entry))
            return table
        finally:
            self.kernel32.CloseHandle(snapshot)

    def image_name(self, pid, full=False):
        """File name of a process image, or None (no access, or the process is gone)."""
        handle = self.kernel32.OpenProcess(0x1000, False, pid)            # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            size = wintypes.DWORD(1024)
            name = ctypes.create_unicode_buffer(1024)
            if self.kernel32.QueryFullProcessImageNameW(handle, 0, name, byref(size)):
                return name.value if full else os.path.basename(name.value)
            return None
        finally:
            self.kernel32.CloseHandle(handle)


def log_file_from_argv(argv):
    """The --log-file argument of a llama-server command line, if any."""
    for index, arg in enumerate(argv or []):
        if arg == '--log-file' and index+1 < len(argv):
            return os.path.normpath(argv[index+1])
        if arg.startswith('--log-file='):
            return os.path.normpath(arg.split('=', 1)[1])
    return None


# ---------------------------------------------------------------- Windows: GPU memory counters (WDDM)

if WINDOWS:
    class _FmtValue(ctypes.Structure):
        _fields_ = [('CStatus', wintypes.DWORD), ('largeValue', c_longlong)]

    class _FmtItem(ctypes.Structure):
        _fields_ = [('szName', c_wchar_p), ('FmtValue', _FmtValue)]


class GpuMemoryCounters:
    """Dedicated and shared GPU memory per adapter and per process from the 'GPU ... Memory' counters."""

    PATHS = dict(adapter_dedicated='\\GPU Adapter Memory(*)\\Dedicated Usage',
                 adapter_shared='\\GPU Adapter Memory(*)\\Shared Usage',
                 process_dedicated='\\GPU Process Memory(*)\\Dedicated Usage',
                 process_shared='\\GPU Process Memory(*)\\Shared Usage')

    def __init__(self):
        self.pdh = ctypes.WinDLL('pdh')
        self.query = c_void_p()
        if self.pdh.PdhOpenQueryW(None, None, byref(self.query)) != 0:
            raise OSError('PdhOpenQuery failed')
        self.counters = {}
        for key, path in self.PATHS.items():
            handle = c_void_p()
            if self.pdh.PdhAddEnglishCounterW(self.query, c_wchar_p(path), None, byref(handle)) == 0:
                self.counters[key] = handle
        if not self.counters:
            raise OSError('GPU memory counters are not available')
        self.buffer = ctypes.create_string_buffer(64*1024)
        self.pdh.PdhCollectQueryData(self.query)

    def _array(self, handle):
        size, count = wintypes.DWORD(len(self.buffer)), wintypes.DWORD(0)
        status = self.pdh.PdhGetFormattedCounterArrayW(handle, 0x400, byref(size), byref(count), self.buffer) & 0xFFFFFFFF
        if status == 0x800007D2:                                          # PDH_MORE_DATA: grow once
            self.buffer = ctypes.create_string_buffer(size.value+4096)
            size = wintypes.DWORD(len(self.buffer))
            status = self.pdh.PdhGetFormattedCounterArrayW(handle, 0x400, byref(size), byref(count), self.buffer) & 0xFFFFFFFF
        if status != 0:
            return {}
        items = ctypes.cast(self.buffer, ctypes.POINTER(_FmtItem))
        return {items[i].szName: items[i].FmtValue.largeValue for i in range(count.value) if items[i].FmtValue.CStatus in (0, 1)}

    def sample(self):
        self.pdh.PdhCollectQueryData(self.query)
        processes = collections.defaultdict(lambda: dict(dedicated=0, shared=0))
        adapters = collections.defaultdict(lambda: dict(dedicated=0, shared=0))
        for key, handle in self.counters.items():
            scope, kind = key.split('_')
            for name, value in self._array(handle).items():
                if scope == 'process':
                    match = re.match(r'pid_(\d+)_', name or '')
                    if match:
                        processes[int(match.group(1))][kind] += value
                else:
                    match = re.match(r'(luid_0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)', name or '')
                    if match:
                        adapters[match.group(1)][kind] += value
        return dict(processes=dict(processes), adapters=dict(adapters))


if WINDOWS:
    class _FmtDouble(ctypes.Structure):
        _fields_ = [('CStatus', wintypes.DWORD), ('doubleValue', c_double)]

    class _FmtDoubleItem(ctypes.Structure):
        _fields_ = [('szName', c_wchar_p), ('FmtValue', _FmtDouble)]


class SensorCounters:
    """CPU temperature and CPU power from Windows performance counters; no driver, no admin rights.

    Temperature is an ACPI thermal zone ('Thermal Zone Information'). Windows does not say what a
    zone measures. On the development laptop (Ryzen AI 7 350) the single zone \\_TZ.TZ01 was checked
    with a CPU-only load step while the GPU idled at 10 W: 43 -> 100 °C within 12 s at 70 W CPU
    power, flat at 100 °C (the CPU's limit) while the power fell, back to 53 °C 8 s after the load
    ended. On other machines the zone may be something else; --cpu-temp-zone picks one by name and
    --no-cpu-sensors turns this off. Power comes from the 'Energy Meter' counters (mW).
    """

    PATHS = dict(zone='\\Thermal Zone Information(*)\\High Precision Temperature', energy='\\Energy Meter(*)\\Power')

    def __init__(self, zone=None):
        self.pdh = ctypes.WinDLL('pdh')
        self.query = c_void_p()
        if self.pdh.PdhOpenQueryW(None, None, byref(self.query)) != 0:
            raise OSError('PdhOpenQuery failed')
        self.counters = {}
        for key, path in self.PATHS.items():
            handle = c_void_p()
            if self.pdh.PdhAddEnglishCounterW(self.query, c_wchar_p(path), None, byref(handle)) == 0:
                self.counters[key] = handle
        if not self.counters:
            raise OSError('no thermal zone or energy meter counters')
        self.wanted = (zone or '').lower()
        self.buffer = ctypes.create_string_buffer(16*1024)
        self.pdh.PdhCollectQueryData(self.query)

    def _array(self, key):
        handle = self.counters.get(key)
        if handle is None:
            return {}
        size, count = wintypes.DWORD(len(self.buffer)), wintypes.DWORD(0)
        status = self.pdh.PdhGetFormattedCounterArrayW(handle, 0x200, byref(size), byref(count), self.buffer) & 0xFFFFFFFF
        if status == 0x800007D2:                                          # PDH_MORE_DATA: grow once
            self.buffer = ctypes.create_string_buffer(size.value+4096)
            size = wintypes.DWORD(len(self.buffer))
            status = self.pdh.PdhGetFormattedCounterArrayW(handle, 0x200, byref(size), byref(count), self.buffer) & 0xFFFFFFFF
        if status != 0:
            return {}
        items = ctypes.cast(self.buffer, ctypes.POINTER(_FmtDoubleItem))
        return {items[i].szName or '': items[i].FmtValue.doubleValue for i in range(count.value)
                if items[i].FmtValue.CStatus in (0, 1)}

    def sample(self):
        self.pdh.PdhCollectQueryData(self.query)
        return cpu_sensors(self._array('zone'), self._array('energy'), self.wanted)


def cpu_sensors(zones, meters, wanted=''):
    """Pick the CPU temperature (°C) and CPU power (W) from raw counter instances; None when not unambiguous."""
    result = dict(cpu_temp=None, cpu_power=None, zone=None, zones=sorted(zones))
    chosen = [name for name in zones if wanted and wanted in name.lower()] if wanted else list(zones)
    if len(chosen) == 1 and zones[chosen[0]] > 0:
        result.update(cpu_temp=zones[chosen[0]]/10-273.15, zone=chosen[0])   # tenths of a kelvin
    if 'CPU Power' in meters:                                                 # AMD: one meter for the CPU cores
        result['cpu_power'] = meters['CPU Power']/1000
    else:
        packages = [value for name, value in meters.items() if re.fullmatch(r'RAPL_Package\d+_PKG', name)]
        if packages:
            result['cpu_power'] = sum(packages)/1000
    return result


# ---------------------------------------------------------------- NVIDIA GPUs (NVML)

class _NvmlMemory(ctypes.Structure):
    _fields_ = [('total', c_ulonglong), ('free', c_ulonglong), ('used', c_ulonglong)]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [('gpu', c_uint), ('memory', c_uint)]


THROTTLE = {0x4: 'power cap', 0x8: 'hw slowdown', 0x20: 'thermal (sw)', 0x40: 'thermal (hw)', 0x80: 'power brake'}


class Nvml:
    def __init__(self):
        candidates = [os.path.join(os.environ.get('SystemRoot', 'C:\\Windows'), 'System32', 'nvml.dll'),
                      os.path.join(os.environ.get('ProgramFiles', 'C:\\Program Files'), 'NVIDIA Corporation', 'NVSMI', 'nvml.dll'),
                      'libnvidia-ml.so.1']
        self.lib = None
        for path in candidates:
            try:
                self.lib = (ctypes.WinDLL if WINDOWS else ctypes.CDLL)(path)
                break
            except OSError:
                continue
        if self.lib is None:
            raise OSError('NVML not found (no NVIDIA driver)')
        if self.lib.nvmlInit_v2() != 0:
            raise OSError('nvmlInit failed')
        count = c_uint()
        self.lib.nvmlDeviceGetCount_v2(byref(count))
        self.handles, self.names, self.slowdown, self.limits = [], [], [], []
        for index in range(count.value):
            handle = c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(index, byref(handle)) == 0:
                self.handles.append(handle)
        for handle in self.handles:
            name = ctypes.create_string_buffer(96)
            self.lib.nvmlDeviceGetName(handle, name, 96)
            self.names.append(name.value.decode(errors='replace'))
            self.slowdown.append(self._uint(self.lib.nvmlDeviceGetTemperatureThreshold, handle, 1))
            # The device's own limits: the temperature it currently regulates to (GPS) and its maximum operating one.
            self.limits.append((self._uint(self.lib.nvmlDeviceGetTemperatureThreshold, handle, 7),
                                self._uint(self.lib.nvmlDeviceGetTemperatureThreshold, handle, 3)))
        self.throughput = getattr(self.lib, 'nvmlDeviceGetPcieThroughput', None)
        self.reasons = getattr(self.lib, 'nvmlDeviceGetCurrentClocksEventReasons', None) or \
            getattr(self.lib, 'nvmlDeviceGetCurrentClocksThrottleReasons', None)

    def _uint(self, function, handle, *args):
        value = c_uint()
        try:
            return value.value if function(handle, *args, byref(value)) == 0 else None
        except (AttributeError, OSError):
            return None

    def sample(self):
        result = []
        for index, handle in enumerate(self.handles):
            memory, utilization = _NvmlMemory(), _NvmlUtilization()
            have_memory = self.lib.nvmlDeviceGetMemoryInfo(handle, byref(memory)) == 0
            have_util = self.lib.nvmlDeviceGetUtilizationRates(handle, byref(utilization)) == 0
            power = self._uint(self.lib.nvmlDeviceGetPowerUsage, handle)
            limit = self._uint(self.lib.nvmlDeviceGetEnforcedPowerLimit, handle)
            reasons = None
            if self.reasons is not None:
                mask = c_ulonglong()
                if self.reasons(handle, byref(mask)) == 0:
                    reasons = mask.value
            result.append(dict(index=index, name=self.names[index],
                vram_total=memory.total if have_memory else None, vram_used=memory.used if have_memory else None,
                util=utilization.gpu if have_util else None, temperature=self._uint(self.lib.nvmlDeviceGetTemperature, handle, 0),
                # NVML's `utilization.memory`: the share of its sample period in which the GPU's own memory was
                # read or written. A share of time, not a bandwidth. The overview does not show it (`flow_rows`
                # says why); it comes with the call that returns `util`, so keeping it costs no call.
                mem_busy=utilization.memory if have_util else None,
                power=None if power is None else power/1000, power_limit=None if limit is None else limit/1000,
                clock_sm=self._uint(self.lib.nvmlDeviceGetClockInfo, handle, 1), slowdown=self.slowdown[index],
                temp_target=self.limits[index][0], temp_max=self.limits[index][1],
                throttle=None if reasons is None else [text for bit, text in THROTTLE.items() if reasons & bit]))
        return result

    def pcie(self):
        """{gpu index: (rx, tx)} in bytes per second, seen from the GPU: rx is host to GPU.

        The driver measures a 20 ms window per call, so single values scatter widely (in a 20 s
        series 1.3 to 21.9 GB/s around a mean of 6.3); only an average over several calls is
        meaningful. Each call blocks for about 30 ms without using CPU time.
        """
        result = {}
        if self.throughput is None:
            return result
        for index, handle in enumerate(self.handles):
            tx, rx = self._uint(self.throughput, handle, 0), self._uint(self.throughput, handle, 1)
            if tx is not None and rx is not None:
                result[index] = (rx*1000, tx*1000)                   # NVML reports KB/s
        return result


# ---------------------------------------------------------------- monitor: state, peaks, events, threads

STRATA_NAMES = r'(?:strata(?:-poly|-nemochonk)?|polystrata|basalt)'
SERVER_IMAGES = re.compile(r'^(?:llama-server|ninfer-serve|gufo|' + STRATA_NAMES + r')(\.exe)?$', re.I)
PYTHON_ENGINES = re.compile('^' + STRATA_NAMES + r'(\.exe)?$', re.I)
PYTHON_IMAGES = re.compile(r'^pythonw?[0-9.]*(\.exe)?$', re.I)


def strata_engines(listeners, table):
    """{listener pid: (engine pid, engine image)} for Strata, PolyStrata and Basalt. Their HTTP server is a Python
    process that owns the port and runs the engine (strata.exe, strata-poly.exe, basalt.exe) as its child, which holds the
    model's memory; `table` is {pid: (parent pid, image)}."""
    result = {}
    for pid in listeners:
        name = (table.get(pid) or (None, None))[1]
        if not name or not PYTHON_IMAGES.match(name):
            continue
        children = [(child, image) for child, (parent, image) in table.items()
                    if parent == pid and PYTHON_ENGINES.fullmatch(image or '')]
        if len(children) == 1:
            result[pid] = children[0]
    return result

def local_auth(system, pid, port, rule, worker=None):
    """Only a discovered local Windows server may receive this port's token.
    The listener and server side of the established connection must match."""
    def headers(sock):
        try:
            peer = sock.getpeername()
            if peer[0] != '127.0.0.1' or peer[1] != port:
                return None
            path = system.image_name(pid, full=True)
            if not path or os.path.normcase(path) != os.path.normcase(rule['executable']):
                return None
            if system.listening_pids(peer_port=sock.getsockname()[1]).get(port) != pid:
                return None
            ports = system.listening_pids()
            if {p for p, owner in ports.items() if owner == pid} != {port}:
                return None
            if worker is not None:
                if strata_engines({pid}, system.process_table()).get(pid) != worker:
                    return None
            elif not SERVER_IMAGES.fullmatch(os.path.basename(path)):
                return None
            with open(os.path.expanduser(rule['key_file']), encoding='ascii') as stream:
                raw = stream.read(8194)
            key = raw.strip()
            if len(raw) <= 8193 and key and len(key) <= 8192 and key.isprintable():
                return {'Authorization': 'Bearer ' + key}
        except (OSError, ValueError):
            pass
        return None
    return headers


class Peak:
    """A session extreme with the time it was observed (snapshot values are shown separately)."""

    def __init__(self, lowest=False):
        self.lowest = lowest
        self.value = self.at = None

    def update(self, value, now):
        if value is None:
            return
        if self.value is None or (value < self.value if self.lowest else value > self.value):
            self.value, self.at = value, now


class Monitor:
    """Shared state. Telemetry threads write under the lock; the display reads a snapshot."""

    MACHINE_TASKS = dict(gpu=1.0, memory=1.0, sensors=1.0, pcie=1.0, own=1.0, wddm=2.0, process=2.0, ports=5.0, pi=30.0)
    SUSTAIN = 5.0                 # seconds at or above a temperature threshold before it counts as an episode
    RELEASE = 15.0                # seconds below it before the episode ends
    PCIE_WINDOW = 5               # samples in the moving average of the PCIe throughput

    def __init__(self, options):
        self.options = options
        self.inventory = getattr(options, 'inventory', None)
        self.hybrid_only = getattr(options, 'hybrid_only', False)
        self.hosts = []
        self.unknown = []
        self.overview_available = os.path.isfile(os.path.join(os.path.dirname(__file__), 'infrastructure.py'))
        probe_options = dict(discover=not options.no_discover, read_logs=not options.no_server_log,
                             include_gpu=not options.no_gpu, include_cpu_sensors=not options.no_cpu_sensors,
                             include_ollama=not options.no_ollama)
        if self.inventory:
            from infrastructure import RemoteHost
            self.hosts = [RemoteHost(host, LlamaCppSource, parse_prometheus, origin=self.inventory['local'],
                                     **probe_options) for host in self.inventory['hosts']]
        self.host_name = self.inventory['local'] if self.inventory else socket.gethostname()
        # On Linux this computer is read by the probe that serves the SSH hosts, started here without SSH: it knows
        # the engines, journals and GPU readings the direct view does not. It then stands for this computer in the
        # overview, once and first.
        self.local_probe = bool(getattr(options, 'local_probe', False)) and self.overview_available
        if self.local_probe:
            from infrastructure import RemoteHost
            self.hosts.insert(0, RemoteHost(dict(name=self.host_name, local=True, endpoints=[], discover_engine_logs=True,
                                                 discovery_keys=(self.inventory or {}).get('discovery_keys', {})),
                                            LlamaCppSource, parse_prometheus, **probe_options))
        self.host_trends = None
        if self.overview_available:
            from infrastructure import HostTrends
            self.host_trends = HostTrends()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads = []
        self.started = time.monotonic()
        self.events = collections.deque(maxlen=60)
        self.interval = options.interval/1000
        self.sources = []
        for index, url in enumerate(options.llamacpp_url):
            log = options.server_log.get(index) or options.server_log.get(urllib.parse.urlsplit(url).port)
            self.sources.append(LlamaCppSource(url, self.interval, log, self.event))
        self.sources += [OllamaSource(url, 2.0, self.event) for url in options.ollama_url]
        # Sources from the built-in default list, as opposed to URLs the user gave: see `quiet` in snapshot().
        self.default_sources = {id(source) for source in self.sources
                                if getattr(options, 'default_ollama' if isinstance(source, OllamaSource) else 'default_llamacpp', False)}
        explicit_ports = {s.port for s in self.sources if id(s) not in self.default_sources and loopback_url(s.url)}
        # Do not send an anonymous default poll to a port awaiting owner verification.
        protected = {int(p) for p in (self.inventory or {}).get('discovery_keys', {})}
        self.sources = [s for s in self.sources if id(s) not in self.default_sources
                        or s.port not in explicit_ports | protected]
        self.default_sources.intersection_update(map(id, self.sources))
        self.reserved_ports = set()
        self.first_scan = threading.Event()
        if self.local_probe and not options.no_discover:
            self.hosts[0].local_ports = sorted(explicit_ports)
            self.hosts[0].on_listeners = self.local_listeners
        else:
            self.first_scan.set()
        self.seen_online = set()
        self.gpus, self.system, self.own, self.gpu_memory = [], {}, {}, {}
        self.processes = {}           # port -> process info
        self.pids = {}                # port -> pid
        self.engine_pids = {}         # port -> pid of the engine child that holds the memory (Strata), if any
        self.retired = {}             # port -> finished requests of a discovered server that has stopped
        self.engines = {}             # listener pid -> (engine pid, image) of Strata servers (machine thread only)
        self.util_series = collections.defaultdict(lambda: collections.deque(maxlen=SERIES))
        self.cpu_series = collections.deque(maxlen=SERIES)
        self.peaks = collections.defaultdict(Peak)
        self.lows = collections.defaultdict(lambda: Peak(lowest=True))
        self.temp_state = {}
        self.thermal = {}             # sensor key -> state of its temperature episodes
        self.event_keys = {}          # key -> the one event row that is replaced in place
        self.sensors = {}             # CPU temperature and power
        self.sensors_at = None
        self.pcie = collections.defaultdict(lambda: collections.deque(maxlen=self.PCIE_WINDOW))
        self.throttle_seen = {}
        self.above_warn = collections.defaultdict(float)
        self.last_gpu_at = None
        self.last_memory_at = None
        self.linux_cpu_sample = None
        self.linux_drm_sampler = None
        self.linux_drm_at = None
        self.linux_gpu_processes = []
        self.sensor_counters = None
        self.listener_names = {}      # pid -> image name of processes with a listening socket (machine thread only)
        self.pi = PiConfig(options.pi_agent_dir) if options.pi_agent_dir else None
        self.pi_value = None
        self.errors = {}              # devices that could not be opened: fixed for the session
        self.faults = {}              # polling thread or machine task -> its current run of failures
        self._own_last = None
        self.nvml = self.windows = self.counters = None

    def open_devices(self):
        if not self.options.no_gpu:
            try:
                self.nvml = Nvml()
            except (OSError, AttributeError) as error:
                self.errors['gpu'] = str(error)
        if WINDOWS:
            try:
                self.windows = WindowsSystem()
            except (OSError, AttributeError) as error:
                self.errors['system'] = str(error)
            if not self.options.no_gpu:
                try:
                    self.counters = GpuMemoryCounters()
                except (OSError, AttributeError) as error:
                    self.errors['gpu_counters'] = str(error)
            if not self.options.no_cpu_sensors:
                try:
                    self.sensor_counters = SensorCounters(self.options.cpu_temp_zone)
                except (OSError, AttributeError) as error:
                    self.errors['cpu_sensors'] = str(error)

    def event(self, now, level, text, key=None):
        """Add an event. With a key, the earlier event of that key is replaced: one row per subject."""
        if key is not None:
            old = self.event_keys.pop(key, None)
            if old in self.events:
                self.events.remove(old)
        entry = (now, level, text)
        self.events.appendleft(entry)
        if key is not None:
            self.event_keys[key] = entry

    def fault(self, now, label, error):
        """A poll or machine task raised (lock held). Shown with its time while it lasts; a different error
        of the same source closes the earlier run first."""
        text = f'{type(error).__name__}: {error}'
        fault = self.faults.get(label)
        if fault is not None and fault['text'] != text:
            self.recovered(now, label)
            fault = None
        if fault is None:
            fault = self.faults[label] = dict(text=text, first=now, last=now, count=0)
        fault['last'] = now
        fault['count'] += 1

    def recovered(self, now, label):
        """The source or task ran without error again (lock held): its run of failures moves to the event log."""
        fault = self.faults.pop(label, None)
        if fault is None:
            return
        times = 'once' if fault['count'] == 1 else f"{fault['count']}× in {duration(fault['last']-fault['first'])}"
        self.event(now, 'warn', f"{label}: {fault['text']} ({times}), working again")

    def limits(self, gpu):
        """(warn, alarm, from_device) for a GPU: its own regulation target and maximum unless set by option."""
        warn, alarm = self.options.temp_warn, self.options.temp_alarm
        target, highest = gpu.get('temp_target'), gpu.get('temp_max')
        device = warn is None and alarm is None and bool(target)
        warn = warn if warn is not None else target or 80
        alarm = alarm if alarm is not None else (highest if highest and highest > warn else warn+5)
        return warn, alarm, device

    def _thermal(self, now, key, label, temp, warn, alarm):
        """Temperature episodes instead of threshold crossings: this GPU's reading follows its power within a
        second (up to 13 °C per second measured), so single crossings are load changes, not heat build-up.
        An episode starts after SUSTAIN seconds at or above `warn` and ends after RELEASE seconds below it.
        All episodes of one sensor share one event row. Returns the level: 0 none, 1 warning, 2 alarm."""
        state = self.thermal.setdefault(key, dict(level=0, above=None, below=None, start=None, peak=None,
                                                  count=0, total=0.0, highest=None))
        if temp is None:
            return state['level']
        if temp >= warn:
            state['below'] = None
            state['above'] = now if state['above'] is None else state['above']
            state['peak'] = temp if state['peak'] is None else max(state['peak'], temp)
            level = 2 if temp >= alarm else 1
            if state['level'] == 0 and now-state['above'] >= self.SUSTAIN:
                state.update(level=level, start=state['above'], count=state['count']+1)
            elif state['level']:
                level = max(level, state['level'])
            if state['level'] and (level > state['level'] or state.get('announced') != state['count']):
                state.update(level=level, announced=state['count'])
                again = f" · episode {state['count']}" if state['count'] > 1 else ''
                self.event(now, 'alarm' if level == 2 else 'warn',
                           f"{label} at or above {alarm if level == 2 else warn}°C{again}", key=f'thermal:{key}')
        elif state['level'] == 0:
            state['above'] = state['peak'] = None              # a short excursion: not an episode
        else:
            state['below'] = now if state['below'] is None else state['below']
            if now-state['below'] >= self.RELEASE:
                state['total'] += state['below']-state['start']
                state['highest'] = state['peak'] if state['highest'] is None else max(state['highest'], state['peak'])
                times = f"{state['count']} times, " if state['count'] > 1 else ''
                self.event(now, 'info', f"{label} was ≥ {warn}°C {times}{duration(state['total'])} in total, peak {state['highest']}°C",
                           key=f'thermal:{key}')
                state.update(level=0, above=None, below=None, start=None, peak=None)
        return state['level']

    # -- machine telemetry (also fed by the demo and by tests)

    def apply_gpus(self, now, gpus):
        dt = 0.0 if self.last_gpu_at is None else min(5.0, now-self.last_gpu_at)
        self.last_gpu_at = now
        for gpu in gpus:
            index, temp = gpu['index'], gpu.get('temperature')
            warn, alarm, _ = self.limits(gpu)
            self.util_series[index].append(gpu.get('util'))
            self.peaks[f'temp{index}'].update(temp, now)
            self.peaks[f'power{index}'].update(gpu.get('power'), now)
            self.peaks[f'vram{index}'].update(gpu.get('vram_used'), now)
            if temp is None:
                continue
            if temp >= warn:
                self.above_warn[index] += dt
            self.temp_state[index] = self._thermal(now, f'gpu{index}', f'GPU {index}', temp, warn, alarm)
            for reason in gpu.get('throttle') or []:
                if reason == 'power cap':
                    continue
                if now-self.throttle_seen.get((index, reason), -1e9) > 300:
                    self.event(now, 'warn', f'GPU {index} clocks reduced: {reason} at {temp}°C')
                self.throttle_seen[(index, reason)] = now
        self.gpus = gpus

    def apply_sensors(self, now, sample):
        """CPU temperature and power (see SensorCounters)."""
        self.sensors = dict(sample)
        self.sensors_at = now
        temp = sample.get('cpu_temp')
        self.peaks['cpu_temp'].update(None if temp is None else int(round(temp)), now)
        self.peaks['cpu_power'].update(sample.get('cpu_power'), now)
        if temp is not None:
            self.temp_state['cpu'] = self._thermal(now, 'cpu', 'CPU', int(round(temp)),
                                                   self.options.cpu_temp_warn, self.options.cpu_temp_alarm)

    def apply_pcie(self, now, sample):
        for index, pair in sample.items():
            self.pcie[index].append(pair)

    def apply_memory(self, now, memory, cpu):
        self.last_memory_at = now
        self.system = dict(memory, cpu=cpu)
        self.cpu_series.append(cpu)
        self.lows['ram_available'].update(memory.get('ram_available'), now)
        self.peaks['commit'].update(memory.get('commit_total'), now)
        limit, total = memory.get('commit_limit'), memory.get('commit_total')
        if limit and total:
            high = total/limit >= 0.9
            if high and not self.temp_state.get('commit'):
                self.event(now, 'warn', f'commit {gib(total)} of {gib(limit)} GiB (≥ 90 %)')
            self.temp_state['commit'] = high

    def apply_wddm(self, now, sample):
        self.gpu_memory = sample
        adapters = sample.get('adapters') or {}
        adapter = max(adapters.values(), key=lambda a: a['dedicated'], default=None)
        if adapter:
            self.peaks['shared'].update(adapter['shared'], now)
        for port, pid in self.pids.items():
            usage = (sample.get('processes') or {}).get(self.engine_pids.get(port) or pid)
            if usage:
                self.peaks[f'proc_shared{port}'].update(usage['shared'], now)

    def apply_ports(self, now, ports, describe=None, engines=None):
        """Map server ports to processes; a different process on a known port is a server restart. For a Strata
        server (`engines`: listener pid -> (engine pid, image)) the process shown is its engine child; a new
        engine under the same listener (Strata restarts or unloads it) is not a server restart."""
        for source in self.sources:
            if not loopback_url(source.url):
                continue
            pid = ports.get(source.port)
            if pid is not None:
                source.forwarded = (self.listener_names.get(pid) or '').lower() == 'ssh.exe'
            if getattr(source, 'forwarded', False):
                pid = None
            old = self.pids.get(source.port)
            engine = ((engines or {}).get(pid) or (None, None))[0] if pid is not None else None
            if pid == old and (pid is None or engine == self.engine_pids.get(source.port)):
                continue
            if pid is None:
                self.pids.pop(source.port, None)
                self.engine_pids.pop(source.port, None)
                self.processes.pop(source.port, None)
                continue
            target = engine or pid
            info = describe(target) if describe else dict(pid=target)
            self.pids[source.port] = pid
            self.engine_pids[source.port] = engine
            self.processes[source.port] = info
            for key in [k for k in self.peaks if k.endswith(str(source.port)) and k.startswith('proc')]:
                del self.peaks[key]
            if isinstance(source, LlamaCppSource):
                flags = (info or {}).get('argv') or []
                source.draft_mode = next((arg[2:].upper() for arg in flags
                                          if re.fullmatch(r'--(?:dmtp|dflash)\d*', arg)), None)
                source.pressure_log = source.ram_reports = None
                if (not self.options.no_server_log and engine and
                        str(info.get('name') or '').lower() in ('strata-poly', 'strata-poly.exe')):
                    path = (self.options.server_log.get(source.port) or source.log_manual
                            or poly_run_log((describe(pid) or {}).get('argv') if describe else None))
                    if path:
                        source.pressure_log = PolyPressureLog(path)
                        source.pressure_event = lambda at, level, text, port=source.port: self.event(
                            at, level, text, key=('poly-ram', port))
                        source.next_pressure = 0.0
            if pid == old:
                if isinstance(source, LlamaCppSource):
                    # The controller can swap models without dropping its socket.
                    source._restart(now)
                continue
            if old is not None and isinstance(source, LlamaCppSource):
                source.on_process_change(now, old, pid)
            if isinstance(source, LlamaCppSource) and not source.log_manual and not self.options.no_server_log:
                path = log_file_from_argv(info.get('argv'))
                if path:
                    base = None
                    if info.get('created'):
                        base = info['created']-(time.time()-time.monotonic())
                    source.set_log(path, base)

    def apply_process(self, now, port, info):
        known = self.processes.get(port)
        if known is None or known.get('pid') != info.get('pid'):
            return
        known.update({k: v for k, v in info.items() if v is not None})
        self.peaks[f'proc_private{port}'].update(info.get('private'), now)
        self.peaks[f'proc_ws{port}'].update(info.get('working_set'), now)

    def apply_own(self, now, cpu_seconds, memory):
        last, self._own_last = self._own_last, (now, cpu_seconds)
        if last and now > last[0]:
            self.own = dict(memory, cpu=100.0*(cpu_seconds-last[1])/(now-last[0])/CPUS)
        else:
            self.own = dict(memory, cpu=None)

    # -- threads

    def start(self):
        if not self.hybrid_only:
            self.open_devices()
            self.start_sources(self.sources)
        for host in self.hosts:
            thread = threading.Thread(target=host.run, args=(self.stop,), daemon=True)
            self.threads.append(thread)
            thread.start()
        if self.hybrid_only:
            return
        machine = threading.Thread(target=self._machine_loop, name='machine', daemon=True)
        self.threads.append(machine)
        machine.start()

    def start_sources(self, sources):
        for source in sources:
            thread = threading.Thread(target=self._source_loop, args=(source,), name=source.label, daemon=True)
            self.threads.append(thread)
            thread.start()

    def shutdown(self, timeout=1.0):
        self.stop.set()
        self.first_scan.set()
        for host in self.hosts:
            host.close()
        for source in self.sources:
            source.client.close()
        deadline = time.monotonic()+timeout
        for thread in self.threads:
            thread.join(max(0.0, deadline-time.monotonic()))
        # A blocked /slots read can outlast the shutdown deadline. Do not leave a follower behind.
        for source in self.sources:
            reader = getattr(source, 'probe_log', None)
            follower = reader.journal if reader else None
            if follower is not None and follower.poll() is None:
                follower.kill()

    def local_listeners(self, now, data):
        # One local ss scan drives both collectors. Failed scans leave the previous owners intact.
        if data['available'] and not self.stop.is_set():
            listeners = data['direct']
            ports = {port: pid for port, _, _, pid in listeners}
            names = {pid: process for _, _, process, pid in listeners}
            addresses = {port: address for port, address, _, _ in listeners}
            with self.lock:
                # A known engine can also use a default port intended for a different adapter.
                self.reserved_ports = set(data['reserved']) | {
                    s.port for s in self.sources if id(s) in self.default_sources and s.port in ports
                    and (names[ports[s.port]] == 'ollama') != isinstance(s, OllamaSource)}
                added = self.discover(now, ports, names, addresses=addresses)
                self.apply_ports(now, ports, lambda pid: dict(pid=pid, name=names[pid]))
            self.start_sources(added)
        self.first_scan.set()

    def discover(self, now, ports, names, engines=None, addresses=None):
        """Find inference servers by their process: every known server image that listens on a TCP port gets a
        source, so the port need not be configured (it changes between launch scripts). A Python process that
        runs a Strata engine as its child counts as a server too (`engines`, see strata_engines). A discovered
        source is dropped again once its server is gone. `ports` is {port: pid}, `names` {pid: image name};
        returns the sources added."""
        owners = collections.Counter(ports.values())
        engines = engines or {}
        rules = (self.inventory or {}).get('discovery_keys', {})

        def server(pid, port):
            name = names.get(pid)
            if owners[pid] != 1 and (pid in engines or str(port) in rules):
                return False
            return (bool(name and SERVER_IMAGES.fullmatch(name)) or pid in engines
                    or (not self.options.no_ollama and (name or '').lower() in ('ollama', 'ollama.exe')))

        for source in [s for s in self.sources if getattr(s, 'discovered', False)]:
            owner = ports.get(source.port)
            if owner is None and source.state != 'offline' and not self.local_probe:
                continue                       # one listener snapshot can miss a restarting process
            if (server(owner, source.port) and getattr(source, 'listener_pid', None) == owner
                    and getattr(source, 'auth_worker', None) in (None, engines.get(owner))):
                continue
            source.retired = True
            # Its finished requests stay listed (a stopped local server keeps its history for hours) until a server on
            # the same port takes them over. Only the last three stopped servers are kept.
            view = source.view(now)
            rows = [row for row in view.get('history') or [] if row.get('end') is not None]
            if rows:
                self.retired.pop(source.port, None)
                self.retired[source.port] = dict(label=view['label'], port=source.port,
                                                 engine=getattr(source, 'last_engine', None) or view.get('engine') or view['kind'],
                                                 model=view.get('model'), model_file=view.get('model_file'), history=rows,
                                                 stopped=time.time())
                while len(self.retired) > 3:
                    self.retired.pop(next(iter(self.retired)))
            self.sources.remove(source)
            self.pids.pop(source.port, None)
            self.engine_pids.pop(source.port, None)
            self.processes.pop(source.port, None)
        covered = {source.port for source in self.sources if loopback_url(source.url)
                   and not (id(source) in self.default_sources and source.port in self.reserved_ports)}
        added = []
        for port, pid in sorted(ports.items()):
            if port in covered or not server(pid, port):
                continue
            address = (addresses or {}).get(port, '127.0.0.1')
            url = f'http://[{address}]:{port}' if ':' in address else f'http://{address}:{port}'
            if (names.get(pid) or '').lower() in ('ollama', 'ollama.exe'):
                source = OllamaSource(url, 2.0, self.event)
            else:
                source = LlamaCppSource(url, self.interval, None, self.event)
            rule = rules.get(str(port))
            if rule and self.windows and isinstance(source, LlamaCppSource):
                source.auth_worker = engines.get(pid)
                source.client.auth = local_auth(self.windows, pid, port, rule, source.auth_worker)
            source.discovered = True
            source.listener_pid = pid
            old = self.retired.pop(port, None)
            if old and hasattr(source, 'history'):
                source.history.extend(old['history'])          # the new server on this port carries the earlier rows
                source.adapter.count = max((r['task'] for r in source.history if type(r.get('task')) is int), default=0)
            self.sources.append(source)
            covered.add(port)
            added.append(source)
            name = f'{engines[pid][1]} ({names.get(pid)})' if pid in engines else names.get(pid)
            self.event(now, 'info', f'found {name} listening on :{port}')
        return added

    def _source_loop(self, source):
        """One thread per server: a closed localhost port costs Windows about two seconds per connect."""
        default = id(source) in self.default_sources
        if default:
            # A Gufo listener can occupy a built-in port. Give the local probe first refusal.
            self.first_scan.wait(2.5)
        reader = None
        if (self.local_probe and isinstance(source, LlamaCppSource) and loopback_url(source.url)
                and not self.options.no_discover and not self.options.no_server_log and not source.log_manual):
            from host_probe import EngineLog
            reader = EngineLog(source.port)
            source.probe_log = reader
        while not self.stop.is_set() and not getattr(source, 'retired', False):
            if default and source.port in self.reserved_ports:
                if reader:
                    reader.close()
                if source.state != 'unknown':
                    source.client.close()
                    with self.lock:
                        if isinstance(source, LlamaCppSource):
                            source._restart(time.monotonic())
                        else:
                            source.models = []
                        source.state = 'unknown'
                self.stop.wait(.5)
                continue
            began = time.monotonic()
            try:
                raw = source.fetch(began)
                if self.stop.is_set() or getattr(source, 'retired', False):
                    break
                if reader:
                    owner = self.processes.get(source.port) or {}
                    online = (owner.get('name') == 'llama-server' and raw['slots'][0] == 200
                              and not any(raw.get(k, (None,))[0] in (401, 403) for k in ('props', 'metrics')))
                    raw['engine_log'] = reader.sample(online)
                with self.lock:
                    source.interval = self.interval if isinstance(source, LlamaCppSource) else source.interval
                    now = time.monotonic()
                    source.ingest(now, raw)
                    self.recovered(now, source.label)
            except Exception as error:          # never let one malformed reply end the polling thread
                with self.lock:
                    self.fault(time.monotonic(), source.label, error)
            self.stop.wait(max(0.05, source.next_poll(began)-time.monotonic()))
        if reader:
            reader.close()
        source.client.close()
        with self.lock:
            self.faults.pop(source.label, None)  # retired: nothing polls it any more

    def _machine_loop(self):
        due = {name: 0.0 for name in self.MACHINE_TASKS}
        while not self.stop.is_set():
            now = time.monotonic()
            for name, period in self.MACHINE_TASKS.items():
                if now >= due[name]:
                    due[name] = now+period
                    try:
                        self._machine_task(name, now)
                    except Exception as error:
                        with self.lock:
                            self.fault(time.monotonic(), name, error)
                    else:
                        if name in self.faults:
                            with self.lock:
                                self.recovered(time.monotonic(), name)
            self.stop.wait(max(0.02, min(due.values())-time.monotonic()))

    def _machine_task(self, name, now):
        if name == 'gpu' and self.nvml:
            gpus = self.nvml.sample()
            with self.lock:
                self.apply_gpus(now, gpus)
        elif name == 'memory' and self.windows:
            memory, cpu = self.windows.memory(), self.windows.cpu()
            with self.lock:
                self.apply_memory(now, memory, cpu)
        elif name == 'memory' and sys.platform.startswith('linux') and self.overview_available:
            from host_probe import GPUProcessSampler, hardware
            memory, self.linux_cpu_sample = hardware(self.linux_cpu_sample, include_gpu=not self.options.no_gpu,
                                                     include_cpu_sensors=not self.options.no_cpu_sensors)
            if not self.options.no_gpu and os.path.isdir('/dev/dri') and (self.linux_drm_at is None or now-self.linux_drm_at >= 3):
                if self.linux_drm_sampler is None:
                    self.linux_drm_sampler = GPUProcessSampler()
                self.linux_gpu_processes = self.linux_drm_sampler.sample(now)
                self.linux_drm_at = now
            memory['gpu_processes'] = self.linux_gpu_processes
            cpu = memory.pop('cpu')
            with self.lock:
                self.apply_memory(now, memory, cpu)
        elif name == 'sensors' and self.sensor_counters:
            sample = self.sensor_counters.sample()
            with self.lock:
                self.apply_sensors(now, sample)
        elif name == 'pcie' and self.nvml and not self.options.no_pcie:
            sample = self.nvml.pcie()                    # blocks about 60 ms; no lock held
            with self.lock:
                self.apply_pcie(now, sample)
        elif name == 'own':
            memory = self.windows.own() if self.windows else {}
            with self.lock:
                self.apply_own(now, time.process_time(), memory)
        elif name == 'wddm' and self.counters:
            sample = self.counters.sample()
            with self.lock:
                self.apply_wddm(now, sample)
        elif (name == 'ports' and sys.platform.startswith('linux') and self.overview_available
              and not self.local_probe and not self.options.no_discover):
            from host_probe import scan_listeners
            listeners = scan_listeners()
            ports = {port: pid for port, _, _, pid in listeners}
            names = {pid: process for _, _, process, pid in listeners}
            addresses = {port: address for port, address, _, _ in listeners}
            with self.lock:
                added = self.discover(now, ports, names, addresses=addresses)
                self.apply_ports(now, ports, lambda pid: dict(pid=pid, name=names[pid]))
            self.start_sources(added)
        elif name == 'ports' and self.windows:
            ports = self.windows.listening_pids()
            listeners = set(ports.values())
            for pid in listeners-set(self.listener_names):
                self.listener_names[pid] = self.windows.image_name(pid)
            for pid in set(self.listener_names)-listeners:
                del self.listener_names[pid]
            # A Strata server is a Python listener with a strata engine child: only then is the process list read.
            python = any(PYTHON_IMAGES.match(self.listener_names.get(pid) or '') for pid in listeners)
            table = self.windows.process_table() if python or not self.options.no_discover else {}
            unique = {pid for pid, count in collections.Counter(ports.values()).items() if count == 1}
            self.engines = strata_engines(unique, table) if python else {}
            if not self.options.no_discover and self.overview_available:
                from host_probe import ENGINE_HINT
                bound = {pid: port for port, pid in ports.items()}
                known = {child for child, _ in self.engines.values()}
                self.unknown = [(bound.get(pid), pid, image) for pid, (_, image) in table.items()
                                if pid not in known and image and ENGINE_HINT.search(image)
                                and not (pid in bound and SERVER_IMAGES.match(image))
                                and not image.lower().startswith('ollama')][:12]
            if not self.options.no_discover:
                with self.lock:
                    added = self.discover(now, ports, self.listener_names, self.engines)
                self.start_sources(added)
            with self.lock:
                known, known_engines = dict(self.pids), dict(self.engine_pids)
            targets = {}
            for port, pid in ports.items():
                engine = (self.engines.get(pid) or (None, None))[0]
                if port in {s.port for s in self.sources} and (known.get(port) != pid or known_engines.get(port) != engine):
                    targets[engine or pid] = None
                    if (engine and not self.options.no_server_log and
                            self.engines[pid][1].lower() in ('strata-poly', 'strata-poly.exe')):
                        targets[pid] = None          # config file location on the listening Python process
            details = {pid: self.windows.process(pid, details=True) for pid in targets}
            with self.lock:
                self.apply_ports(now, ports, lambda pid: details.get(pid) or dict(pid=pid), self.engines)
        elif name == 'process' and self.windows:
            with self.lock:
                targets = {port: self.engine_pids.get(port) or pid for port, pid in self.pids.items()}
            infos = {port: self.windows.process(pid) for port, pid in targets.items()}
            with self.lock:
                for port, info in infos.items():
                    self.apply_process(now, port, info)
        elif name == 'pi' and self.pi:
            value = self.pi.read()
            with self.lock:
                self.pi_value = value

    # -- snapshot for the display

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            visible = [s for s in self.sources if id(s) not in self.default_sources or s.port not in self.reserved_ports]
            servers = [source.view(now) for source in visible]
            for source, view in zip(visible, servers):
                view['local_machine'] = loopback_url(source.url) and not getattr(source, 'forwarded', False)
                if view['state'] in ('online', 'loading', 'access denied'):
                    self.seen_online.add(id(source))
                view['quiet'] = id(source) in self.default_sources and id(source) not in self.seen_online
            processes = {port: dict(info) for port, info in self.processes.items()}
            gpus = []
            for gpu in self.gpus:
                index = gpu['index']
                peak = self.peaks.get(f'temp{index}') or Peak()
                gpus.append(dict(gpu, util_series=list(self.util_series[index])[-40:], temp_peak=(peak.value, peak.at),
                                 power_peak=(self.peaks.get(f'power{index}') or Peak()).value,
                                 vram_peak=(self.peaks.get(f'vram{index}') or Peak()).value,
                                 temp_state=self.temp_state.get(index, 0), above_warn=self.above_warn.get(index, 0.0)))
                warn, alarm, device = self.limits(gpu)
                window = list(self.pcie.get(index) or [])
                gpus[-1].update(warn=warn, alarm=alarm, limits_from_device=device,
                                pcie=None if not window else (sum(p[0] for p in window)/len(window),
                                                              sum(p[1] for p in window)/len(window)),
                                pcie_seconds=len(window)*self.MACHINE_TASKS['pcie'])
            cpu_peak = self.peaks.get('cpu_temp') or Peak()
            cpu = dict(temp=self.sensors.get('cpu_temp'), power=self.sensors.get('cpu_power'), zone=self.sensors.get('zone'),
                       zones=list(self.sensors.get('zones') or []), temp_peak=(cpu_peak.value, cpu_peak.at),
                       power_peak=(self.peaks.get('cpu_power') or Peak()).value, temp_state=self.temp_state.get('cpu', 0),
                       warn=self.options.cpu_temp_warn, alarm=self.options.cpu_temp_alarm)
            for port, info in processes.items():
                info['private_peak'] = (self.peaks.get(f'proc_private{port}') or Peak()).value
                info['shared_peak'] = (self.peaks.get(f'proc_shared{port}') or Peak()).value
                usage = ((self.gpu_memory or {}).get('processes') or {}).get(info.get('pid'))
                if usage:
                    info['gpu_dedicated'], info['gpu_shared'] = usage['dedicated'], usage['shared']
            adapters = (self.gpu_memory or {}).get('adapters') or {}
            adapter = max(adapters.values(), key=lambda a: a['dedicated'], default=None)
            snap = dict(now=now, wall_offset=self.wall_offset(), started=self.started, gpus=gpus,
                        discover=not self.options.no_discover, unknown=self.unknown,
                        local_host=self.host_name if self.overview_available else None, overview_default=bool(self.inventory),
                        memory_at=self.last_memory_at, gpu_at=self.last_gpu_at, sensors_at=self.sensors_at, hosts=[],
                        system=dict(self.system), own=dict(self.own), processes=processes, servers=servers,
                        retired=[dict(r, history=list(r['history'])) for r in self.retired.values()],
                        adapter=dict(adapter) if adapter else None, shared_peak=(self.peaks.get('shared') or Peak()).value,
                        cpu_series=list(self.cpu_series)[-40:], ram_low=(self.lows['ram_available'].value, self.lows['ram_available'].at),
                        commit_peak_session=(self.peaks.get('commit') or Peak()).value,
                        events=list(self.events), errors=dict(self.errors), faults={k: dict(v) for k, v in self.faults.items()},
                        pi=self.pi_value, demo=isinstance(self, DemoMonitor),
                        cpu=cpu)
            if self.overview_available:
                from infrastructure import direct_hosts
                snap['hybrid_only'] = self.hybrid_only
                direct = [] if self.hybrid_only else direct_hosts(self.host_name, snap)
                hosts = [host.view(now) for host in self.hosts]
                if self.local_probe:
                    local = direct.pop(0)
                    host = hosts[0]
                    host['endpoints'] = local['endpoints'] + host['endpoints']
                    host.update(candidates=local['candidates'], discover=local['discover'])
                    if snap['gpu_at'] is not None and now - snap['gpu_at'] <= 15 and gpus:
                        hw = host['hardware']
                        host['hardware'] = dict(hw, gpus=list(hw.get('gpus', [])) + gpus)
                snap['hosts'] = (hosts + direct) if self.local_probe else (direct + hosts)
                self.host_trends.annotate(snap['hosts'], now)
            return snap

    def wall_offset(self):
        return time.time()-time.monotonic()

    def reset_peaks(self, now):
        with self.lock:
            self.peaks.clear()
            self.lows.clear()
            self.above_warn.clear()
            self.util_series.clear()
            self.cpu_series.clear()
            if self.host_trends is not None:
                self.host_trends.clear()
            for source in self.sources:
                if isinstance(source, LlamaCppSource):
                    source.gen_series.clear()
                    source.prompt_series.clear()
            self.event(now, 'info', 'peaks and graphs reset')


# ---------------------------------------------------------------- demo: a synthetic server through the real trackers

class DemoServer:
    """Synthetic llama.cpp slot: cached-prefix requests, 256-token prompt batches, ~15 tok/s decode.

    Produces /slots and /metrics data and server-log text, which go through the same parsing,
    tracking and rendering code as live data. Deterministic for a given seed.
    """

    def __init__(self, seed=7, origin=0.0):
        self.rng = random.Random(seed)
        self.origin = origin
        self.task = 4100
        self.occupancy = 30200
        self.requests = []
        self.totals = dict(prompt=0, prompt_s=0.0, cached=0, gen=0, gen_s=0.0)
        self.log_lines = []
        self._plan(origin+1.0)

    def _plan(self, start):
        new = self.rng.choice([180, 420, 828, 1450, 2600])
        cached = self.occupancy
        batch_s = 256/(80.0-cached/4000)
        batches = math.ceil(new/256)
        prefill_s = batches*batch_s
        output = self.rng.choice([60, 140, 260, 410])
        request = dict(task=self.task, start=start, cached=cached, new=new, input=cached+new, batch_s=batch_s,
                       prefill_end=start+prefill_s, output=output, rate=15.2+self.rng.random()*0.6, logged=set())
        request['end'] = request['prefill_end']+output/request['rate']
        request['next'] = request['end']+self.rng.choice([1.5, 3.0, 6.0])
        self.requests.append(request)
        self.task += self.rng.choice([60, 102, 140])

    def current(self, t):
        while self.requests[-1]['next'] <= t:
            done = self.requests[-1]
            self.occupancy = done['input']+done['output']-1
            self._plan(done['next'])
            if len(self.requests) > 4:
                self.requests.pop(0)
        for request in reversed(self.requests):
            if request['start'] <= t:
                return request
        return None

    def _log(self, request, t, text):
        offset = t-self.origin
        minutes, rest = divmod(offset, 60)
        stamp = f'{int(minutes)}.{int(rest):02d}.{int(rest*1000) % 1000:03d}.000'
        self.log_lines.append(f'{stamp} I slot  operator (): id  0 | task {request["task"]} | {text}')

    def _emit_log(self, request, t):
        logged = request['logged']
        if 'new' not in logged:
            logged.add('new')
            self._log(request, request['start'], f'new prompt, n_ctx_slot = 98304, n_keep = 0, task.n_tokens = {request["input"]}')
            self._log(request, request['start'], f'cached n_tokens = {request["cached"]}, memory_seq_rm [{request["cached"]}, end)')
        step = 3.0
        while request['start']+step*(len([k for k in logged if k.startswith('p')])+1) <= min(t, request['prefill_end']):
            k = len([k for k in logged if k.startswith('p')])+1
            logged.add(f'p{k}')
            at = request['start']+step*k
            done = min(request['new'], 256*int((at-request['start'])/request['batch_s']))
            self._log(request, at, f'prompt processing, n_tokens = {done:6d}, progress = 0.99, t = {at-request["start"]:6.2f} s / '
                      f'{done/(at-request["start"]):.2f} tokens per second')
        prompt_ms = (request['prefill_end']-request['start'])*1000
        if t >= request['prefill_end'] and 'sampler' not in logged:
            logged.add('sampler')
            self._log(request, request['prefill_end'], 'init sampler, took 3.80 ms')
            self.totals.update(prompt=self.totals['prompt']+request['new'], prompt_s=self.totals['prompt_s']+prompt_ms/1000)
        if t >= request['end'] and 'end' not in logged:
            logged.add('end')
            eval_ms = (request['end']-request['prefill_end'])*1000
            self._log(request, request['end'], f'prompt eval time = {prompt_ms:10.2f} ms / {request["new"]:5d} tokens')
            self._log(request, request['end'], f'       eval time = {eval_ms:10.2f} ms / {request["output"]:5d} tokens')
            self._log(request, request['end'], f'stop processing: n_tokens = {request["input"]+request["output"]-1}, truncated = 0')
            self.totals.update(gen=self.totals['gen']+request['output'], gen_s=self.totals['gen_s']+eval_ms/1000)

    def slots(self, t):
        """Like b12588: the batch in flight already counts in n_prompt_tokens, and a released slot
        reports zeros except n_prompt_tokens (prompt + output, the last sampled token not kept)."""
        request = self.current(t)
        if request is None:
            return [dict(id=0, n_ctx=98304, is_processing=False)]
        for old in self.requests:
            if old['start'] <= t:
                self._emit_log(old, t)
        if t >= request['end']:
            return [dict(id=0, n_ctx=98304, speculative=False, is_processing=False, id_task=request['task'],
                         n_prompt_tokens=request['input']+request['output']-1, n_prompt_tokens_processed=0,
                         n_prompt_tokens_cache=0, params=dict(n_predict=3072, max_tokens=3072),
                         next_token=[dict(has_next_token=False, n_remain=-1, n_decoded=0)])]
        if t < request['prefill_end']:
            processed = min(request['new'], 256*int((t-request['start'])/request['batch_s']))
            decoded, occupancy = 0, request['cached']+min(request['new'], processed+256)
        else:
            processed = request['new']
            decoded = min(request['output'], int((t-request['prefill_end'])*request['rate'])+1)
            occupancy = request['input']+decoded
        return [dict(id=0, n_ctx=98304, speculative=False, is_processing=True, id_task=request['task'],
                     n_prompt_tokens=occupancy, n_prompt_tokens_processed=processed,
                     n_prompt_tokens_cache=request['cached'], params=dict(n_predict=3072, max_tokens=3072),
                     next_token=[dict(has_next_token=True, n_remain=3072-decoded, n_decoded=decoded)])]

    def metrics(self):
        busy = 1
        return {'llamacpp:prompt_tokens_total': float(self.totals['prompt']), 'llamacpp:prompt_seconds_total': self.totals['prompt_s'],
                'llamacpp:prompt_tokens_cached_total': float(self.totals['cached']),
                'llamacpp:tokens_predicted_total': float(self.totals['gen']),
                'llamacpp:tokens_predicted_seconds_total': self.totals['gen_s'], 'llamacpp:requests_processing': float(busy),
                'llamacpp:requests_deferred': 0.0}

    def take_log(self):
        text, self.log_lines = '\n'.join(self.log_lines)+('\n' if self.log_lines else ''), []
        return text.encode()


class DemoMonitor(Monitor):
    """Monitor fed by DemoServer and synthetic machine data on a virtual clock."""

    def __init__(self, options):
        super().__init__(options)
        self.sources = [LlamaCppSource('http://127.0.0.1:8194', self.interval, None, self.event),
                        LlamaCppSource('http://127.0.0.1:8193', self.interval, None, self.event),
                        LlamaCppSource('http://127.0.0.1:8080', self.interval, None, self.event),
                        OllamaSource('http://127.0.0.1:11434', 2.0, self.event)]
        self.server = DemoServer(origin=-600.0)
        self.sources[0].log = LlamaLog('demo-server.log', base_time=-600.0)
        self.clock = self.started = -600.0
        self.real_origin = time.monotonic()
        self.virtual_shift = 0.0
        self.rng = random.Random(3)
        self.pids = {8194: 7348}
        self.processes = {8194: dict(pid=7348, name='llama-server.exe', working_set=int(13.9*GIB), private=int(11.2*GIB))}
        self.next = dict(slots=-600.0, gpu=-600.0, memory=-600.0, wddm=-600.0, offline=-600.0)
        self.cpu_heat = 55.0

    def open_devices(self):
        pass

    def wall_offset(self):
        return time.time()-self.virtual_now()

    def virtual_now(self):
        return time.monotonic()-self.real_origin+self.virtual_shift

    def advance(self, until):
        """Run the synthetic sources up to virtual time `until` in their own cadences."""
        while self.clock < until:
            t = self.clock = min(until, min(self.next.values()))
            with self.lock:
                if t >= self.next['slots']:
                    self.next['slots'] = t+self.interval
                    llama = self.sources[0]
                    raw = dict(at=t, slots=(200, self.server.slots(t), None), slots_received=t)
                    if t >= llama.next_metrics:
                        raw['metrics'] = (200, self.server.metrics(), None)
                    if llama.props is None or t >= llama.next_props:
                        raw['props'] = (200, dict(model_alias='example-model', model_ftype='IQ3_XXS - 3.0625 bpw', total_slots=1,
                                                  default_generation_settings=dict(n_ctx=98304), build_info='b12588-883286076'), None)
                    if t >= llama.next_log:
                        data = self.server.take_log()
                        raw['log'] = [(data, False)] if data else []
                    llama.ingest(t, raw)
                if t >= self.next['offline']:
                    self.next['offline'] = t+3.0
                    for source in self.sources[1:]:
                        key = 'ps' if isinstance(source, OllamaSource) else 'slots'
                        source.ingest(t, {key: (None, None, 'connection refused')})
                if t >= self.next['gpu']:
                    self.next['gpu'] = t+1.0
                    gpu = self._gpu(t)
                    self.apply_gpus(t, [gpu])
                    self.apply_own(t, 0.002*(t+600), dict(private=int(21.5*MIB), working_set=int(27.0*MIB)))
                    decoding = gpu['util'] < 60 and gpu['util'] > 10             # the demo's decode is the CPU-heavy phase
                    cpu_power = (33.0 if decoding else 18.0 if gpu['util'] >= 60 else 3.0)+self.rng.random()*2
                    self.cpu_heat += 0.35*((44+1.1*cpu_power)-self.cpu_heat)
                    self.apply_sensors(t, dict(cpu_temp=self.cpu_heat, cpu_power=cpu_power, zone='\\_TZ.DEMO', zones=['\\_TZ.DEMO']))
                    flow = 6.0 if decoding else 1.2 if gpu['util'] >= 60 else 0.02
                    self.apply_pcie(t, {0: (flow*(0.8+0.4*self.rng.random())*1e9, 0.1*flow*(0.8+0.4*self.rng.random())*1e9)})
                if t >= self.next['memory']:
                    self.next['memory'] = t+1.0
                    self.apply_memory(t, dict(ram_total=int(31.3*GIB), ram_available=int((4.4+0.6*math.sin(t/40))*GIB),
                                              commit_total=int((38.8+0.4*math.sin(t/30))*GIB), commit_limit=int(79.3*GIB),
                                              commit_peak=int(66.1*GIB)), 18+8*self.rng.random())
                if t >= self.next['wddm']:
                    self.next['wddm'] = t+2.0
                    self.apply_wddm(t, dict(adapters={'luid_demo': dict(dedicated=int(6.6*GIB), shared=int(0.24*GIB))},
                                            processes={7348: dict(dedicated=int(5.8*GIB), shared=int(0.21*GIB))}))
                    self.apply_process(t, 8194, dict(pid=7348, working_set=int((13.8+0.2*math.sin(t/50))*GIB), private=int(11.2*GIB)))

    def _gpu(self, t):
        phase = self.sources[0].trackers.get(0)
        phase = phase.phase if phase else 'idle'
        util = {'prefill': 92, 'decode': 29, 'busy': 50}.get(phase, 3)+self.rng.randint(-3, 3)
        hot = 22*math.exp(-((t+380)/45)**2)                              # an earlier hot spell: peak about 86 °C
        temp = int(round(60+(4 if phase == 'prefill' else 1 if phase == 'decode' else -6)+hot+self.rng.random()))
        power = {'prefill': 52, 'decode': 41}.get(phase, 9)+self.rng.random()*4
        return dict(index=0, name='NVIDIA GeForce NVIDIA GPU', vram_total=int(8.0*GIB), vram_used=int(6.85*GIB),
                    util=max(0, util), temperature=temp, power=power, power_limit=85.0,
                    clock_sm=2760 if phase != 'idle' else 600,
                    slowdown=102, temp_target=87, temp_max=89, throttle=['power cap'] if phase == 'prefill' else [])

    def start(self):
        self.advance(self.virtual_now())

    def snapshot(self, now=None):
        if now is None:
            now = self.virtual_now()
            self.advance(now)
        return super().snapshot(now)

    def shutdown(self, timeout=1.0):
        self.stop.set()


# ---------------------------------------------------------------- rendering

RESET, BOLD, DIM, REVERSE = '\x1b[0m', '\x1b[1m', '\x1b[2m', '\x1b[7m'
GOLD = '\x1b[38;5;214m'
GREEN, YELLOW, RED, CYAN, BLUE, MAGENTA, GREY, WHITE = ('\x1b[32m', '\x1b[33m', '\x1b[31m', '\x1b[36m', '\x1b[34m',
                                                        '\x1b[35m', '\x1b[90m', '\x1b[97m')
SPARK = '▁▂▃▄▅▆▇█'
ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
PHASE_STYLE = dict(prefill=(YELLOW, 'PREFILL'), decode=(GREEN, 'DECODE'), idle=(GREY, 'IDLE'),
                   busy=(MAGENTA, 'BUSY'), paused=(MAGENTA, 'PAUSED'), unknown=(MAGENTA, 'UNKNOWN'), loading=(YELLOW, 'LOADING'))


def visible(text):
    return len(ANSI.sub('', text))


def fit(text, width):
    """Pad or cut a line with ANSI colours to exactly `width` visible characters."""
    out, count, index = [], 0, 0
    for match in ANSI.finditer(text):
        chunk = text[index:match.start()]
        if count+len(chunk) > width:
            out.append(chunk[:width-count])
            count = width
            break
        out.append(chunk)
        count += len(chunk)
        out.append(match.group(0))
        index = match.end()
    else:
        take = text[index:][:max(0, width-count)]
        out.append(take)
        count += len(take)
    return ''.join(out)+RESET+' '*max(0, width-count)


def spread(left, right, width):
    """Left text, right text aligned to the right edge; the right part is dropped if it does not fit."""
    gap = width-visible(left)-visible(right)
    return left+' '*gap+right if gap >= 2 else left


def level(value, warn, alarm):
    if value is None:
        return GREY
    return GREEN if value < warn else YELLOW if value < alarm else RED


def bar(fraction, width, colour, marks=()):
    if width <= 0:
        return ''
    if fraction is None:
        return GREY+'·'*width+RESET
    full = int(round(max(0.0, min(1.0, fraction))*width))
    cells = ['█']*full+['░']*(width-full)
    for mark in marks:
        if mark is not None and 0 <= mark < 1:
            cells[min(width-1, int(mark*width))] = '│'
    return colour+''.join(cells[:full])+GREY+''.join(cells[full:])+RESET


# Retro LED digits: 3x5 pixel glyphs drawn with half blocks, three terminal rows high.
# Unlit segments of a ghost "8" stay faintly visible, like an old seven-segment display.
FAINT = '\x1b[38;5;238m'           # missing readings in graphs: present, but quieter than text
LED_GHOST, LED_GHOST_BG = '\x1b[38;5;234m', '\x1b[48;5;234m'   # barely above the background
LED_FONT = {
    '0': ('###', '#.#', '#.#', '#.#', '###'), '1': ('..#', '..#', '..#', '..#', '..#'),
    '2': ('###', '..#', '###', '#..', '###'), '3': ('###', '..#', '###', '..#', '###'),
    '4': ('#.#', '#.#', '###', '..#', '..#'), '5': ('###', '#..', '###', '..#', '###'),
    '6': ('###', '#..', '###', '#.#', '###'), '7': ('###', '..#', '..#', '..#', '..#'),
    '8': ('###', '#.#', '###', '#.#', '###'), '9': ('###', '#.#', '###', '..#', '###'),
    ' ': ('...', '...', '...', '...', '...')}
# The decimal point sits half a row below the digits' baseline so it never merges with a bottom bar.
LED_DOT, LED_DOT_OFF = ('.', '.', '.', '.', '.', '#'), ('.', '.', '.', '.', '.', '.')
LED_WIDTH = 16                              # visible width of the fixed "888.8" field


def _led_cell(top, bottom, colour):
    """One terminal cell from two pixels; each pixel is 'on', 'ghost' or 'off'."""
    if top == 'on' and bottom == 'on':
        return colour+'█'
    if top == 'on':
        return colour+(LED_GHOST_BG if bottom == 'ghost' else '')+'▀'+RESET
    if bottom == 'on':
        return colour+(LED_GHOST_BG if top == 'ghost' else '')+'▄'+RESET
    ghost = {('ghost', 'ghost'): '█', ('ghost', 'off'): '▀', ('off', 'ghost'): '▄'}.get((top, bottom))
    return LED_GHOST+ghost+RESET if ghost else ' '


def _led_glyph(lit, ghost, colour):
    """Three rows for one glyph given its lit and ghost bitmaps (5 pixel rows, or 6 with the sixth below the baseline)."""
    lit, ghost = [tuple(b)+('.'*len(b[0]),)*(6-len(b)) for b in (lit, ghost)]
    pixels = [[('on' if lit[r][c] == '#' else 'ghost' if ghost[r][c] == '#' else 'off')
               for c in range(len(lit[0]))] for r in range(6)]
    return [''.join(_led_cell(pixels[2*row][c], pixels[2*row+1][c], colour) for c in range(len(lit[0])))
            for row in range(3)]


def led_number(value, colour, ghost=True):
    """A rate in a fixed '888.8' LED field (16 columns, 3 rows); None shows an unlit display.
    Without `ghost` (plain-text output) unlit segments are blank so the digits stay readable."""
    if value is None:
        chars, dot = '    ', False
    elif value < 999.95:                    # still fits as 'ddd.d' after rounding
        text = f'{max(0.0, value):5.1f}'
        chars, dot = text[:3]+text[4], True
    else:
        chars, dot = f'{min(int(round(value)), 9999):4d}', False
    shadow, shadow_dot = (LED_FONT['8'], LED_DOT) if ghost else (LED_FONT[' '], LED_DOT_OFF)
    glyphs = [_led_glyph(LED_FONT[c], shadow, colour) for c in chars]
    point = _led_glyph(LED_DOT if dot else LED_DOT_OFF, shadow_dot, colour)
    if value is not None and not dot:       # four even digits, right-aligned in the same 16 columns
        order = [' ', glyphs[0], ' ', glyphs[1], ' ', glyphs[2], ' ', glyphs[3]]
    else:
        order = [glyphs[0], ' ', glyphs[1], ' ', glyphs[2], point, ' ', glyphs[3]]
    rows = []
    for row in range(3):
        rows.append(''.join(part if isinstance(part, str) else part[row] for part in order))
    return [BOLD+row+RESET for row in rows]


LED_TEMP_WIDTH = 15                         # one temperature field: 9 columns of digits, a space, 5 of small text
TINY_PREFILL = 512                          # new tokens; below one batch a prefill rate is start-up cost, not throughput

# How much of a prompt had to be read: C cold (nothing from the cache), M mixed (a cached prefix plus new tokens),
# W warm (the whole prompt from the cache), ? (the split is not reported or does not add up). Cold is about the
# prompt, not the server: a server running for hours reads a prompt it has not seen cold. Prefill rates of cold
# and mixed requests are not comparable (attention over the cached prefix, batch sizes), so rows carry the letter.
PREFILL_KINDS = {'C': 'cold', 'M': 'mixed', 'W': 'warm', '?': 'unknown'}
COLD_BLUE = '\x1b[94m'                      # bright blue: plain blue is hard to read on a black background
PREFILL_KIND_STYLE = {'C': COLD_BLUE, 'M': '', 'W': GREEN, '?': GREY}
HARD_COLD_PREFILL = 16384                   # new tokens from which a (nearly) cold prefill turns the LED digits blue
HARD_COLD_NEW_SHARE = 0.98                  # share of the input that is new: a chat template or system prompt in the
                                            # cache (287 of 65 888 tokens in the NInfer capture) does not make it cheap


def hard_cold_prefill(slot):
    """The expensive case: a long prefill that reads (nearly) the whole prompt anew. The new tokens are the stated
    count, or those already processed while the length is not known."""
    cached = slot.get('cached')
    size = slot['new_total'] if slot.get('new_total') is not None else slot.get('processed') or 0
    if cached is None or size < HARD_COLD_PREFILL:
        return False
    return size >= HARD_COLD_NEW_SHARE*(size+cached)


def prefill_kind(cached, new, total=None):
    if new is None and cached is not None and total is not None:
        new = total-cached
    if cached is None or new is None or cached < 0 or new < 0 or cached+new <= 0:
        return '?'
    if total is not None and cached+new != total:
        return '?'                          # cached and new do not make up the input: not reliable
    return 'C' if cached == 0 else 'W' if new == 0 else 'M'


def row_prefill_kind(row):
    """For a finished request; an input derived from the log's context end or bounds is not used as a check."""
    total = None if row.get('input_derived') else row.get('input')
    return prefill_kind(row.get('cached'), row.get('new'), total)


def slot_prefill_kind(slot):
    """For the running request. The request length counts only where it is stated (log, engine) and exact; before
    that a new token already processed tells cold from mixed, and warm needs the stated length."""
    stated = slot.get('input_basis') in ('log', 'engine') and not slot.get('input_approx')
    if stated and slot.get('new_total') is not None:
        return prefill_kind(slot.get('cached'), slot['new_total'], slot.get('input'))
    processed = slot.get('processed')
    return prefill_kind(slot.get('cached'), processed) if processed else '?'


def led_temperature(value, colour, ghost=True):
    """A temperature in a fixed 9-column LED field (three rows): a narrow leading 1 for 100 °C and more, two digits."""
    if value is None:
        chars, hundred = '  ', False
    else:
        number = max(0, min(199, int(round(value))))
        hundred = number >= 100
        chars = f'{number % 100:02d}' if hundred else f'{number:2d}'
    one, none = ('#',)*5, ('.',)*5
    lead = _led_glyph(one if hundred else none, one if ghost else none, colour)
    shadow = LED_FONT['8'] if ghost else LED_FONT[' ']
    glyphs = [_led_glyph(LED_FONT[c], shadow, colour) for c in chars]
    return [BOLD+lead[row]+' '+glyphs[0][row]+' '+glyphs[1][row]+RESET for row in range(3)]


def temperature_fields(snap, ghost=True):
    """The right-hand block of the headline: GPU and CPU temperature now (large), session peak and watts (small).
    Three rows of equal visible width, or None when neither temperature is known."""
    fields = []
    gpus = snap.get('gpus') or []
    if gpus and gpus[0].get('temperature') is not None:
        gpu = gpus[0]
        fields.append(('GPU', gpu['temperature'], gpu['temp_peak'][0], gpu.get('power'), gpu['warn'], gpu['alarm']))
    cpu = snap.get('cpu') or {}
    if cpu.get('temp') is not None:
        fields.append(('CPU', cpu['temp'], cpu['temp_peak'][0], cpu.get('power'), cpu['warn'], cpu['alarm']))
    if not fields:
        return None
    rows = ['', '', '']
    for position, (name, temp, peak, power, warn, alarm) in enumerate(fields):
        digits = led_temperature(temp, level(temp, warn, alarm), ghost)
        small = [f'{BOLD}{name}°C{RESET}', f"{GREY}{'pk'+format(peak, '>3') if peak is not None else '':<5}{RESET}",
                 f"{GREY}{format(power, '>3.0f')+' W' if power is not None else '':<5}{RESET}"]
        for row in range(3):
            rows[row] += ('  ' if position else '')+digits[row]+' '+small[row]
    return rows


def spark(values, width, colour, top=None):
    """Sparkline of the last `width` samples; None (no data) is a dim dot, 0 is blank."""
    if width <= 0:
        return ''
    values = list(values)[-width:]
    known = [v for v in values if v is not None]
    peak = top or max(known or [0]) or 1
    cells = []
    for value in values:
        if value is None:
            cells.append(FAINT+'·'+colour)
        elif value <= 0:
            cells.append(' ')
        else:
            cells.append(SPARK[max(0, min(7, int(value/peak*7.999)))])
    return colour+' '*(width-len(values))+''.join(cells)+RESET


def rule(title, width, colour=CYAN, right=''):
    head = f'── {title} '
    tail = f' {right} ──' if right else ''
    return colour+BOLD+head+RESET+GREY+'─'*max(0, width-visible(head)-visible(tail))+tail+RESET


class Frame:
    """Lines with priorities. When the terminal is short, the least important lines are dropped."""

    def __init__(self):
        self.rows = []

    def add(self, priority, text, group=None):
        self.rows.append((priority, len(self.rows), text, group))

    def lines(self, width, height, footer=()):
        budget = max(0, height-len(footer))
        keep = sorted(self.rows, key=lambda r: (r[0], r[1]))[:budget]
        groups = collections.Counter(r[3] for r in keep if r[3] is not None and not str(r[3]).endswith(':title'))
        keep = [r for r in keep if not (r[3] is not None and str(r[3]).endswith(':title') and not groups[str(r[3])[:-6]])]
        body = [fit(r[2], width) for r in sorted(keep, key=lambda r: r[1])]
        tail = [fit(text, width) for text in footer][:height]
        return body+[' '*width]*(height-len(body)-len(tail))+tail


# The host grid: name, value now, then the graph or bar column. The value column holds the widest value the grid
# formats (`134.0 tok/s`, `12345 tok/s`, `100.0 MiB/s`), so every graph starts and ends in the same columns.
GRID_LABEL, GRID_NOW = 11, 11


def grid_text(label, now, cells, detail=''):
    """One row of the host grid. `now` is right-aligned by its visible width, so colours do not shift columns."""
    text = f'  {label:<{GRID_LABEL}}{" " * max(0, GRID_NOW - visible(now))}{now}  {cells}'
    return text + (f'   {detail}' if detail else '')


ENGINE_NAMES = {'gufo': 'Gufo', 'strata': 'Strata', 'ninfer': 'NInfer', 'ollama': 'Ollama', 'polystrata': 'PolyStrata',
                'basalt': 'Basalt', 'crucible': 'Crucible'}

# The firmware limits of an AMD APU by their counter (`throttle_residency_*` in amdgpu's gpu_metrics): the package
# power limits (sustained, slow and fast average) and the temperature limits.
APU_LIMIT_NAMES = dict(spl='SoC power (SPL)', sppt='SoC power (sPPT)', fppt='SoC power (fPPT)',
                       thm_core='CPU temperature', thm_gfx='GPU temperature', thm_soc='SoC temperature',
                       prochot='PROCHOT')
# Why a host's memory bandwidth is not known right now. It is then shown as unknown, never estimated.
FLOW_UNKNOWN = {'zero point': 'unknown: needs 1 s of GPU idle as zero point',
                'gap': 'unknown: a reading failed, needs 1 s of GPU idle',
                'inconsistent': 'unknown: readings do not fit, needs 1 s of GPU idle',
                'no reading': 'no reading'}
DRAM_WRAP_GBS = 65.536          # lowest full scale of the DRAM graph while a host has shown less
# The clocks of an AMD APU beside the GPU's, by the probe's field: label and the key in a host's `flow`.
APU_CLOCKS = (('uclk_mhz', 'MCLK', 'memory_clock'), ('fclk_mhz', 'FCLK', 'fabric_clock'))


def flow_unknown_text(state, gap=None):
    """Why the memory bandwidth is unknown. After a late reading the text says how long the host went without one
    (`no reading for 0.42 s`): the chain of readings broke there, and the length is what tells a short stall of
    the probe from a long one. A break without a length is a reading that failed."""
    if state == 'gap' and gap is not None:
        length = f'{gap:.2f}' if gap < 9.995 else f'{gap:.1f}' if gap < 99.95 else f'{gap:.0f}'
        return f'unknown: no reading for {length} s, needs 1 s of GPU idle'
    return FLOW_UNKNOWN.get(state, 'unknown')


def clocks_text(flow):
    """`GFX 2.88  MCLK 1.00  FCLK 1.69 GHz`: the GPU's clock, then the memory and the fabric clock of an APU that
    reports them, in one unit named once. All three are the reading of now.

    The memory clock says whether the memory runs at its highest level, the fabric clock moves with the load. A
    host that has never reported the two shows the GPU's clock alone (`GFX 2.88 GHz`); one that has keeps their
    place and reads — for a missing value."""
    def ghz(value):
        return '—' if value is None else f'{value / 1000:.2f}'
    parts = [f'GFX {ghz(flow.get("clock"))}']
    seen = flow.get('clocks_seen') or ()
    parts += [f'{label} {ghz(flow.get(key))}' for field, label, key in APU_CLOCKS if field in seen]
    return '  '.join(parts) + ' GHz'


def per_token_text(per_token):
    """`1.33 GB/tok (5 s)`: the figure with the seconds it covers, and the number of decoding requests when more
    than one shared the bandwidth (`(5 s, 2 decoding)`). Or `— GB/tok` with the reason the figure cannot be given.

    The seconds are named because the values in the `now` column are the last second's: dividing `DRAM` by `decode`
    there gives another number than this figure."""
    if not per_token or per_token.get('decoding') is None:
        return f'{"—":>5} GB/tok'
    if per_token.get('value') is None:
        return f'{"—":>5} GB/tok' + (f' ({per_token["why"]})' if per_token.get('why') else '')
    low, high = per_token['decoding']
    notes = [f'{per_token["window"]} s'] if per_token.get('window') else []
    if high > 1:
        notes.append(f'{low} decoding' if low == high else f'{low}–{high} decoding')
    return f'{per_token["value"]:>5.2f} GB/tok' + (f' ({", ".join(notes)})' if notes else '')


def flow_rows(host, trend, graph):
    """The two rows that stand under decode and prefill on the same seconds: memory traffic and limit.

    Only an AMD APU has them: it reports the DRAM read bandwidth of the whole SoC (CPU and GPU, one memory) and
    the share of each second at a firmware limit. A value that cannot be reconstructed reads — with the reason
    beside it.

    An NVML host gets neither row. Each platform shows the readings that say most there; the same rows on every
    host are not a goal. NVML's memory utilisation is a share of time, not a bandwidth, and read about as high on
    an idle GPU as during prefill. Its two sources for time at a limit contradicted each other under load (RTX
    5060 Laptop, driver 617.71): the counters ran while the GPU idled and stood under load, the throttle reasons
    said the opposite. What an NVML GPU does show is the power limit its driver enforces, beside the draw in the
    GPU row (`power_text`). See "NVIDIA GPU" in docs/host-overview.md."""
    flow = host.get('flow')
    if not flow:
        return []
    values = trend.get('mem') or []
    now = values[-1] if values else None
    limits = trend.get('limit') or []
    limit = limits[-1] if limits else None
    # The window draws several frames per second; the share and the limit's name are both the last trend second's.
    # The reading of now can already say 0 % or be stale, and its name would not fit the share shown.
    names = trend.get('limit_by') or []
    limit_by = names[-1] if names else None
    ceiling = flow.get('ceiling')
    top = ceiling or max(flow.get('peak') or 0.0, DRAM_WRAP_GBS)
    if now is None:
        detail = GREY + flow_unknown_text(flow.get('state'), flow.get('gap')) + RESET
    else:
        scale = f'{100 * now / ceiling:>3.0f}% of {ceiling:.0f}' if ceiling else f'peak {flow.get("peak") or now:>3.0f}'
        write = '—' if flow.get('write') is None else f'{flow["write"]:.1f}'
        detail = f'{scale}   write {write:>4}   {per_token_text(flow.get("per_token"))}'
    rows = [grid_text('DRAM', '—' if now is None else f'{now:.0f} GB/s', spark(values, graph, CYAN, top), detail)]
    which = '—' if limit is None else (APU_LIMIT_NAMES.get(limit_by, limit_by) or '—') if limit else 'no limit'
    # The SoC's power of the same second is in the GPU row; here are the clocks the limit acts on.
    detail = f'{which:<16}   {clocks_text(flow)}' if limit is not None else GREY + 'no reading' + RESET
    rows.append(grid_text('limit', '—' if limit is None else f'{limit:.0f}%', spark(limits, graph, GOLD, 100), detail))
    return rows


def short_gpu_name(name):
    """The identifying part of a GPU's name: `RTX 5060 Laptop`, `Radeon 8060S`."""
    if not name:
        return name
    for prefix in ('NVIDIA ', 'GeForce ', 'AMD '):
        name = name[len(prefix):] if name.startswith(prefix) else name
    for suffix in (' Graphics', ' GPU'):
        name = name[:-len(suffix)] if name.endswith(suffix) else name
    return name


def power_text(watts, limit, limit_known, prefix=''):
    """The power beside a GPU's name: `64.5 W`, or `64.5 / 65.8 W` for a GPU that reports the limit its driver
    enforces right now (NVML). On an APU the reading is the whole SoC's, CPU included, and keeps that name as
    `prefix`.

    The enforced limit moves under load (an RTX 5060 Laptop: 75 W while idle, about 66 W while decoding), so the
    pair says whether the GPU runs at its limit. NVML averages the draw over a second and reports the limit of the
    moment, so the draw can read above the limit; both are shown as read. A GPU that has reported a limit
    (`limit_known`) keeps the place and reads — for the value that is missing; one that never has shows the draw
    alone. Without either value there is no text."""
    limit = limit or None                       # 0 W is not a limit
    if watts is None and limit is None:
        return ''
    text = prefix + ('—' if watts is None else f'{watts:.1f}')
    if limit is not None or limit_known:
        text += ' / ' + ('—' if limit is None else f'{limit:.1f}')
    return text + ' W'


def host_grid(frame, host, trend, width, wall_offset=0.0):
    """A host's readings in one grid: name, the value now, the last N seconds or a capacity bar, details.

    Every graph shows the same one-second samples in the same columns, so a drop in decode can be read against
    GPU, memory traffic, limit, CPU and I/O stalls of the same seconds; the value now is the graph's newest
    sample. Decode, prefill, memory traffic and limit stand under each other. Capacity bars all
    show the used share, the available amount is beside them. Temperatures are in the LED digits. Rows keep their
    place; a missing value reads —."""
    hw = host.get('hardware') or {}
    graph = 24 if width >= 140 else 16 if width >= 110 else 10
    empty = FAINT + '·' * graph + RESET

    def latest(key):
        values = trend.get(key) or []
        return values, (values[-1] if values else None)

    def share(value, digits=0):
        return '—' if value is None else f'{value:.{digits}f}%'

    def capacity(used, total):
        return bar(used/total, graph, CYAN) if used is not None and total else empty

    def size(value):
        return f'{value/MIB:.1f} MiB' if value is not None and value < GIB/10 else f'{gib(value)} GiB'

    frame.add(3.5, f'  {"":<{GRID_LABEL}}{GREY}{"now":>{GRID_NOW}}  last {graph} s{RESET}')
    # Without readings (stale, reconnecting) the GPUs last seen keep their rows, every value —.
    gpus = hw.get('gpus') or [dict(g) for g in host.get('gpus_seen') or []]
    for index, gpu in enumerate(gpus or [{}]):
        device = short_gpu_name(gpu.get('name')) or ('AMDGPU ' + gpu['device'] if gpu.get('device') else '')
        watts = gpu['watts'] if gpu.get('watts') is not None else gpu.get('power')    # Linux probe / NVML
        flow = host.get('flow') or {}
        if index == 0 and flow.get('watts') is not None:
            watts = flow['watts']               # the same sensor, read every second with the limit counters
        # On an APU the reading is the whole SoC's (CPU included), so it keeps its name; a GPU's own is just watts.
        power = power_text(watts, gpu.get('power_limit'), index in (host.get('power_limit_seen') or ()),
                           'SoC ' if host.get('unified_memory') else '')
        detail = '   '.join(filter(None, (power, device)))
        if index == 0:
            values, now = latest('util')
            frame.add(3, grid_text('GPU', share(now), spark(values, graph, CYAN, 100), detail))
        else:                                   # further GPUs: the value now, no history
            frame.add(3, grid_text(f'GPU{index}', share(gpu.get('util')), empty, detail))
    if (host.get('hybrid') or {}).get('passive'):
        for key, name in [('available', 'Available'), ('swap_free', 'Swap free')]:
            values, now = latest(key)
            value = '—' if now is None else f'{now/1024:.2f} GiB'
            frame.add(2.8, grid_text(name, value, spark(values, graph, CYAN)))
        values, now = latest('psi_full')
        frame.add(2.8, grid_text('PSI full', share(now, 2), spark(values, graph, YELLOW, 100),
                                'memory stalls, rolling 10 s'))
    else:
        for key, colour in (('decode', GREEN), ('prefill', YELLOW)):
            values, now = latest(key)
            frame.add(3.5, grid_text(key, f'{rate_text(now)} tok/s', spark(values, graph, colour)))
    for row in flow_rows(host, trend, graph):
        frame.add(3.5, row)
    values, now = latest('cpu')
    frame.add(3, grid_text('CPU', share(now), spark(values, graph, BLUE, 100)))
    storage = host.get('storage')
    named = storage or host.get('storage_last') or {}
    if host.get('storage_seen'):
        values, now = latest('io_stall')
        top = max([10.0] + [v for v in values[-graph:] if v is not None])     # the window's peak, at least 10 %
        who = named.get('engine')
        label = f'{ENGINE_NAMES.get(who, who)} I/O' if who else 'Host I/O'
        label = label if len(label) < GRID_LABEL else 'Engine I/O'
        detail = f'Host I/O {share((storage or {}).get("host_stall"), 1)}' if who else ''
        frame.add(3.5, grid_text(label, share(now, 1), spark(values, graph, MAGENTA, top), detail))
        # Read and write throughput of the physical disks, one graph each on one scale (the window's peak of both,
        # at least 10 MiB/s), operations and time per operation in fixed columns beside them.
        devices = named.get('devices') or []
        kind = 'NVMe' if devices and all(d.startswith('nvme') for d in devices) else 'disk'
        kind += f'×{len(devices)}' if len(devices) > 1 else ''
        s = storage or {}
        series = {d: latest(d + '_bps')[0] for d in ('read', 'write')}
        top = max([10.0 * MIB] + [v for d in series for v in series[d][-graph:] if v is not None])

        def field(value, size, form):
            return f'{"—" if value is None else form(value):>{size}}'
        for direction in ('read', 'write'):
            values = series[direction]
            now = values[-1] if values else None
            rate = field(now, 4, lambda v: f'{v/MIB:.1f}' if v < 100 * MIB else f'{v/MIB:.0f}') + ' MiB/s'
            detail = (f'{field(s.get(direction + "_iops"), 7, lambda v: tok(round(v)))} IOPS'
                      f'   await {field(s.get(direction + "_ms"), 5, lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}")} ms')
            if direction == 'read':
                detail += (f'   QD {field(s.get("queue"), 5, lambda v: f"{v:.1f}")}'
                           f'   {field(s.get("temp"), 3, lambda v: f"{v:.0f}")}°C')
            text = grid_text(f'{kind} {direction}', rate, spark(values, graph, MAGENTA, top), detail)
            frame.add(3.5, GREY + text + RESET if storage is None else text)   # stale: in place, greyed
    total, available = hw.get('ram_total'), hw.get('ram_available')
    used = total - available if total is not None and available is not None else None
    detail = f'/ {gib(total)} GiB   avail {reserve_colour(available)}{gib(available)} GiB{RESET}'
    low = trend.get('ram_low')
    if low is not None and (width >= 96 or not (host.get('hybrid') or {}).get('passive')):
        # The lowest available RAM since InferDeck started (or `r`), with the time it was seen.
        detail += f'   min {reserve_colour(low[0])}{gib(low[0])} GiB{RESET} {GREY}{clock(low[1] + wall_offset)[:5]}{RESET}'
    frame.add(3, grid_text('RAM', f'{gib(used)} GiB', capacity(used, total), detail))
    for index, gpu in enumerate(gpus):
        suffix = str(index) if len(gpus) > 1 else ''
        vram = (gpu.get('vram_used'), gpu.get('vram_total'))
        if 'gtt_total' in gpu:
            gtt = (gpu.get('gtt_used'), gpu.get('gtt_total'))
            # On a unified-memory host GTT is what the model and its contexts use; VRAM is a small reserved pool.
            main, other = (('GTT', gtt), ('VRAM', vram)) if host.get('unified_memory') else (('VRAM', vram), ('GTT', gtt))
            detail = f'/ {gib(main[1][1])} GiB   {GREY}{other[0]} {gib(other[1][0])}/{gib(other[1][1])} GiB{RESET}'
            frame.add(3, grid_text(main[0] + suffix, size(main[1][0]), capacity(*main[1]), detail))
        else:
            frame.add(3, grid_text('VRAM' + suffix, size(vram[0]), capacity(*vram), f'/ {gib(vram[1])} GiB'))


def host_led_rows(host, width, ghost):
    """Use the same LED glyphs and measured slot rates as the local detail view."""
    hw = host['hardware']
    temperatures = []
    for index, gpu in enumerate(hw.get('gpus', [])):
        temperatures.append(('GPU' if len(hw['gpus']) == 1 else f'GPU{index}', gpu))
    temperatures.append(('CPU', hw.get('cpu_thermal', {})))
    readings = {label: sensor.get('temp', sensor.get('temperature')) for label, sensor in temperatures}
    sensors = dict(temperatures)
    # A sensor the host has shown keeps its field while its reading is missing (stale, reconnecting): unlit digits
    # in the same width, so the slot LEDs beside it do not reflow.
    labels = list(dict.fromkeys(list(host.get('thermal_seen') or []) + [l for l, v in readings.items() if v is not None]))
    thermal = []
    for label in labels:
        temp, sensor = readings.get(label), sensors.get(label) or {}
        colour = (level(temp, sensor['warn'], sensor['alarm']) if temp is not None and 'warn' in sensor and 'alarm' in sensor
                  else CYAN if temp is not None else GREY)
        glyph = led_temperature(temp, colour, ghost)
        thermal.append([f'{line} {suffix:<5}' for line, suffix in zip(glyph, [label, '°C', ''])])
    fields = []
    # Embedding and helper services stay on one line, even with an explicit port list.
    endpoints = [ep for ep in host['endpoints'] if not (ep.get('cpu_helper') or ep.get('embedding'))]
    if host.get('led_ports') is not None:
        # The configured led_ports choose and order the LED endpoints; the slot tables below still list every endpoint.
        # Fixed by configuration, so the grid never moves with what a server is doing.
        order = {port: i for i, port in enumerate(host['led_ports'])}
        # Running test servers found by discovery follow the configured ones; embedding and image servers do not.
        tests = [ep for ep in endpoints if ep.get('discovered') and not ep.get('gone') and ep.get('port') not in order
                 and not ep.get('image')]
        endpoints = sorted((ep for ep in endpoints if ep.get('port') in order), key=lambda ep: order[ep['port']]) + tests
    shown = [ep for ep in endpoints if ep.get('slots') and not (ep.get('standby') or ep.get('no_profile')
             or (ep.get('discovered') and ep.get('gone')))]
    several = len(shown) > 1          # a fixed set by configuration and running servers, not by activity
    for ep in endpoints:
        if ep.get('standby') or ep.get('no_profile') or (ep.get('discovered') and ep.get('gone')):
            continue            # a profile in standby, a group without a chosen profile or an ended test server
        for slot in ep.get('slots') or []:
            # Every slot keeps its field, so the layout does not move when a request starts or ends.
            phase = slot.get('activity') or slot.get('phase')
            busy = slot.get('observed', slot.get('running'))
            label = (f':{ep["port"]} ' if ep.get('port') else f'{ep["name"]} ') if several else ''
            unit = ''
            if busy and phase in ('prefill', 'decode'):
                colour = GREEN if phase == 'decode' else COLD_BLUE if hard_cold_prefill(slot) else YELLOW
                value = slot.get(phase + '_rate')
                if value is not None and value >= 9999.5 and ep.get('request_mode'):
                    value = None        # the LED has four digits, never clamp a measurement
                glyph, caption = led_number(value, colour, ghost), phase.upper()
                unit = '~tok/s'
            else:
                glyph = led_number(None, GREY, ghost)
                caption = 'IDLE' if busy is False else (phase or 'unknown').upper()
            identity = slot.get('request_label')
            if identity is None:
                identity = f'#{slot["id"]}' if slot.get('id') is not None else '—'
            fields.append((glyph, [caption, unit, f'{label}{identity}']))
    # Thermals keep their place on the right of the first row. Every slot keeps its field: the fields share one
    # width and fill a fixed grid, row by row in slot order, so only the window width decides where a field sits.
    right = []
    available = width - 3
    for field in thermal:
        size = max(map(visible, field))
        if size <= available:
            right.append((field, size))
            available -= size + 3
    if not fields and not right:
        return []
    # Right-align the digits in one LED width (a ghost 8888. is wider than a rate), so the columns line up.
    led = max((visible(line) for glyph, _ in fields for line in glyph), default=0)
    # Captions in one width (ASSIGNED is the longest phase), so a field does not widen when its phase changes.
    fields = [[' ' * (led - visible(line)) + f'{line} {suffix:<8}' for line, suffix in zip(glyph, captions)]
              for glyph, captions in fields]
    size = max((max(map(visible, field)) for field in fields), default=0)
    per_row = max(1, (available + 3) // (size + 3))
    # Rows of equal length (four slots in two rows of two, not three and one); only width and slot count decide.
    per_row = -(-len(fields) // -(-len(fields) // per_row)) if fields else per_row
    temps = ['   '.join(fit(field[i], s) for field, s in right) for i in range(3)]
    rows = []
    for start in range(0, max(1, len(fields)), per_row):
        chunk = fields[start:start + per_row]
        for i in range(3):
            rates = '  ' + '   '.join(fit(field[i], size) for field in chunk)
            tail = temps[i] if start == 0 else ''
            rows.append(fit(rates, width - visible(tail) - 1) + tail + ' ')
    return rows


# Available RAM below which the overview colours a host. On a unified-memory host the GPU allocates from the same
# RAM, so this is also what a growing context can still take before the system starts to swap or kill processes.
RESERVE_WARN = 4*GIB
RESERVE_ALARM = 2*GIB


def reserve_colour(value):
    return GREY if value is None else RED if value < RESERVE_ALARM else YELLOW if value < RESERVE_WARN else ''


RECENT_ROWS = 10                    # finished requests per endpoint; the block keeps this height
PAST_ROWS = 3                       # shared display limit for retired servers and standby profiles
RECENT_ROWS_MIN = 3                 # a short window shrinks every history down to this before any LED display goes


def task_text(task):
    """A request number (llama.cpp, Gufo) as plain digits, an engine's own request id (Strata) as it is."""
    return '—' if task is None else str(task)[:7]


def image_details(row):
    """An image request in the words of Gufo's image journal: size, steps and the phase times."""
    if row.get('status') == 'failed':
        return f"error {row.get('error') or '—'}"
    parts = [str(row.get('image_size') or '—')]
    if row.get('image_steps') is not None:
        parts.append(f"{row['image_steps']} steps")
    if row.get('image_mode') not in (None, 'generate'):
        parts.append(str(row['image_mode']))
    if row.get('image_references'):
        parts.append(f"{row['image_references']} ref")
    for label, key in (('encode', 'encode_s'), ('denoise', 'denoise_s'), ('vae', 'vae_s')):
        if row.get(key) is not None:
            parts.append(f'{label} {duration(row[key])}')
    return '   '.join(parts)


def outside_slots_text(outside):
    """Strata's request outside its slots (its /slots then reads idle): phase, prompt, output and live rate."""
    if not outside:
        return f'outside slots  {GREY}—{RESET}'
    count = f' ×{outside["count"]}' if (outside.get('count') or 1) > 1 else ''
    if outside['phase'] == 'prefill':
        read = outside.get('read')
        prompt = f'{tok(read)} / {tok(outside.get("total") or outside.get("prompt"))}' if read is not None else tok(outside.get('prompt'))
        return (f'outside slots{count}  {YELLOW}reading{RESET}   prompt {prompt}'
                f'   prefill {rate_text(outside.get("rate"))} tok/s')
    detail = f', {outside["detail"]}' if outside.get('detail') else ''
    limit = f' / {tok(outside["max_tokens"])}' if outside.get('max_tokens') else ''
    reused = f' (reused {tok(outside["reused"])})' if outside.get('reused') else ''
    return (f'outside slots{count}  {GREEN}{outside.get("state") or "running"}{detail}{RESET}'
            f'   prompt {tok(outside.get("prompt"))}{reused}   output {tok(outside.get("generated"))}{limit}'
            f'   decode {rate_text(outside.get("rate"))} tok/s')


SOURCES = {'log': 'log', 'metrics': 'metrics', 'slots': 'poll', 'journal': 'journal', 'strata': 'strata'}


RESULT_WORDS = {'limit': 'limit', 'length': 'length', 'truncated': 'trunc', 'done': '', 'cancelled': 'cancel',
                'embed': 'embed', 'image': 'image', 'failed': 'failed'}


def result_word(row):
    """How a request ended, in one word; a normal end has none."""
    return RESULT_WORDS.get(row.get('status'), 'ended')


def row_timing(row):
    """The engine-reported duration, `~` for one observed by polling."""
    if row.get('server_elapsed') is not None and (row.get('status') == 'embed' and row['server_elapsed'] < 10
                                                  or row.get('kind') == 'image' and row['server_elapsed'] < 1):
        return f'{row["server_elapsed"]*1000:.0f} ms'           # embedding latencies are mostly below a second
    if row.get('server_elapsed') is not None:
        return duration(row['server_elapsed'])
    if row.get('observed_span') is not None:
        return '~' + duration(row['observed_span'])
    return '—'


def draft_percent(row):
    value = row.get('acceptance_pct')
    if type(value) in (int, float) and 0 <= value <= 100:
        return f'{value:.1f}%'
    accepted, offered = row.get('drafts') or (None, None)
    if type(accepted) is int and type(offered) is int and offered > 0 and 0 <= accepted <= offered:
        return f'{accepted/offered:.1%}'
    return None


def first_token_text(seconds):
    if seconds is not None and 0 < seconds < 1:
        return '<1 ms' if seconds < .001 else f'{seconds * 1000:.0f} ms'
    return duration(seconds) if seconds is not None else '—'


def recent_table_rows(recent, width, wall_offset=0.0):
    """Finished requests as an aligned table: header first, then one row per request (newest first), and where
    the rows come from (named once, in the header). A normal end leaves the first column empty; it names only
    other outcomes (length, limit, cancel, ...). A terminal narrower than the header gets the two-line form."""
    header = (f'    {"result":<6} {"ended":>8} {"req":>7} {"dur":>8} {"prompt":>7} {"reuse":>8} {"fresh":>7}'
              f' {"prefill":>8} {"output":>7} {"decode":>7} {"TTFT":>7}')
    drafts = visible(header) + 8 <= width and any(draft_percent(row) for row in recent)
    if drafts:
        header += '   draft'
    per_pass = visible(header) + 8 <= width and any('decoders_per_pass' in row for row in recent)
    if per_pass:
        header += '  D/pass'
    rows = []
    for row in recent:
        status = result_word(row)
        timing = row_timing(row)
        ended = completion_clock(row, wall_offset)
        if row.get('kind') == 'image':
            rows.append(f'    {status:<6} {ended:>8} {task_text(row["task"]):>7} {timing:>8}  {image_details(row)}')
            continue
        share = reuse_percent(row.get('cached'), row.get('input')) or '—'
        kind = row_prefill_kind(row)
        cached = f"{share:>6} {PREFILL_KIND_STYLE[kind]}{kind}{RESET}"
        new, output = tok(row.get('new')), tok(row.get('output'))
        if row.get('source') == 'slots' and row.get('input') is None:
            new = ('≥' + new) if row.get('new') else '—'
        if not row.get('output_exact'):
            output = ('≥' + output) if row.get('output') else '—'

        def rate(kind_):
            value = row.get(kind_ + '_rate')
            return ('~' if value is not None and not row.get(kind_ + '_exact') else '') + rate_text(value)
        prefill = rate('prefill')
        if row.get('prefill_rate') is not None and (row.get('new') or 0) < TINY_PREFILL:
            prefill = f"{GREY}{'(' + prefill + ')':>8}{RESET}"    # under one batch: start-up cost, not throughput
        else:
            prefill = f'{prefill:>8}'
        first = row.get('engine_first_token_s')
        line = (f'    {status:<6} {ended:>8} {task_text(row["task"]):>7} {timing:>8}'
                f' {tok(row.get("input")):>7} {cached} {new:>7} {prefill} {output:>7} {rate("decode"):>7}'
                f' {first_token_text(first):>7}')
        if drafts:
            line += f" {draft_percent(row) or '—':>7}"
        if per_pass:
            measured = row.get('decoders_per_pass')
            line += f' {measured:>7.2f}' if measured is not None else '       —'
        if row.get('repeat_coverage') is not None and visible(line) + 16 <= width:
            line += f'  repeat {row["repeat_coverage"]:.1%}'
        rows.append(line)
    sources = list(dict.fromkeys(SOURCES.get(r.get('source'), str(r.get('source'))) for r in recent))
    return header, rows, ', '.join(sources)


def mark_boundaries(recent, rows, boundaries, wall_offset, limit):
    """The recent table with one grey line where another process took over the port (a restart, or another
    engine): the requests below it are its predecessor's. The line takes a row of the table, so the table keeps
    its height; a line with nothing below it is left out."""
    if not boundaries or not rows:
        return rows
    pending = sorted(boundaries, key=lambda b: b['at'], reverse=True)
    marked = []
    for row, text in zip(recent, rows):
        crossed = None
        while pending and row['end'] < pending[0]['at']:
            crossed = pending.pop(0)        # of several changes without a request between them, the oldest
        if crossed:
            when = clock(crossed['at'] + wall_offset)
            engine = ENGINE_NAMES.get(crossed['engine'], crossed['engine'])
            what = (f'{engine} restarted, rows below are from before' if crossed['same'] else
                    f'another server answers here, rows below are from {engine}')
            marked.append(f'    {GREY}── {when} {what} ──{RESET}')
        marked.append(text)
    marked = marked[:limit]
    if marked and marked[-1].startswith(f'    {GREY}── '):
        marked[-1] = ''
    return marked


def hybrid_seconds(ms):
    return '—' if ms is None else f'{ms/1000:.3f}s'


def hybrid_wait(row):
    if 'wait_until_rejected' in row:
        return '~' + hybrid_seconds(row['wait_until_rejected'])
    return hybrid_seconds(row.get('queuedMs'))


def hybrid_reason(row):
    if not row:
        return '—'
    cause = row.get('reason') or 'HTTP error'
    details = [f'{name} -{row[key]} MiB' for key, name in
               [('ram_missing', 'RAM'), ('freeGtt_missing', 'GTT')] if row.get(key)]
    return '  '.join([cause, row['stage']] + details)


def hybrid_pressure(data):
    def value(k, digits=1):
        return '—' if k not in data else f'{data[k]:.{digits}f}'
    return (f"swap in/out {value('swap_in_mib')}/{value('swap_out_mib')} MiB  "
            f"PSI some/full {value('some_pct', 2)}/{value('full_pct', 2)}%  "
            f"in {value('seconds')}s")


def hybrid_cache(engine):
    return {'live': 'live', 'ram': 'restore RAM', 'disk': 'restore SSD',
            'prefill': 'full prefill'}.get(engine.get('reuse'), '—')


def hybrid_job(row, width, previous=False):
    engine = row.get('engine', {})
    status = row.get('status', '—')
    marker = '*' if previous else ' '
    title = (f" {marker}{clock(row['ended']/1000)} {row['kind'].capitalize():<7} #{row['id']:<4} "
             f"{status:>3} {hybrid_wait(row):>9}")
    if 'reason' in row or status != 200:
        reason = hybrid_reason(row)
        if len(title) + len(reason) + 2 > width:
            reason = reason.replace('insufficient_memory', 'memory')
        return f"{title}  {YELLOW}{reason}{RESET}"
    if not engine:
        return f'{title}  {GREY}—{RESET}'
    mark = '~' if row.get('inferred') else ' '
    tokens = f"{tok(engine.get('prompt_tokens')):>8} {tok(engine.get('generated_tokens')):>6}"
    cache = f"{hybrid_cache(engine):<12} {tok(engine.get('cached_tokens')):>8}"
    result = f"{title} {mark}{tokens} {cache}"
    for field, size in [(tok(engine.get('prefill_tokens')), 8), (rate_text(engine.get('prefill_tps')), 7),
                        (rate_text(engine.get('decode_tps')), 6), (rate_text(engine.get('ttft_ms')), 7)]:
        if len(result) + 1 + size > width:
            break
        result += f' {field:>{size}}'
    return result


def after_recovery(rows, cycle):
    if not cycle or 'recovered' not in cycle['times']:
        return '—'
    after = cycle['times']['recovered']
    following = sorted((j for j in rows if j['run'] == cycle['run'] and j['id'] != cycle['id']
                        and j['times'].get('selected', -1) >= after),
                       key=lambda j: (j['times']['selected'], j['id']))
    parts = []
    for row in following[:2]:
        if row['kind'] != 'swift':
            break
        # Suppress the first-follow-up claim if a bounded history has lost intermediate jobs.
        if row['id'] != cycle['id'] + 1 + len(parts):
            break
        engine = row.get('engine') or {}
        prefix = hybrid_cache(engine)
        cache = f"~{prefix} {tok(engine.get('cached_tokens'))}" if engine else '—'
        parts.append(f"#{row['id']} {cache}  wait {hybrid_wait(row)}")
    return '   '.join(parts) or '—'


def hybrid_panel(frame, hybrid, width):
    live, rows = hybrid['live'] or {}, hybrid['rows']
    pending, active = live.get('pending'), live.get('active')
    state = live.get('state', '—')
    main = {True: 'FROZEN', False: 'THAWED'}.get(live.get('frozen'), '—')
    swift = [job for job in active or [] if job['kind'] == 'swift']
    child = next((j for j in active or [] if j['kind'] == 'glimmer'), None)
    caps = '  '.join(f'#{i} {tok(n)}' for i, n in enumerate(hybrid['caps'])) or '—'
    if live.get('failure'):
        state += ' ' + live['failure']
    if not live:
        state = '—   no fresh gateway log'
    colour = YELLOW if state in ('LOG GAP', 'CLOSED') or live.get('failure') else CYAN
    def label(name, text, priority=2):
        frame.add(priority, f'  {BOLD}{name:<10}{RESET}{text}')
    def task(job):
        return f"#{job['id']} {hybrid_seconds(job['elapsed'])}"
    queue = '—' if pending is None else str(len(pending))
    waiting = '   '.join(j['kind'].capitalize() + ' ' + task(j) for j in (pending or [])[:3])
    port = f":{live['port']} " if 'port' in live else ''
    label('Gateway', f'{port}{colour}{state}{RESET}   queue {queue}   {waiting}')
    label('Swift', f'{main}   slots  {caps}   configured tokens')
    admitted = '—' if active is None else str(len(swift))
    details = '   '.join(f"{task(j)}  wait {hybrid_wait(j)}" for j in swift)
    label('Admitted', f"Swift {admitted}   {details}")
    stage = '—' if active is None else 'no active job'
    if child:
        phase = {'glimmer': 'FORWARD', 'spawn': 'LOADING'}.get(child['phase'], child['phase'].upper())
        if child['phase'] == 'glimmer' and child.get('engine_phase'):
            phase += ' / ' + child['engine_phase'].upper()
        reaped = '   reaped' if child['reaped'] else ''
        stage = (f"#{child['id']}   {CYAN}{phase}{RESET} {hybrid_seconds(child['phase_ms'])}"
                 f"   wait {hybrid_wait(child)}{reaped}")
    label('Glimmer', stage)
    change = live.get('change', {})
    pressure = hybrid_pressure(change)
    label('Memory', pressure, 2.1)
    special = [j for j in rows if j['kind'] == 'glimmer']
    cycle = next((j for j in special if 'spawn' in j['times']), None)
    rejected = next((j for j in special if 'reason' in j or j.get('status', 200) != 200), None)
    line = times = footprint = '—'
    def job_number(job):
        return ('*' if job['run'] != live.get('run') else '') + '#' + str(job['id'])
    if cycle:
        t = cycle['times']
        engine = cycle.get('engine', {})
        def elapsed(field):
            return hybrid_seconds(cycle.get(field))
        reaped = 'reaped' if 'reaped' in t else 'exit unconfirmed'
        recovered = 'recovered' if 'recovered' in t else 'recovery unconfirmed'
        line = (f"{job_number(cycle)}  {cycle.get('status', '—')}   load {elapsed('load')}   "
                f"engine {hybrid_seconds(engine.get('duration_ms'))}   unload {elapsed('unload')}  {reaped}")
        if width >= 110:
            line += f"   in {tok(engine.get('prompt_tokens'))}  out {tok(engine.get('generated_tokens'))}"
        times = (f"freeze {elapsed('pause')}   thaw to {recovered} {elapsed('resume')}"
                 f"   forward {elapsed('forward')}")
        if width >= 100:
            times += f"   wait {hybrid_wait(cycle)}"
        low = '—' if 'low' not in cycle else f"{cycle['low']/1024:.2f} GiB"
        footprint = f"min avail {low}"
        if cycle['memory']:
            summary = hybrid_pressure(cycle['memory'])
            if width < 110:
                summary = summary.replace('swap in/out', 'in/out').replace('PSI some/full', 'PSI').split('  in ')[0]
            footprint += '   ' + summary
        else:
            levels = [tok(cycle.get(field + '_ram')) for field in ('frozen', 'ready', 'recovered')]
            footprint += '   MiB freeze/ready/recovered ' + '/'.join(levels)
    label('Last load', line, 2.1)
    label('Swift', times, 2.2)
    label('Host', footprint, 3.1)
    label('Next jobs', after_recovery(rows, cycle), 2.25)
    failure = '—' if not rejected else (f"{job_number(rejected)}  {rejected.get('status', '—')}  "
                                         f"{hybrid_reason(rejected)}  wait {hybrid_wait(rejected)}")
    label('Last fail', failure, 2.1)
    header = '  End      Model   Job   HTTP   GW wait     Input    Out Prefix         Cached'
    for column in ('    Fresh', '     P/s', '    D/s', ' TTFT ms'):
        if len(header + column) > width:
            break
        header += column
    frame.add(2.3, GREY + header + RESET)
    for i in range(8):
        line = hybrid_job(rows[i], width, rows[i]['run'] != live.get('run')) if i < len(rows) else ''
        frame.add(2.4 + i * .35, line)
    legend = 'P/s fresh prefill   D/s decode   TTFT engine' if width >= 110 else 'h for details'
    previous = sum(1 for row in rows if row['run'] != live.get('run'))
    note = f'   * prior jobs {previous}' if previous else ''
    if hybrid.get('archive_missing'):
        note += '   archive unavailable'
    frame.add(2.35, f"  {GREY}~ time match   {legend}   unmatched {len(hybrid['unmatched'])}{note}{RESET}")


def hybrid_engines(hybrid):
    """Keep both simultaneous finishes readable even if neither can be attached to a job."""
    records = [(e, 'unmatched') for e in hybrid['unmatched']]
    records.extend((j['engine'], f"~#{j['id']}") for j in hybrid['rows'] if j.get('inferred'))
    return sorted(records, key=lambda item: -item[0]['ms'])


def engine_journal(frame, hybrid, page):
    records = hybrid_engines(hybrid)
    pages = max(1, (len(records)+5)//6)
    page = min(page, pages-1)
    frame.add(1, f'  {CYAN}Gufo {page+1}/{pages}{RESET}   [ older   ] newer    ~ time match   times in ms')
    for e, match in records[page*6:page*6+6]:
        frame.add(2, f"  {BOLD}{clock(e['ms']/1000)}  {e['request']:<9}{RESET} {match:<10}  "
                  f"{hybrid_cache(e):<12}  {tok(e.get('cached_tokens'))} / {tok(e.get('prompt_tokens'))} cached")
        frame.add(2, f"    fresh {tok(e.get('prefill_tokens'))} at {rate_text(e.get('prefill_tps'))} tok/s"
                  f"   out {tok(e.get('generated_tokens'))} at {rate_text(e.get('decode_tps'))} tok/s")
        frame.add(2, f"    queue {e.get('queue_ms', '—')}   TTFT {e.get('ttft_ms', '—')}   "
                  f"restore {e.get('cache_restore_ms', '—')}   batch {e.get('batch_width', '—')}")
    if not records:
        frame.add(2, '  No Gufo completion in this window')


def hybrid_journal(frame, hybrid, page, width):
    """Keep job identity, gateway time and engine time separate, including on narrow terminals."""
    rows = hybrid['rows']
    pages = max(1, (len(rows) + 3) // 4)
    page = min(page, pages - 1)
    frame.add(1, f'  {CYAN}Jobs {page+1}/{pages}{RESET}    [ older   ] newer     ~ time match   times in ms')
    for i, row in enumerate(rows[page*4:page*4+4]):
        priority = 1.1 + i * .1
        def add(text):
            frame.add(priority, '    ' + text)
        engine = row.get('engine', {})
        run = datetime.datetime.fromtimestamp(row['run']/1000).strftime('%m-%d %H:%M:%S')
        frame.add(priority, f"  {BOLD}{row['kind'].capitalize()} #{row['id']}{RESET}  "
                  f"{clock(row['ended']/1000)}  HTTP {row.get('status', '—')}  "
                  f"wait {hybrid_wait(row)}  total {hybrid_seconds(row.get('totalMs'))}  run {run}")
        if row.get('reason'):
            add(YELLOW + hybrid_reason(row) + RESET)
        if row['kind'] == 'glimmer':
            def spans(*fields):
                return '  '.join(f'{key} {hybrid_seconds(row.get(key))}' for key in fields)
            add(spans('load', 'forward', 'unload') + ('  reaped' if 'reaped' in row['times'] else ''))
            add(spans('pause', 'resume') + f"  min available {tok(row.get('low'))} MiB")
            add(hybrid_pressure(row['memory']))
        if engine:
            src = '~' + engine['request'] if row.get('inferred') else 'timings'
            add(f"{src}  input {tok(engine.get('prompt_tokens'))}  {hybrid_cache(engine)} "
                f"{tok(engine.get('cached_tokens'))}  fresh {tok(engine.get('prefill_tokens'))}  "
                f"out {tok(engine.get('generated_tokens'))}")
            add(f"prefill {rate_text(engine.get('prefill_tps'))} tok/s   decode {rate_text(engine.get('decode_tps'))}"
                f" tok/s   engine {engine.get('duration_ms', '—')} ms")
            if row.get('inferred'):
                add(f"Gufo queue {engine.get('queue_ms', '—')}   TTFT {engine.get('ttft_ms', '—')}   "
                    f"restore {engine.get('cache_restore_ms', '—')}   batch {engine.get('batch_width', '—')}")
    for e in hybrid['unmatched'][:2]:
        frame.add(1.8, f"  Unmatched {e['request']}   {hybrid_cache(e)}   input {tok(e.get('prompt_tokens'))}"
                  f"   cached {tok(e.get('cached_tokens'))}   fresh {tok(e.get('prefill_tokens'))}")


def slot_count_text(slots):
    if slots is None:
        return ''
    observed = [s.get('observed', s.get('running')) for s in slots]
    busy = None if None in observed else sum(observed)
    return f'   {tok(busy)}/{len(slots)} busy'


def auxiliary_timing(last, offset):
    if last is None:
        return ''
    elapsed = last.get('server_elapsed')
    timing = '—' if elapsed is None else f'{elapsed*1000:.0f} ms' if elapsed < 10 else duration(elapsed)
    return (f'   {GREY}last{RESET} {completion_clock(last, offset)}   {timing}'
            f'   {tok(last.get("input"))} tokens')


def served_names(model, budget):
    """Keep the distinguishing part of a second served name within the title."""
    if budget <= 0 or model == '—':
        return ''
    if len(model) <= budget:
        return model
    primary, *aliases = model.split(', ')
    suffix = ''
    if aliases:
        suffix = f' (+{len(aliases)})'
        if len(aliases) == 1:
            other = aliases[0]
            shared = os.path.commonprefix((primary, other))
            tail = ', …' + other[len(shared):]
            if shared and len(other) > len(shared) and len(primary + tail) <= budget:
                return primary + tail
        if len(suffix) >= budget:
            suffix = ''
    room = budget - len(suffix)
    return (primary if len(primary) <= room else primary[:room-1] + '…') + suffix


def infrastructure_frame(snap, width, height, ui):
    """The host overview. Active endpoints share a row budget. Past has its own display limit."""
    frame, _ = _infrastructure_lines(snap, width, height, ui, RECENT_ROWS)
    # A short window first gives up the detail rows of slots without data (all —), from the bottom up.
    for row in [r for r in reversed(frame.rows) if r[3] == 'slot-detail:empty']:
        if len(frame.rows) < height:
            break
        frame.rows.remove(row)
    # In a short window every history first shrinks, one row at a time for all endpoints alike, down to
    # RECENT_ROWS_MIN rows. The LEDs are the instrument's character.
    for index in range(RECENT_ROWS - 1, RECENT_ROWS_MIN - 1, -1):
        if len(frame.rows) < height:
            break
        frame.rows = [r for r in frame.rows if not (isinstance(r[3], str) and r[3].startswith('recent:')
                                                    and not r[3].endswith(':title') and r[0] >= 4.2 + index / 100 - 1e-9)]
    # If both hosts together overflow by only one or two lines, one less
    # history row per host saves a complete three-line LED group. Keep the
    # same budget for every endpoint, independent of activity.
    if len(frame.rows) >= height:
        shorter = [r for r in frame.rows if not (isinstance(r[3], str) and r[3].startswith('recent:')
                                                 and r[0] >= 4.2 + (RECENT_ROWS_MIN - 1) / 100 - 1e-9)]
        if len(shorter) < height and len(frame.rows) - len(shorter) >= 2:
            frame.rows = shorter
    # Drop complete three-line displays in short windows, leaving room for the endpoint states.
    for group in dict.fromkeys(r[3] for r in reversed(frame.rows) if isinstance(r[3], tuple)):
        if len(frame.rows) < height:
            break
        frame.rows = [r for r in frame.rows if r[3] != group]
    footer = 'r reset   p pause   q quit     — unavailable'
    if not snap.get('hybrid_only'):
        footer = 'i local detail   ' + footer
    if any((h.get('hybrid') or {}).get('passive') for h in snap['hosts']):
        footer = 'h jobs   e Gufo   [ older   ] newer   r reset   p pause   q quit   — unavailable'
    return frame.lines(width, height, [f'{GREY}{footer}{RESET}'])


def _infrastructure_lines(snap, width, height, ui, history_rows):
    from infrastructure import STALE_SECONDS
    frame = Frame()
    blocks = []
    def reading(value, unit='', digits=0):
        return '—' if value is None else f'{value:.{digits}f}{unit}'

    def memory_bar(used, total):
        if width < 96 or used is None or not total:
            return ''
        return '  ' + bar(used/total, 12, CYAN)

    def endpoint(label, state, model, slots, rates, history, pool, age=None, model_file=None, image=False,
                 strata=False, outside=None, embedding=False, alternatives=(), switching=None, client=None,
                 boundaries=(), shown_label=None, ram_reports=None, queued=None,
                 request_mode=False, crucible_pool=None, kv_warning=None, cpu_helper=False, detail=None,
                 telemetry=None):
        colour = GREEN if state in ('ready', 'ready · image generation', 'ready · embeddings') else YELLOW
        if switching:
            state, colour = f'switching to {switching}', YELLOW
        sampled = f'{GREY} {duration(age)} ago{RESET}' if age is not None and 'stale' in state else ''
        if embedding and state.startswith('ready'):
            state = 'ready'                     # the title already says Embeddings
        state = state.replace(' · ', ', ')      # `ready, metrics unavailable`: fields stay three spaces apart
        model = printable_model(model or '—')
        # One status line: state, slot occupancy, whether this computer reaches the endpoint, the served names.
        busy_text = slot_count_text(slots)
        if queued is not None:
            busy_text += f'   {tok(queued)} queued'
        if telemetry is not None:
            busy_text += f'   decoders {tok(telemetry.get("active_decoders"))}'
            if telemetry.get('metrics_warning'):
                busy_text += f'   {YELLOW}{telemetry["metrics_warning"]}{RESET}'
            elif telemetry.get('gauge_fields'):
                busy_text += '   metrics fallback'
        if kv_warning:
            busy_text += f'   {YELLOW}{kv_warning}{RESET}'
        client_part = f'   {client_text(client, STALE_SECONDS)}' if client else ''
        title = f'  {shown_label or BOLD + label + RESET}   {colour}{state}{RESET}{sampled}{busy_text}{client_part}'
        reports = f'   {GREY}RAM reports {ram_reports}{RESET}' if ram_reports else ''
        names = served_names(model, width - visible(title + reports) - 3)
        title += (f'   {names}' if names else '') + reports
        recent = sorted((r for r in history if r.get('end') is not None and r.get('status') not in ('lost', 'unseen')),
                        key=lambda r: r['end'], reverse=True)
        if embedding or cpu_helper:
            # Auxiliary services keep one status line, with timing only for an observed request.
            last = recent[0] if recent else None
            frame.add(2, title + auxiliary_timing(last, snap['wall_offset']))
            return
        frame.add(2, title)
        if alternatives:
            # Another profile of this place whose unit failed or is stopping; profiles at rest are not named.
            frame.add(3, f'    {RED}profile{RESET}  ' + ', '.join(alternatives))
        if model_file and model_file != model:
            filename = ''.join(c for c in model_file if c.isprintable())
            frame.add(3, f'    Weights  {filename}')
        if detail:
            frame.add(3, '    ' + speculation_line(detail))
        if crucible_pool is not None:
            tokens = crucible_pool.get('tokens') or {}
            sessions = crucible_pool.get('sessions') or {}
            total, active = tokens.get('total_tokens'), tokens.get('active_tokens')
            share = active / total if type(active) in (int, float) and type(total) in (int, float) and total else None
            fill = f'{bar(share, 12, CYAN)} ' if width >= 100 and share is not None else ''
            age_label = ''
            if telemetry and 'pool_age' in telemetry:
                seconds = telemetry['pool_age']
                age_label = f'{"current" if seconds <= 1 else "sample"} {seconds:.1f}s  '
            pool_title = f'    Shared KV pool  {age_label}'
            allocation = (f'active {tok(active)} / {tok(total)} tokens'
                          f' · cached {tok(tokens.get("cached_tokens"))} · free {tok(tokens.get("free_tokens"))}')
            if visible(pool_title + fill + allocation) > width:
                fill = ''
            frame.add(3, pool_title + fill + allocation)
            segments = crucible_pool.get('segments') or {}
            if segments:
                line = (f'    Sessions {tok(sessions.get("active_streams"))}/{tok(sessions.get("max_streams"))}'
                        f' · segments {tok(segments.get("allocated_segments"))}/{tok(segments.get("max_segments"))}'
                        + (f' · {tok(sessions.get("paused_count"))} paused' if sessions.get('paused_count') else '')
                        + (f' · {segments["pressure_state"]}' if segments.get('pressure_state') else ''))
                if 'allocated_bytes' in segments and 'max_bytes' in segments:
                    size = f' · KV {segments["allocated_bytes"]/2**30:.2f}/{segments["max_bytes"]/2**30:.2f} GiB'
                    if visible(line + size) <= width:
                        line += size
                frame.add(3, line)
            stats = crucible_pool.get('stats') or {}
            if stats:
                line = (f'    KV totals  grow {tok(stats.get("segment_expands"))}'
                        f' · shrink {tok(stats.get("segment_shrinks"))}'
                        f' · pages evicted  cold {tok(stats.get("cold_evictions"))}'
                        f' · pressure {tok(stats.get("pressure_shrink_evicted_pages"))}'
                        f' · idle {tok(stats.get("idle_shrink_evicted_pages"))}')
                extra = f' · preempt {tok(stats.get("preemptions"))}'
                frame.add(3, line + (extra if visible(line + extra) <= width else ''))
        elif kv_warning and telemetry and telemetry.get('pool_rows'):
            for field in ('Shared KV pool', 'Sessions', 'KV totals')[:telemetry['pool_rows']]:
                frame.add(3, f'    {GREY}{field}  —{RESET}')
        elif pool is not None:
            # With a unified KV cache every slot reports the whole pool as its n_ctx; the slots share it.
            held = [s.get('occupancy') for s in slots or []]
            if held and all(h is not None for h in held):
                share = sum(held)/pool if pool else None
                colour = level(None if share is None else 100*share, 75, 90)
                fill = f'{bar(share, 12, colour)} ' if width >= 100 and share is not None else ''
                frame.add(3, f'    Shared KV pool  {fill}{tok(pool)} cells   slots hold {tok(sum(held))}'
                             + (f' {colour}{100*share:.1f}%{RESET}' if share is not None else ''))
            else:
                frame.add(3, f'    Shared KV pool  {tok(pool)} cells')
        # Live state first, then the finished requests below it. A server without slots (stopped, or an engine
        # without /slots) has no slot rows; the status line says what it is.
        if slots is None and image:
            frame.add(6, f'    {GREY}image generation: no slots or token counters; finished images from the journal{RESET}')
        elif slots is not None:
            sizes = {s.get('n_ctx') for s in slots}
            limit = next(iter(sizes)) if pool is None and len(sizes) == 1 else None
            head = (f'context / {tok(limit)}' if limit else 'context tokens' if pool is not None else 'context')
            fill = 11 if width >= 100 and pool is None else 0
            identity_width = 9 if request_mode else 5
            heading = 'request' if request_mode else 'pool' if telemetry is not None else 'slot'
            columns = ('prompt', 'done', 'output') if request_mode else ('prefix', 'fresh', 'req')
            frame.add(4, f'    {GREY}{heading:<{identity_width}} {"phase":<9}{head:<{fill + 16}}'
                         + ''.join(f'{name:>9}' for name in columns) + RESET)
            for slot in slots:
                slot_row(slot, pool, fill, request_mode)
        if strata:
            # Always present for a Strata server, so nothing moves when a request runs outside its slots.
            frame.add(4, '    ' + outside_slots_text(outside))
        # The last finished requests stay until newer ones replace them. The block keeps its height and fills
        # with older requests as they accumulate.
        recent = recent[:history_rows]
        header, rows, source = recent_table_rows(recent, width, snap['wall_offset'])
        rows = mark_boundaries(recent, rows, boundaries, snap['wall_offset'], history_rows)
        if (recent or slots is not None or image) and visible(header) <= width:
            blocks.append(label)
            if source and visible(header) + len(source) + 3 <= width:
                header += f'   {source}'
            frame.add(4.2, GREY + header + RESET, f'recent:{label}:title')   # dropped with the last of its rows
            for index in range(history_rows):
                text = rows[index] if index < len(rows) else (
                    f'    {GREY}no finished request since InferDeck started{RESET}' if index == 0 else '')
                frame.add(4.2+index/100, text, f'recent:{label}')
            recent = []
        if recent:
            # Narrower than the table: the table's words, one or two lines per request, the sources once above.
            sources = ', '.join(dict.fromkeys(SOURCES.get(r.get('source'), str(r.get('source'))) for r in recent))
            frame.add(4.2, f'    {GREY}recent requests   {sources}{RESET}', f'recent:{label}:title')
        for index, row in enumerate(recent):
            priority = 4.2+index/10
            word = result_word(row)
            ended = completion_clock(row, snap['wall_offset'])
            title = f'    {word + " " if word else ""}{ended}   req {task_text(row["task"])}   dur {row_timing(row)}'
            if row.get('kind') == 'image':
                frame.add(priority, f'{title}   {image_details(row)}', f'recent:{label}')
                continue
            share = reuse_percent(row.get('cached'), row.get('input')) or '—'
            kind = row_prefill_kind(row)
            counts = (f'prompt {tok(row.get("input"))}   reuse {share}'
                      f' {PREFILL_KIND_STYLE[kind]}{kind}{RESET}')
            fresh, output = tok(row.get('new')), tok(row.get('output'))
            if row.get('source') == 'slots' and row.get('input') is None:
                fresh = ('≥' + fresh) if row.get('new') else '—'
            if not row.get('output_exact'):
                output = ('≥' + output) if row.get('output') else '—'

            def history_rate(kind):
                value = row.get(kind + '_rate')
                prefix = '~' if value is not None and not row.get(kind + '_exact') else ''
                text = prefix + rate_text(value)
                if kind == 'prefill' and value is not None and (row.get('new') or 0) < TINY_PREFILL:
                    text = f'({text})'          # under one batch: start-up cost, not throughput
                return text
            # Column names as labels and values as in the table (rates in tok/s), so 80 columns hold the line.
            rates_text = (f'fresh {fresh}   prefill {history_rate("prefill")}   output {output}'
                          f'   decode {history_rate("decode")}')
            if row.get('engine_first_token_s') is not None:
                rates_text += f'   TTFT {first_token_text(row["engine_first_token_s"])}'
            if row.get('repeat_coverage') is not None:
                rates_text += f'   repeat {row["repeat_coverage"]:.1%}'
            if visible(f'{title}   {counts}   {rates_text}') <= width:
                frame.add(priority, f'{title}   {counts}   {rates_text}', f'recent:{label}')
            else:
                frame.add(priority, f'{title}   {counts}', f'recent:{label}')
                frame.add(priority, '        '+rates_text, f'recent:{label}')

    def slot_row(slot, pool, fill, request_mode=False):
        """One row per slot in fixed columns; the table header above names them. An idle slot keeps its row."""
        observed = slot.get('observed', slot.get('running'))
        phase = slot.get('activity') or slot.get('phase') or 'unknown'
        if observed is None and phase not in ('offline', 'no data', 'paused', 'resuming'):
            phase = 'unknown'
        used, n_ctx = slot.get('occupancy'), slot.get('n_ctx')
        share = used/n_ctx if pool is None and n_ctx and used is not None else None
        colour = level(None if share is None else 100*share, 75, 90)
        context = f'{bar(share, 10, colour)} ' if fill else ''
        percent_text = (f'{GREY if share == 0 else colour}{100*share:.1f}%{RESET}' if share is not None
                        else ('' if pool is not None else '—'))
        task = task_text(slot.get('task')) if observed and slot.get('task') is not None else '—'
        identity = slot.get('request_label')
        if identity is None:
            identity = f"#{slot['id']}" if slot.get('id') is not None else '—'
        identity_width = 9 if request_mode else 5
        values = ((tok(slot.get('input')), tok(slot.get('progress')), tok(slot.get('decoded')))
                  if request_mode else (tok(slot.get('cached')), tok(slot.get('processed')), task))
        amount = ('~' if slot.get('context_estimate') else '') + tok(used)
        line = (f'    {identity:<{identity_width}} {phase:<9}{context}{amount:>9}'
                f'{" " * max(0, 7 - visible(percent_text))}{percent_text}'
                + ''.join(f'{value:>9}' for value in values))
        age_progress = slot.get('unchanged')
        # Prefill advances in batches (a batch can take seconds at ~450 tok/s), so a quiet
        # interval there is normal batching, not a stall; only flag decode/assigned quiet.
        if observed and age_progress is not None and age_progress >= 3 and phase != 'prefill':
            line += f'   no observed token progress {duration(age_progress)}'
        frame.add(4, line)

    title = f'{BOLD}InferDeck{RESET} {GREY}{VERSION}{RESET}'
    right = (f'{YELLOW}PAUSED{RESET}   ' if ui.get('paused') else '') + clock(snap['now'] + snap['wall_offset'])
    frame.add(0, title + ' ' * max(3, width - visible(title) - visible(right)) + right)   # the clock closes the row
    for host in snap['hosts']:
        hybrid = host.get('hybrid') or {}
        if ui.get('jobs') and not hybrid.get('passive'):
            continue
        age = host['age']
        status = host['state']
        if age is not None and age > STALE_SECONDS:      # only old readings are worth a note
            status = ', '.join(filter(None, (status, f'stale {duration(age)} ago')))
        title = host['name'] + (f'  {RESET}{GREY}{host["platform"]}' if host['platform'] else '')
        frame.add(1, rule(title, width, CYAN, status))
        if hybrid.get('passive') and ui.get('jobs'):
            if ui['jobs'] == 'e':
                engine_journal(frame, hybrid, ui.get('page', 0))
            else:
                hybrid_journal(frame, hybrid, ui.get('page', 0), width)
            continue
        hw = host['hardware']
        if width >= 80 and height >= 24:
            # One group per three-line LED row: a short window drops the wrapped lower rows first and keeps the
            # first row with the temperatures, instead of losing the whole display.
            for index, row in enumerate(host_led_rows(host, width, not ui.get('plain'))):
                frame.add(3, row, ('host-led', host['name'], index // 3))
        trend = host.get('trend') or {}
        if host['platform']:
            host_grid(frame, host, trend, width, snap['wall_offset'])
        process_rows = host.get('process_rows')
        unmatched = False
        for index, process in enumerate(process_rows or []):
            more = host.get('process_more') if index == len(process_rows)-1 else 0
            more_text = f'   {GREY}+{more} more{RESET}' if more else ''
            label = f'  {"PID" if index == 0 else "":<{GRID_LABEL}}'
            if process is None:
                # An empty place: the PID row says no process (—), a further row stays reserved but blank.
                frame.add(3, f'{label}{"—" if index == 0 else "":>{GRID_NOW}}{more_text}')
                continue
            name = ''.join(c for c in process['name'] if c.isprintable())
            file = ''.join(c for c in (process.get('model_arg') or '') if c.isprintable())
            # The model file the GPU process loaded says what runs; the process name only when it names no file.
            what = file or f'{GREY}{name}{RESET}'
            if host.get('process_stale'):
                # The host sends no process list right now: the row keeps its place, greyed, and says it is old.
                frame.add(3, f'{label}{GREY}{process["pid"]:>{GRID_NOW}}  {file or name}  stale{RESET}{more_text}')
                continue
            # An engine may own the GPU long before it owns a listening socket.
            if process.get('ports') == [] and (file or name in ('crucible', 'gufo', '.gufo-wrapped',
                                                              'llama-server', 'ninfer-serve', 'ollama')):
                unmatched = True
                what = f'{GREY}GPU · no endpoint match{RESET}  {what}'
            frame.add(3, f'{label}{process["pid"]:>{GRID_NOW}}  {what}{more_text}')
        for port, pid, name in host.get('unknown') or []:
            safe = ''.join(c for c in name if c.isprintable())[:48]
            address = f' :{port}' if port else ''
            frame.add(3, f'  {safe}{address}  PID {pid}  {YELLOW}unverified · no telemetry{RESET}')
        if host.get('discovery_available') is False:
            frame.add(3, f'  {YELLOW}Listener discovery unavailable{RESET}')
        if hybrid.get('passive'):
            hybrid_panel(frame, hybrid, width)
            continue
        # Profiles at rest, a group without a chosen profile and test servers that ended are not shown.
        listed = [ep for ep in host['endpoints'] if ep.get('no_profile') or not (ep.get('standby') or
                   (ep.get('discovered') and ep.get('gone')))]
        # Only configured services have a persistent offline status. Retired discoveries belong in Past.
        if not listed and not unmatched and not host.get('unknown'):
            frame.add(3, '  No inference endpoint observed')
            if host.get('candidates'):
                # These addresses are asked directly; a server on any other port is found by its process.
                found = (f'   {GREY}other ports: found by their process{RESET}'
                         if host.get('discover') and width >= 100 else '')
                frame.add(6, '    ' + ', '.join(host['candidates']) + found)

        def add_endpoint(ep):
            if ep.get('no_profile'):
                # No profile runs and a start failed: the one case in which the group's state is worth a line.
                frame.add(2, f'  {BOLD}{ep["group"].capitalize()}{RESET}  {RED}no profile running{RESET}   '
                             + ', '.join(ep.get('alternatives') or ()))
                return
            engine = ep.get('engine') or ep['adapter']
            engine = ENGINE_NAMES.get(engine, engine)
            # The title names engine and port; an embedding server says so instead. The configured name stays the
            # block's key. A switch between profiles shows as `switching to …`.
            address = ep.get('address') or f':{ep.get("port")}'
            shown = BOLD + (f'{ep["name"]} CPU   {engine} {address}' if ep.get('cpu_helper') else
                            f'Embeddings   {engine}' if ep.get('embedding') else
                            f'{engine} {address}' if ep.get('port') else engine) + RESET
            # The names a server answers to are left out where a process row shows the model file it loaded.
            loaded = any(p and ep.get('port') in (p.get('ports') or []) and p.get('model_arg')
                         for p in host.get('process_rows') or [])
            served = '' if loaded and not ep.get('embedding') else ', '.join(ep['models'] or [])
            endpoint(ep['name'], ep['state'], served,
                     ep['slots'], ep['rates'], ep['history'], ep['kv_pool'], ep['age'], ep.get('model_file'),
                     ep.get('image', False), ep.get('strata', False), ep.get('outside'), ep.get('embedding', False),
                     ep.get('alternatives') or (), ep.get('switching'), ep.get('client'),
                     ep.get('boundaries') or (), shown, ep.get('ram_reports'), ep.get('queued'),
                     ep.get('request_mode', False), ep.get('crucible_kv_pool'), ep.get('kv_warning'), ep.get('cpu_helper'), ep.get('detail'),
                     ep if ep.get('aggregate') else None)

        for ep in listed:
            if not ep.get('embedding'):
                add_endpoint(ep)
        # Keep completed work without allocating LEDs or slots for past servers.
        past = list(host.get('retired') or [])
        for ep in host['endpoints']:
            if ep.get('standby') and not ep.get('discovered'):
                past.extend(dict(r, port=ep['port']) for r in ep['history'] if r.get('end') is not None)
        if past:
            past = sorted(past, key=lambda r: r['end'], reverse=True)[:min(history_rows, PAST_ROWS)]
            header, rows, _ = recent_table_rows(past, width - 8, snap['wall_offset'])
            frame.add(3.8, f'  {GREY}Past    {header}{RESET}', 'recent:past:title')
            for index, (record, line) in enumerate(zip(past, rows)):
                frame.add(4.2 + index / 100, f"  {record['port']:>5} {line}", 'recent:past')
        for ep in listed:
            if ep.get('embedding'):
                add_endpoint(ep)
    return frame, len(blocks)


def client_text(client, stale_after):
    """Whether this computer reaches the endpoint at the address its clients use. It names what was observed
    (refused, no answer, an HTTP status), not a cause: a tunnel, a proxy or a port can be behind any of them."""
    where = f'{client["origin"]} → {client["target"]}   '
    if client.get('ok') is None and not client.get('text'):
        return f'{GREY}{where}checking{RESET}'
    if client['ok']:
        result = f'{GREEN}HTTP {client["code"]}{RESET}{GREY}   {client["ms"]} ms'
        result += '   no key sent' if client['code'] in (401, 403) else ''
        result += RESET
    elif client.get('code') is not None:
        result = f'{YELLOW}HTTP {client["code"]}{RESET}'
    else:
        result = f'{RED}{client["text"]}{RESET}'
    age = client.get('age')
    if age is not None and age > stale_after:
        result += f'{GREY}   checked {duration(age)} ago{RESET}'
    return GREY + where + RESET + result


def printable_model(value):
    return ''.join(c for c in str(value) if c.isprintable())


def render(snap, width, height, ui=None):
    """The whole screen as exactly `height` lines of exactly `width` visible characters."""
    ui = ui or {}
    width, height = max(1, width), max(1, height)
    frame = Frame()
    if snap.get('local_host') and ui.get('infrastructure', snap.get('overview_default', False)):
        return infrastructure_frame(snap, width, height, ui)
    wide = width >= 96                      # GPU and System side by side
    graph = 40 if width >= 150 else 30 if width >= 110 else 20 if width >= 80 else 10
    now, offset = snap['now'], snap['wall_offset']
    wall = lambda t: None if t is None else t+offset

    # 1. header
    state = f'{YELLOW}{REVERSE} PAUSED {RESET} ' if ui.get('paused') else ''
    demo = f'{MAGENTA}{REVERSE} DEMO {RESET} ' if snap.get('demo') else ''
    left = (f"{BOLD}InferDeck{RESET} {GREY}{VERSION}{RESET}  {clock(now+offset)}  {demo}{state}"
            f"{GREY}up {duration(now-snap['started'])}{RESET}")
    keys = f"{GREY}h history  e events  p pause  ? help  q quit{RESET}" if width >= 100 else f'{GREY}? help  q quit{RESET}'
    if snap.get('local_host'):
        keys = 'i infrastructure  ' + keys
    if visible(left) + visible(keys) + 2 > width:
        keys = keys.replace('  ', ' ')
    if visible(left) + visible(keys) + 2 > width:
        # Long release identifiers must leave room for navigation and the pause indicator.
        left = f"{BOLD}InferDeck{RESET} {GREY}{VERSION}{RESET}  {demo}{state}".rstrip()
    frame.add(0, spread(left, keys, width))

    servers = snap['servers']
    online = [s for s in servers if s['state'] in ('online', 'loading')]
    offline = [s for s in servers if s['state'] not in ('online', 'loading')]
    busy_first = sorted((s for s in online if not s.get('embedding')),
                        key=lambda s: (s['kind'] != 'llama.cpp', not any(sl['running'] for sl in s.get('slots') or [])))
    for rank, server in enumerate(busy_first):
        shift = rank*0.5
        if server['kind'] == 'llama.cpp':
            llama_panel(frame, snap, server, width, graph, shift, wall, big=(('plain' if ui.get('plain') else 'led') if width >= 100 and height >= 24 else False))
        else:
            ollama_panel(frame, server, width, shift)
    for server in online:
        if server.get('embedding'):
            busy = slot_count_text(server.get('slots') or None)
            last = max((r for r in server.get('history') or [] if r.get('end') is not None
                        and r.get('status') == 'embed'), key=lambda r: r['end'], default=None)
            frame.add(2, f" {BOLD}Embeddings{RESET}   {server['label']}   {server['state']}{busy}"
                      f"   {printable_model(server.get('model') or '—')}" + auxiliary_timing(last, offset))
    if not servers:
        frame.add(1, f"{GREY}no server configured (use --llamacpp-url){RESET}")
    elif not online:
        frame.add(1, rule('servers', width, GREY))
        frame.add(1, f" {GREY}no inference server reachable · polling every few seconds{RESET}")
        temps = temperature_fields(snap, ghost=not ui.get('plain')) if width >= 118 and height >= 24 else None
        for row, text in enumerate(temps or []):                 # the two temperatures stay on screen without a server
            frame.add(2+row*0.1, ' '*(width-visible(text))+text)

    hardware_panel(frame, snap, width, wide, graph)
    if ui.get('help'):
        help_panel(frame, width)
    else:
        if ui.get('history', True):
            history_panel(frame, snap, busy_first, width, wall)
        if ui.get('events', True):
            events_panel(frame, snap, width, wall)

    # 7. warnings and offline servers, pinned to the bottom row
    footer = footer_line(snap, offline, width)
    return frame.lines(width, height, [footer] if height >= 3 else [])


def llama_panel(frame, snap, server, width, graph, shift, wall, big=False):
    group = f"srv{server['port']}"
    process = (snap['processes'].get(server['port']) or {}) if server.get('local_machine', True) else {}
    title = printable_model(server.get('model') or 'model ?')
    if server.get('quant'):
        title += f"  {server['quant']}"
    engine = server.get('engine') or 'llama.cpp'
    if engine == 'Strata' and str(process.get('name') or '').lower().startswith('strata-poly'):
        engine = 'PolyStrata'                    # the same server runs Strata's engine or PolyStrata's
    right = f"{engine} {server['label']}"
    if server.get('engine_version') and width >= 140:
        right = f"{engine} {server['engine_version'][:24]} · {server['label']}"
    if server.get('n_ctx'):
        right += f" · n_ctx {tok(server['n_ctx'])}"
    if process.get('pid'):
        right += f" · pid {process['pid']}"
    log = server.get('log')
    if log:
        right += ' · log ' + ('on' if log['state'] == 'ok' else log['state'])
    frame.add(1+shift, rule(title, width, MAGENTA, right if width >= 90 else ''))
    slots = server.get('slots') or []
    if server['state'] == 'loading':
        frame.add(1+shift, f" {YELLOW}{REVERSE} LOADING {RESET}  model is loading")
    if not slots and server['state'] != 'loading':
        note = server.get('slots_status') or 'waiting for first /slots reply'
        busy = server.get('requests_processing')
        activity = (f"{MAGENTA}BUSY{RESET} {busy} request(s) per /metrics" if busy else
                    f"{GREY}IDLE{RESET} per /metrics" if busy == 0 else f"{MAGENTA}phase unknown{RESET}")
        frame.add(1+shift, f" {activity} · /slots {note}")
    if not slots and big and shift == 0 and width >= 118:        # loading, or no slot data: the temperatures stay
        for row, text in enumerate(temperature_fields(snap, ghost=big == 'led') or []):
            frame.add(2+shift+row*0.1, ' '*(width-visible(text))+text)
    shown = sorted(slots, key=lambda s: not s['running'])
    for index, slot in enumerate(shown):
        if index >= 1 and not slot['running']:
            holds = f" · holds {tok(slot['occupancy'])} tok" if slot['occupancy'] else ''
            state = 'idle' if slot.get('observed') is False else '—'
            frame.add(4+shift+index*0.1, f" {GREY}slot {slot['id']} {state}{holds}{RESET}")
            continue
        slot_rows(frame, snap, server, slot, width, graph, shift+index*0.2, wall, multi=len(slots) > 1,
                  series=index == 0, big=big if index == 0 else False)
    notes = [f"{name} {server[name+'_status']}" for name in ('slots', 'metrics')
             if server.get(name+'_status') not in (None, 'ok') and server['state'] != 'loading']
    if server['state'] == 'online' and server.get('sample_age') is not None and server['sample_age'] > 3:
        pending = server.get('pending')
        notes.append(f"slot data {server['sample_age']:.0f} s old" + (f", reply pending {pending:.0f} s" if pending else ''))
    if notes:
        frame.add(2+shift, f" {YELLOW}! {'; '.join(notes)}{RESET}")
    if process:
        frame.add(6+shift, process_line(process, width))
    if server.get('strata'):
        frame.add(6.1+shift, strata_line(server['strata'], width))
    elif server.get('basalt') is not None:
        frame.add(6.1+shift, basalt_line(server['basalt'], width))


def basalt_line(info, width):
    """Last completed request, independent of how many experts fit in memory."""
    parts = []
    for field, label in (('hit_rate', 'expert hits'), ('pcie_share', 'PCIe'), ('ssd_share', 'SSD')):
        share = basalt_number(info.get(field))
        parts.append(f'{label} {share*100:.1f}%' if share is not None and share <= 1 else f'{label} —')
    accepted, offered = as_int(info.get('drafts_accepted')), as_int(info.get('drafts_offered'))
    if offered and accepted is not None and 0 <= accepted <= offered:
        parts.append(f'drafts {accepted}/{offered} accepted')
    else:
        parts.append('drafts —')
    return fit(" last request  " + "  ·  ".join(parts), width)


def speculation_line(info):
    bits = []
    accepted, offered = info.get('accepted'), info.get('offered')
    method = info.get('method') or 'Draft'
    if offered and accepted is not None:
        bits.append(f"{method} {info['scope']} {accepted}/{offered} ({accepted/offered:.1%})")
    elif info.get('acceptance') is not None:
        bits.append(f"{method} last {info['acceptance']:.1%}")
    elif info.get('method'):
        bits.append(f'{method} —')
    if info.get('tpv') is not None:
        bits.append(f"{info['tpv']:.2f} tok/verify")
    if 'cache' in info:
        cache = info['cache']
        bits.append(f"cache {tok(cache.get('parked'))}/{tok(cache.get('slots'))} parked")
        used, total = cache.get('reused_tokens'), cache.get('prompt_tokens')
        if total and used is not None and 0 <= used <= total:
            bits.append(f"reuse {reuse_percent(used, total)}")
        if 'evictions' in cache:
            bits.append(f"evict {tok(cache['evictions'])}")
    if 'expert' in info:
        bits.append(f"last expert hits {info['expert']:.1%}")
    return ' · '.join(bits)


def strata_line(info, width):
    """Strata's expert cache as the engine reports it (GET /metrics): how many experts sit on the GPU, and the
    share of the last request's expert uses served from there (`hit_rate`; with --tail-skip it reads high)."""
    bits = []
    if info.get('expert_slots'):
        size = f" ({gib(info['expert_cache_mib']*2**20)} GiB)" if info.get('expert_cache_mib') else ''
        bits.append(f"{tok(info['expert_slots'])} cached on the GPU{size}")
    if info.get('hit_rate') is not None:
        bits.append(f"last request {info['hit_rate']*100:.1f}% of expert uses from VRAM")
    accepted, offered = info.get('drafts') or (None, None)
    if offered:
        bits.append(f"drafts {accepted or 0}/{offered} accepted")
    elif info.get('drafting') not in (None, '', 'off'):
        bits.append(f"drafting {info['drafting']}")
    return fit(f" experts {'  ·  '.join(bits)}" if bits else f" {GREY}experts: not reported{RESET}", width)


def slot_rows(frame, snap, server, slot, width, graph, shift, wall, multi, series=True, big=False):
    phase = slot['phase'] or 'unknown'
    colour, label = PHASE_STYLE.get(phase, (MAGENTA, phase.upper()))
    badge = f"{colour}{REVERSE}{BOLD} {label:<7} {RESET}"
    bits = []
    if multi:
        bits.append(f'slot {slot["id"]}')
    if slot['running']:
        bits.append(f"task {slot['task']}")
        kind = slot_prefill_kind(slot)
        if phase in ('prefill', 'decode') and kind != '?':
            bits.append(f"{PREFILL_KIND_STYLE[kind]}{PREFILL_KINDS[kind]} prefill{RESET}")
        if slot['task_elapsed'] is not None:
            exact = slot['task_elapsed_exact']
            bits.append(f"request {'' if exact or slot['start_seen'] else '≥ '}"
                        f"{duration(slot['task_elapsed'], approx=not exact and slot['start_seen'])}")
        if phase == 'decode':
            if slot['ttft'] is not None:
                bits.append(f"first token after {duration(slot['ttft'], approx=not slot['ttft_exact'])}")
            if slot['decode_elapsed'] is not None:
                bits.append(f"decoding {'≥ ' if slot['decode_elapsed_lower'] else ''}{duration(slot['decode_elapsed'])}")
        elif phase == 'prefill' and slot['phase_elapsed'] is not None and slot['task_elapsed'] is None:
            bits.append(f"prefill {duration(slot['phase_elapsed'])}")
        elif phase == 'busy':
            bits.append('phase and progress not reported by this server')
        wait = slot.get('prefill_wait')
        if phase == 'prefill' and wait is not None and wait > 6.0:
            bits.append(f"no batch completed for {duration(wait)}")
    elif phase == 'idle':
        if slot['phase_elapsed'] is not None:
            bits.append(f"for {duration(slot['phase_elapsed'])}")
        history = server.get('history') or []
        if history and history[0]['task'] == slot['task']:
            row = history[0]
            bits.append(f"last task {row['task']} {row['status']}" + (f" {clock(wall(row['end']))}" if row.get('end') is not None else ''))
    elif phase == 'unknown':
        bits.append('is_processing missing or invalid in /slots')
    if server.get('waiting'):
        bits.append(f"{YELLOW}{server['waiting']} waiting{RESET}")
    frame.add(1+shift, f" {badge}  " + '  ·  '.join(bits))

    # 3. throughput: live (window) vs. this request vs. last completed
    history = [row for row in server.get('history') or [] if row['status'] != 'partial']
    last = history[0] if history else {}
    last_decode = last.get('decode_rate') if last.get('decode_rate') is not None else server['metrics_last'].get('gen')
    # A prefill of a few tokens measures start-up cost, not throughput: "last done" skips those.
    sized = next((row for row in history if row.get('prefill_rate') is not None and (row.get('new') or 0) >= TINY_PREFILL), None)
    last_prefill = sized['prefill_rate'] if sized else None if history else server['metrics_last'].get('prompt')
    temps = temperature_fields(snap, ghost=big == 'led') if big and shift == 0 and width >= 118 else None
    budget = width-(visible(temps[0])+1 if temps else 0)-(LED_WIDTH+2 if big else 0)
    if temps and width < 150:
        graph -= 2                           # room for a five-character rate ("last done 411.4") beside the temperatures
    moved = []
    tiny = slot['running'] and (slot['new_total'] if slot['new_total'] is not None else slot['processed'] or 0) < TINY_PREFILL
    decode_live = slot['decode_rate'] if phase == 'decode' else None
    prefill_live = slot['prefill_rate'] if phase == 'prefill' else None
    gen_series, prompt_series = server.get('gen_series') or [], server.get('prompt_series') or []
    if not series:                          # the graphs are per server; other slots show only their numbers
        gen_series = prompt_series = [0]*graph
    rows = []
    for name, live, avg, last_value, series, colour in (
            ('decode', decode_live, slot['decode_avg'] if slot['running'] else None, last_decode, gen_series, GREEN),
            ('prefill', prefill_live, slot['prefill_avg'] if slot['running'] and not tiny else None, last_prefill,
             prompt_series, YELLOW)):
        live_text = f"{BOLD}{rate_text(live):>6}{RESET}" if live is not None else f"{GREY}{'—':>6}{RESET}"
        line = f" {name:<8}{live_text} tok/s  {spark(series, graph, colour)}"
        extra = []
        if avg is not None:
            extra.append(f"request {rate_text(avg)}")
        if last_value is not None:
            kind = row_prefill_kind(sized) if name == 'prefill' and sized else '?'
            letter = f" {PREFILL_KIND_STYLE[kind]}{kind}{RESET}" if kind != '?' else ''   # cold and mixed rates differ
            extra.append(f"{GREY}last done{RESET} {rate_text(last_value)}{letter}")
        if width >= 100 and extra:
            if visible(line)+2+visible('   '.join(extra)) > budget and avg is not None:
                moved.append(f"{name} {rate_text(avg)}")        # no room beside the temperatures: shown in the legend row
                extra = extra[1:]
            if extra:
                line += '  ' + '   '.join(extra)
        rows.append(line)
    if big:
        # Retro headline: the same smoothed rate as the rows beside it, so the board stays calm.
        if phase == 'decode':
            value, tint, caption = decode_live, GREEN, ('DECODE', 'live')
        elif phase == 'prefill':
            kind = slot_prefill_kind(slot)
            name = 'PREFILL' if kind == '?' else f"{PREFILL_KINDS[kind].upper()} PREFILL"
            # A long, (nearly) cold prefill is the expensive case: blue digits, so its rate is not read against
            # the rate of a request that reuses a cached prefix.
            value, tint, caption = prefill_live, COLD_BLUE if hard_cold_prefill(slot) else YELLOW, (name, 'live')
        else:
            value, tint, caption = last_decode, GREY, ('DECODE', 'last request')
        digits = led_number(value, tint, ghost=big == 'led')
        legend = f" {tint}{BOLD}{caption[0]}{RESET} {GREY}tok/s · {caption[1]}{RESET}"
        if moved:
            legend += f"   {GREY}this request:{RESET} " + '  '.join(moved)
        lines = [f" {digits[0]} {rows[0]}", f" {digits[1]} {rows[1]}", f" {digits[2]} {legend}"]
        if temps:                            # GPU and CPU temperature at the right edge of the same three rows
            left = width-visible(temps[0])
            lines = [fit(line, left-1)+' '+temps[row] for row, line in enumerate(lines)]
        frame.add(2+shift, lines[0])
        frame.add(2.1+shift, lines[1])
        frame.add(2.2+shift, lines[2])
    else:
        frame.add(2+shift, rows[0])
        frame.add(2.2+shift, rows[1])

    # 4. input, output and context
    frame.add(3+shift, input_line(slot, phase, width))
    frame.add(3.1+shift, context_line(snap, server, slot, width))


def input_line(slot, phase, width):
    if not slot['running']:
        last = slot.get('last')
        if not last:
            return f" last    {GREY}no finished request seen yet{RESET}"
        text = f" last    task {last['task']} {last['status']}: input {BOLD}{tok(last['input'])}{RESET}"
        share = reuse_percent(last['cached'], last['input'])
        if share is not None:
            text += f" = {tok(last['cached'])} cached ({share}) + {tok(last['new'])} new"
        kind = row_prefill_kind(last)
        if kind != '?':
            text += f" {GREY}·{RESET} {PREFILL_KIND_STYLE[kind]}{PREFILL_KINDS[kind]}{RESET}"
        text += f"   output {'' if last['output_exact'] or last['output'] is None else '~'}{tok(last['output'])}"
        if last['prefill_s'] is not None and width >= 110:
            text += f"   prefill {duration(last['prefill_s'], approx=not last['prefill_exact'])}"
        return text
    cached, processed, decoded = slot['cached'], slot['processed'], slot['decoded']
    total = slot['input']
    known = slot['input_basis'] in ('log', 'engine')        # the request length is known before prefill ends
    about = '≈ ' if slot.get('input_approx') else ''        # bounded by logged fractions, not stated
    parts = []
    if total is not None and width < 100 and known and phase == 'prefill':
        share = reuse_percent(cached, total, digits=0)
        new_total = slot['new_total']
        fraction = None if not new_total else (processed or 0)/new_total
        return (f" input   {BOLD}{about}{tok(total)}{RESET}" + (f" ({share} cached)" if share is not None else '')
                + f"  new {bar(fraction, 8, YELLOW)} {tok(processed)}/{tok(new_total)}")
    if total is not None:
        share = reuse_percent(cached, total)
        text = f" input   {BOLD}{about}{tok(total)}{RESET} tok = {tok(cached)} cached"
        if share is not None:
            text += f" ({share})"
        whole = slot['new_total'] is not None and (phase == 'prefill' or processed is None)
        text += f" + {about}{tok(slot['new_total'] if whole else processed)} new"
        if known and phase == 'prefill':
            new_total = slot['new_total']
            fraction = None if not new_total else (processed or 0)/new_total
            text += f"   {bar(fraction, 12, YELLOW)} {tok(processed)}/{about}{tok(new_total)}"
            if slot['prefill_rate'] and new_total and processed is not None:
                text += f"  ~{duration(max(0, new_total-processed)/slot['prefill_rate'])} left"
        parts.append(text)
    elif phase == 'prefill':
        partial = slot['input_partial']
        text = f" input   {BOLD}≥ {tok(partial)}{RESET} tok so far = {tok(cached)} cached + {tok(processed)} new"
        if partial is not None and cached is not None and processed is not None and partial > cached+processed:
            text += f" + {tok(partial-cached-processed)} in batch"
        if slot.get('progress') is not None:                # the log gives the fraction but not yet the length
            text += f"   {bar(slot['progress'], 12, YELLOW)} {100*slot['progress']:.0f}% of the input {GREY}(server log){RESET}"
        else:
            text += f"   {GREY}total unknown until prefill ends" + (" (no server log)" if width >= 120 else '') + RESET
        parts.append(text)
    else:
        parts.append(f" input   {GREY}—{RESET}")
    if phase in ('decode', 'busy'):
        n_predict, remain = slot['n_predict'], slot['remain']
        out = f"output {BOLD}{tok(decoded)}{RESET}" if decoded is not None else 'output —'
        room = width-visible(parts[0])-3
        if n_predict is not None and n_predict > 0:
            out += f" / max {tok(n_predict)}"
        elif n_predict is not None and n_predict < 0:
            out += ' / no limit'
        if slot['running'] and remain is not None and remain >= 0:
            longer = out+f" ({tok(remain)} left)"
            if visible(longer) <= room:
                out = longer
                if slot['decode_eta'] is not None:
                    longer += f" · {duration(slot['decode_eta'], approx=True)} to limit"
                    if visible(longer) <= room:
                        out = longer
        if visible(out) <= room:
            parts.append(out)
    return '   '.join(parts)


def context_line(snap, server, slot, width):
    n_ctx = slot['n_ctx'] or server.get('n_ctx')
    used = slot['occupancy']
    pi = (snap.get('pi') or {}) if server.get('local_machine', True) else {}
    threshold = pi.get('threshold')
    marks = [threshold/n_ctx] if threshold is not None and n_ctx else []
    fraction = None if used is None or not n_ctx else used/n_ctx
    colour = level(None if fraction is None else 100*fraction, 75, 90)
    bar_width = 30 if width >= 110 else 16
    estimate = '~' if slot.get('context_estimate') else ''
    text = f" context {bar(fraction, bar_width, colour, marks)} {estimate}{tok(used)} / {tok(n_ctx)}"
    if fraction is not None:
        text += f" {colour}{100*fraction:.1f}%{RESET}"
    detail = ''
    if used is not None and n_ctx:
        text += f"  free {estimate}{tok(n_ctx-used)}"
        remain = slot['remain']
        if slot['running'] and remain is not None and remain >= 0 and width >= 100:
            worst = used+remain
            detail = f"  {GREY}at max output{RESET} {level(100*worst/n_ctx, 75, 100)}{tok(worst)}{RESET}"
        elif not slot['running'] and width >= 100:
            detail = f"  {GREY}(cached prefix kept for reuse){RESET}"
    pi_text = ''
    if pi and width >= 120:
        if pi.get('error'):
            pi_text = f"  {GREY}Pi config: {pi['error'][:30]}{RESET}"
        else:
            if pi.get('compaction') is False:
                status = 'compaction off'
            elif threshold is None:
                status = 'threshold unknown'
            else:
                status = f"compacts > {tok(threshold)}"
            pi_text = f"  {GREY}Pi window {tok(pi.get('window'))}, {status}{RESET}"
    if not pi_text or visible(text + detail + pi_text) <= width:
        text += detail
    return text + pi_text


def process_line(process, width):
    shared = process.get('gpu_shared')
    text = f" process {process.get('name') or 'pid '+str(process.get('pid'))}  WS {gib(process.get('working_set'))} GiB" \
           f"  private {gib(process.get('private'))} GiB"
    if process.get('private_peak') and width >= 110:
        text += f" {GREY}(peak {gib(process['private_peak'])}){RESET}"
    if process.get('gpu_dedicated') is not None:
        text += f"   GPU dedicated {gib(process['gpu_dedicated'])} GiB  shared {gib(shared)} GiB"
        if process.get('shared_peak') and process['shared_peak'] > (shared or 0)+64*MIB and width >= 120:
            text += f" {GREY}(peak {gib(process['shared_peak'])}){RESET}"
    return text


def ollama_panel(frame, server, width, shift):
    frame.add(4+shift, rule(f"Ollama {server['label']}", width, MAGENTA))
    if not server.get('models'):
        frame.add(4+shift, f" {GREY}no model loaded{RESET}")
    for index, model in enumerate(server.get('models') or []):
        size, vram = model.get('size'), model.get('size_vram')
        share = vram/size if size and vram is not None else None
        frame.add(4.1+shift+index*0.01,
                  f" {BOLD}{model.get('name')}{RESET} {GREY}{model.get('parameters') or ''} {model.get('quant') or ''}{RESET}"
                  f"  VRAM {bar(share, 10, GREEN if share and share > 0.99 else YELLOW)} {gib(vram)}/{gib(size)} GiB"
                  f"  ctx {tok(model.get('context'))}  unloads in {duration(model.get('expires_in'))}")


def gpu_rows(snap, gpu, width, graph):
    warn, alarm = gpu['warn'], gpu['alarm']
    temp, util = gpu.get('temperature'), gpu.get('util')
    name = gpu['name'].replace('NVIDIA GeForce ', '').replace('NVIDIA ', '')
    rows = [(5, rule(f"GPU {gpu['index']} · {name}", width, CYAN))]
    rows.append((6, f" util  {spark(gpu['util_series'], min(graph, 24), GREEN, 100)} {level(util, 70, 95)}"
                    f"{'—' if util is None else f'{util:3d}%'}{RESET}  {GREY}SM {gpu.get('clock_sm') or '—'} MHz{RESET}"))
    peak, peak_at = gpu['temp_peak']
    tcolour = level(temp, warn, alarm)
    text = f" temp  {tcolour}{BOLD}{'—' if temp is None else temp}°C{RESET}"
    if peak is not None:
        text += f"  {GREY}peak{RESET} {level(peak, warn, alarm)}{peak}°C{RESET} {GREY}{clock(None if peak_at is None else peak_at+snap['wall_offset'])}{RESET}"
    if gpu.get('above_warn', 0) >= 1:
        text += f"  {YELLOW}{duration(gpu['above_warn'])} ≥ {warn}°C{RESET}"
    elif width >= 50:                       # the limits the colours follow: the GPU's own, or the ones set by option
        text += f"  {GREY}{'GPU limits' if gpu.get('limits_from_device') else 'warn'} {warn}/{alarm}{RESET}"
        slowdown = f"{GREY} · slowdown {gpu['slowdown']}{RESET}" if gpu.get('slowdown') else ''
        if slowdown and visible(text)+visible(slowdown) <= width:
            text += slowdown
    rows.append((5, text))
    power, limit = gpu.get('power'), gpu.get('power_limit')
    text = f" power {'—' if power is None else f'{power:.0f}'}" + (f"/{limit:.0f}" if limit else '') + ' W'
    if gpu.get('power_peak') is not None:
        text += f"  {GREY}peak {gpu['power_peak']:.0f} W{RESET}"
    throttle = gpu.get('throttle')
    if throttle:
        hot = [t for t in throttle if t != 'power cap']
        text += f"  {RED if hot else GREY}clocks limited: {', '.join(throttle)}{RESET}"
    rows.append((5.5, text))
    if gpu.get('pcie') is not None:         # RX and TX as the GPU sees them: RX is host to GPU
        rx, tx = gpu['pcie']
        text = f" PCIe  RX {BOLD}{rx/1e9:.1f}{RESET} / TX {BOLD}{tx/1e9:.1f}{RESET} GB/s"
        if width >= 56:
            text += f"  {GREY}at the GPU · {gpu['pcie_seconds']:.0f} s mean{RESET}"
        rows.append((6.5, text))
    total, used = gpu.get('vram_total'), gpu.get('vram_used')
    fraction = used/total if total and used is not None else None
    text = f" VRAM  {bar(fraction, 12, level(None if fraction is None else 100*fraction, 90, 97))} {gib(used)}/{gib(total)} GiB"
    adapter = snap.get('adapter')
    if adapter is not None and len(snap['gpus']) == 1:
        # Plain numbers: what 'shared' means depends on the engine (spill for one, pinned host memory by design for another).
        shared = adapter['shared']
        text += f"  shared {gib(shared)} GiB"
        if snap.get('shared_peak') and snap['shared_peak'] > shared+64*MIB:
            text += f" {GREY}pk {gib(snap['shared_peak'])}{RESET}"
    rows.append((5, text))
    return rows


def system_rows(snap, width, graph):
    system = snap['system']
    rows = [(6, rule('System', width, CYAN))]
    if not system:
        rows.append((6, f" {GREY}{snap['errors'].get('system', 'no Windows telemetry')}{RESET}"))
        return rows
    cpu = system.get('cpu')
    rows.append((7, f" CPU    {spark(snap['cpu_series'], min(graph, 24), BLUE, 100)} {level(cpu, 70, 95)}"
                    f"{'—' if cpu is None else f'{cpu:3.0f}%'}{RESET}"))
    sensors = snap.get('cpu') or {}
    if sensors.get('temp') is not None or sensors.get('power') is not None:
        text = ' CPU    '
        if sensors.get('temp') is not None:
            peak, peak_at = sensors['temp_peak']
            text += f"{level(sensors['temp'], sensors['warn'], sensors['alarm'])}{BOLD}{sensors['temp']:.0f}°C{RESET}"
            if peak is not None:
                text += (f"  {GREY}peak{RESET} {level(peak, sensors['warn'], sensors['alarm'])}{peak}°C{RESET}"
                         f" {GREY}{clock(None if peak_at is None else peak_at+snap['wall_offset'])}{RESET}")
        if sensors.get('power') is not None:
            text += f"  {sensors['power']:.0f} W"
            if sensors.get('power_peak') is not None and width >= 50:
                text += f"  {GREY}peak {sensors['power_peak']:.0f} W{RESET}"
        rows.append((6.5, text))
    total, available = system.get('ram_total'), system.get('ram_available')
    used = None if total is None or available is None else total-available
    fraction = used/total if total else None
    low, low_at = snap['ram_low']
    text = f" RAM    {bar(fraction, 12, level(None if fraction is None else 100*fraction, 85, 95))} {gib(used)}/{gib(total)} GiB  avail {gib(available)}"
    if low is not None and width >= 52:
        text += f"  {GREY}min {gib(low)}{RESET}"
    rows.append((6, text))
    commit, limit = system.get('commit_total'), system.get('commit_limit')
    fraction = commit/limit if commit and limit else None
    text = (f" commit {bar(fraction, 12, level(None if fraction is None else 100*fraction, 80, 92))} {gib(commit)}/{gib(limit)} GiB"
            f"  free {gib(None if commit is None or limit is None else limit-commit)}")
    if width >= 56:
        text += f"  {GREY}pk {gib(snap.get('commit_peak_session'))}{RESET}"
    rows.append((6, text))
    own = snap.get('own') or {}
    if own.get('private') is not None:
        cpu_text = '—' if own.get('cpu') is None else f"{own['cpu']:.2f}"
        rows.append((9, f" {GREY}InferDeck {cpu_text}% CPU (all cores) · {own['private']/MIB:.0f} MB private{RESET}"))
    return rows


def hardware_panel(frame, snap, width, wide, graph):
    gpu_blocks = [gpu_rows(snap, gpu, (width-1)//2 if wide else width, graph) for gpu in snap['gpus']]
    if not gpu_blocks:
        gpu_blocks = [[(5, rule('GPU', (width-1)//2 if wide else width, CYAN)),
                       (5, f" {GREY}no NVIDIA GPU telemetry ({snap['errors'].get('gpu', 'disabled')}){RESET}")]]
    system = system_rows(snap, width-(width-1)//2-1 if wide else width, graph)
    if wide:
        left = [row for block in gpu_blocks for row in block]
        right = system
        left_width = (width-1)//2
        for index in range(max(len(left), len(right))):
            l_row = left[index] if index < len(left) else (99, '')
            r_row = right[index] if index < len(right) else (99, '')
            frame.add(min(l_row[0], r_row[0]), fit(l_row[1], left_width)+' '+r_row[1])
    else:                                   # stacked: a section title is dropped when none of its rows fit
        for number, block in enumerate(gpu_blocks+[system]):
            for index, (priority, text) in enumerate(block):
                frame.add(priority, text, f'hw{number}:title' if index == 0 else f'hw{number}')


HISTORY_COLUMNS = [  # (key, title, width, minimum terminal width)
    ('task', 'task', 6, 0), ('end', 'done', 8, 0), ('input', 'input', 7, 0), ('cached', 'cached', 8, 0),
    ('new', 'new', 6, 0), ('prefill_s', 'prefill', 8, 0), ('prefill_rate', 'tok/s', 6, 70), ('output', 'output', 6, 0),
    ('decode_s', 'decode', 8, 80), ('decode_rate', 'tok/s', 6, 0), ('ctx_end', 'context', 7, 100), ('status', 'status', 10, 90),
    ('source', 'src', 7, 110)]


def history_panel(frame, snap, servers, width, wall):
    rows = []
    for server in servers:
        if server['kind'] != 'llama.cpp':
            continue
        for row in server.get('history') or []:
            rows.append((server, row))
    if not rows:
        return
    multi = len([s for s in servers if s['kind'] == 'llama.cpp']) > 1
    columns = [c for c in HISTORY_COLUMNS if width >= c[3]]
    group = 'history'
    frame.add(8, rule('recent requests', width, CYAN, 'log/metrics = server-measured · slots = polled, ~ ±0.5 s' if width >= 110 else ''),
              group+':title')
    header = ' '+' '.join(f'{title:>{size}}' if key not in ('task', 'status', 'source') else f'{title:<{size}}'
                          for key, title, size, _ in columns)
    frame.add(8, GREY+header+RESET, group+':title')
    for index, (server, row) in enumerate(rows[:20]):
        cells = []
        for key, title, size, _ in columns:
            value = row.get(key)
            if key == 'task':
                text = f"{value}" if not multi else f"{server['port']}/{value}"
                cells.append(f'{text:<{size}}')
                continue
            if key == 'end':
                text = clock(wall(value)) if value is not None else '—'
            elif key == 'cached':            # share of the input from the cache, then C / M / W / ?
                kind = row_prefill_kind(row)
                text = (reuse_percent(value, row.get('input')) or '—') + ' '
                cells.append(f"{text:>{size-1}}{PREFILL_KIND_STYLE[kind]}{kind}{RESET}")
                continue
            elif key in ('prefill_s', 'decode_s'):
                text = duration(value, approx=not row['prefill_exact' if key == 'prefill_s' else 'decode_exact'])
            elif key == 'output':
                text = ('' if row['output_exact'] or value is None else '~')+tok(value)
            elif key == 'prefill_rate' and value is not None and (row.get('new') or 0) < TINY_PREFILL:
                text = f'({rate_text(value)})'           # under one batch: start-up cost, not throughput
                cells.append(f"{GREY}{text if len(text) <= size else rate_text(value):>{size}}{RESET}")
                continue
            elif key in ('prefill_rate', 'decode_rate'):
                text = rate_text(value)
            elif key == 'status':
                colour = {'done': GREEN, 'limit': YELLOW, 'truncated': YELLOW, 'lost': RED}.get(value, GREY)
                cells.append(f"{colour}{value:<{size}}{RESET}")
                continue
            elif key == 'source':
                cells.append(f"{GREY}{value:<{size}}{RESET}")
                continue
            else:
                text = tok(value)
            cells.append(f'{text:>{size}}')
        frame.add((8.01 if index < 6 else 9.01)+index*0.01, ' '+' '.join(cells), group)


def events_panel(frame, snap, width, wall):
    events = snap.get('events') or []
    errors = {label: text for label, text in (snap.get('errors') or {}).items() if label not in ('gpu', 'gpu_counters', 'system')}
    faults = snap.get('faults') or {}
    if not events and not errors and not faults:
        return
    frame.add(8.5, rule('events', width, GREY), 'events:title')
    failing = [f" {RED}{label}: {text}{RESET}" for label, text in errors.items()]
    for label, fault in sorted(faults.items(), key=lambda item: -item[1]['last']):   # failing now: time of the last one
        times = '' if fault['count'] == 1 else f" {GREY}({fault['count']}× since {clock(wall(fault['first']))}){RESET}"
        failing.append(f" {GREY}{clock(wall(fault['last']))}{RESET}  {RED}{label}: {fault['text']}{RESET}{times}")
    lines = []
    for at, level_name, text in events[:20]:
        colour = {'alarm': RED, 'warn': YELLOW}.get(level_name, GREY)
        lines.append(f" {GREY}{clock(wall(at))}{RESET}  {colour}{text}{RESET}")
    if width >= 110:                       # two events per row on wide screens; current errors keep a full row
        half = (width-1)//2
        lines = [fit(lines[i], half)+' '+(lines[i+1] if i+1 < len(lines) else '') for i in range(0, len(lines), 2)]
    lines = failing+lines
    for index, line in enumerate(lines):
        frame.add((8.51 if index < 3 else 9.51)+index*0.001, line, 'events')


def help_panel(frame, width):
    lines = ['keys: q quit · p pause display · h recent requests on/off · e events on/off · r reset peaks and graphs',
             '      + / - slot poll interval · ? this help',
             'decode/prefill: live rate over the last ~4 s of counter changes (prompt batches are not shown as spikes)',
             'request: average of the running request · last done: the last completed request (server log if attached)',
             'input = cached prefix + new tokens · context = tokens held by the slot (prompt + output, not double-counted)',
             'without the server log the total input of a running prefill is unknown and shown as "≥ so far"',
             'peaks and minimums are since InferDeck started (or since r) · ~ marks times measured by polling',
             'GPU°C / CPU°C: the temperature now, pk = session peak, W = power now · CPU from an ACPI thermal zone',
             'PCIe RX / TX: seen from the GPU (RX = host to GPU), mean of the last 5 s · (rate) = prefill under 512 tokens',
             'shared GPU memory is shown without judgement: spill for one engine, pinned host memory by design for another',
             'cached C/M/W: cold (nothing cached), mixed, warm (all cached), ? = not reported · blue digits: long cold prefill']
    frame.add(8, rule('help', width, CYAN), 'help:title')
    for index, line in enumerate(lines):
        frame.add(8.01+index*0.01, ' '+line, 'help')


def footer_line(snap, offline, width):
    parts = []
    for gpu in snap['gpus']:
        state, temp = gpu.get('temp_state'), gpu.get('temperature')
        peak, peak_at = gpu['temp_peak']
        peak_text = '' if peak is None else f"peak {peak}°C at {clock(peak_at+snap['wall_offset'])}"
        if state:
            parts.append(f"{RED if state == 2 else YELLOW}! GPU {gpu['index']} {temp}°C{RESET}"
                         + (f" {GREY}({peak_text}){RESET}" if peak is not None and temp is not None and peak > temp else ''))
        elif peak is not None and peak >= gpu['warn']:
            parts.append(f"{YELLOW}GPU {gpu['index']} {peak_text}{RESET}")
        hot = [t for t in gpu.get('throttle') or [] if t != 'power cap']
        if hot:
            parts.append(f"{RED}! GPU {gpu['index']} {', '.join(hot)}{RESET}")
    cpu = snap.get('cpu') or {}
    if cpu.get('temp_state') and cpu.get('temp') is not None:
        parts.append(f"{RED if cpu['temp_state'] == 2 else YELLOW}! CPU {cpu['temp']:.0f}°C{RESET}")
    system = snap['system']
    if system.get('commit_total') and system.get('commit_limit') and system['commit_total']/system['commit_limit'] >= 0.9:
        parts.append(f"{YELLOW}! commit {100*system['commit_total']/system['commit_limit']:.0f}%{RESET}")
    # While a server is being watched, default ports that never answered are not worth a line.
    watching = len(offline) < len(snap['servers'])
    offline = [server for server in offline if not (watching and server.get('quiet'))]
    denied = [s['label'] for s in offline if s['state'] == 'access denied']
    if denied:
        parts.append(f"{YELLOW}access denied: {', '.join(denied)}{RESET}")
        offline = [s for s in offline if s['state'] != 'access denied']
    unknown = [s['label'] for s in offline if s['state'] == 'unrecognized API']
    if unknown:
        parts.append(f"{YELLOW}unrecognized API: {', '.join(unknown)}{RESET}")
        offline = [s for s in offline if s['state'] != 'unrecognized API']
    if offline:
        names = []
        for server in offline:
            local = server['label'].split(':')[0] in ('127.0.0.1', 'localhost')
            name = f":{server['port']}" if local else server['label']
            names.append(name if server['kind'] == 'llama.cpp' else f"{server['kind']} {name}")
        parts.append(f"{GREY}offline: {', '.join(names)}{RESET}")
    faults = snap.get('faults') or {}
    if faults:
        parts.append(f"{RED}! {len(faults)} failing: {', '.join(sorted(faults))}{RESET}")
    if not parts:
        parts.append(f"{GREY}no warnings{RESET}")
    return ' ' + '   '.join(parts)


# ---------------------------------------------------------------- terminal

class Screen:
    """Writes only changed lines with absolute cursor positions; never a newline, so never a scroll."""

    def __init__(self, out):
        self.out = out
        self.previous = None
        self.size = None
        self.bytes = 0

    def draw(self, lines, size):
        parts = []
        if size != self.size or self.previous is None or len(self.previous) != len(lines):
            parts.append('\x1b[0m\x1b[2J')
            self.previous = [None]*len(lines)
            self.size = size
        for row, line in enumerate(lines):
            if self.previous[row] != line:
                parts.append(f'\x1b[{row+1};1H{line}')
        self.previous = list(lines)
        if parts:
            text = ''.join(parts)
            self.out.write(text)
            self.out.flush()
            self.bytes += len(text)
        return len(parts)


class Terminal:
    def __init__(self):
        self.input = None
        self.console = False
        self.saved_modes = []

    def __enter__(self):
        if WINDOWS:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            handle = kernel32.GetStdHandle(-11)
            mode = wintypes.DWORD()
            if kernel32.GetConsoleMode(handle, byref(mode)):
                self.saved_modes.append((handle, mode.value))
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)      # ENABLE_VIRTUAL_TERMINAL_PROCESSING
            self.input = kernel32.GetStdHandle(-10)
            self.console = bool(kernel32.GetConsoleMode(self.input, byref(mode)))
        elif sys.stdin.isatty():
            import termios
            import tty
            self.input = sys.stdin.fileno()
            self.saved_modes = termios.tcgetattr(self.input)
            tty.setcbreak(self.input)
            self.console = True
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, ValueError):
            pass
        sys.stdout.write('\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J')            # alternate screen, no cursor, no autowrap
        sys.stdout.flush()
        return self

    def __exit__(self, *exc):
        sys.stdout.write(RESET+'\x1b[?7h\x1b[?25h\x1b[?1049l')
        sys.stdout.flush()
        if WINDOWS:
            for handle, mode in self.saved_modes:
                ctypes.windll.kernel32.SetConsoleMode(handle, mode)
        elif self.console:
            import termios
            termios.tcsetattr(self.input, termios.TCSADRAIN, self.saved_modes)

    def wait_key(self, seconds):
        """Wait up to `seconds` for a key; returns the character or None. Sleeps without polling."""
        deadline = time.monotonic()+seconds
        if not self.console:
            time.sleep(max(0.0, seconds))
            return None
        if not WINDOWS:
            import select
            ready, _, _ = select.select([self.input], [], [], max(0.0, seconds))
            return os.read(self.input, 1).decode('ascii', 'ignore') if ready else None
        import msvcrt
        kernel32 = ctypes.windll.kernel32
        while True:
            if msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ('\x00', '\xe0'):            # arrow and function keys
                    msvcrt.getwch()
                    return None
                return char
            left = deadline-time.monotonic()
            if left <= 0:
                return None
            if kernel32.WaitForSingleObject(self.input, int(left*1000)+1) == 0 and not msvcrt.kbhit():
                kernel32.FlushConsoleInputBuffer(self.input)    # focus, mouse, resize or key-up events only


def terminal_size(options):
    size = shutil.get_terminal_size((options.width or 120, options.height or 30))
    return (options.width or size.columns), (options.height or size.lines)


def run(monitor, options):
    monitor.start()
    ui = dict(paused=False, history=True, events=True, help=False)
    frozen = None
    frame_seconds = 1/options.fps
    with Terminal() as terminal:
        screen = Screen(sys.stdout)
        try:
            while True:
                began = time.monotonic()
                size = terminal_size(options)
                snap = frozen if ui['paused'] and frozen else monitor.snapshot()
                screen.draw(render(snap, size[0], size[1], ui), size)
                key = terminal.wait_key(max(0.0, frame_seconds-(time.monotonic()-began)))
                if key in ('q', 'Q', '\x1b', '\x03'):
                    break
                if key in ('p', 'P', ' '):
                    ui['paused'] = not ui['paused']
                    frozen = monitor.snapshot() if ui['paused'] else None
                elif key in ('h', 'H', 'e', 'E', '[', ']') and ui.get('infrastructure', snap.get('overview_default')) and any(
                        (h.get('hybrid') or {}).get('passive') for h in snap['hosts']):
                    if key in ('[', ']'):
                        ui['jobs'] = ui.get('jobs') or 'h'
                        panels = [h['hybrid'] for h in snap['hosts'] if (h.get('hybrid') or {}).get('passive')]
                        if ui['jobs'] == 'e':
                            last = max((len(hybrid_engines(h))-1)//6 for h in panels)
                        else:
                            last = max((len(h['rows'])-1)//4 for h in panels)
                        ui['page'] = max(0, min(last, ui.get('page', 0) + (1 if key == '[' else -1)))
                    else:
                        ui['jobs'] = None if ui.get('jobs') == key.lower() else key.lower()
                        ui['page'] = 0
                elif key in ('h', 'H'):
                    ui['history'] = not ui['history']
                elif key in ('i', 'I') and not snap.get('hybrid_only'):
                    ui['infrastructure'] = not ui.get('infrastructure', snap.get('overview_default', False))
                elif key in ('e', 'E'):
                    ui['events'] = not ui['events']
                elif key == '?':
                    ui['help'] = not ui['help']
                elif key in ('r', 'R'):
                    monitor.reset_peaks(time.monotonic())
                elif key in ('+', '-'):
                    step = 0.1 if key == '+' else -0.1
                    monitor.interval = round(max(0.25, min(5.0, monitor.interval+step)), 2)
                    monitor.event(time.monotonic(), 'info', f'slot poll interval {monitor.interval*1000:.0f} ms')
        except KeyboardInterrupt:
            pass
        finally:
            monitor.shutdown()


def once(monitor, options):
    """Collect briefly, print one frame (plain text unless --color) and exit."""
    if isinstance(monitor, DemoMonitor):
        monitor.virtual_shift = options.demo_at-(time.monotonic()-monitor.real_origin)
        snap = monitor.snapshot()
    else:
        monitor.start()
        time.sleep(options.collect)
        snap = monitor.snapshot()
        monitor.shutdown(0.2)
    width, height = options.width or 120, options.height or 30
    lines = render(snap, width, height, dict(history=True, events=True, plain=not options.color))
    text = '\n'.join(line if options.color else ANSI.sub('', line).rstrip() for line in lines)
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass
    print(text)


def parse_server_logs(values):
    """--server-log [PORT=]PATH: PORT selects the server, otherwise the n-th --llamacpp-url."""
    result = {}
    for index, value in enumerate(values or []):
        port, _, path = value.partition('=')
        if path and port.isdigit():
            result[int(port)] = path
        else:
            result[index] = value
    return result


def main(argv=None):
    options = parse_options(argv, saved_inventory=True)
    monitor = DemoMonitor(options) if options.demo else Monitor(options)
    (once if options.once else run)(monitor, options)


def parse_options(argv=None, saved_inventory=False):
    """`saved_inventory` (set by main, not by tests): a plain start opens the host overview when an
    infrastructure.json lies beside InferDeck, so `inferdeck` alone shows the configured hosts. On Linux a
    start from main always opens the overview, with this computer read by a local probe (`local_probe`):
    `--local`, or `--once` without `--infrastructure`, then leaves the SSH hosts of a saved inventory out."""
    parser = argparse.ArgumentParser(prog='inferdeck', description=__doc__.split('\n\n')[0])
    parser.add_argument('--infrastructure', nargs='?', const='', metavar='FILE',
                        help='open the host overview (uses infrastructure.json beside InferDeck if present; '
                             'a plain start does the same when that file exists)')
    parser.add_argument('--hybrid-only', action='store_true',
                        help='only passive hybrid hosts from the inventory, no local or remote API polling')
    parser.add_argument('--local', action='store_true', help='this computer only, even if infrastructure.json exists')
    parser.add_argument('--llamacpp-url', action='append', type=server_url, help='llama.cpp HTTP base URL (http:// only); repeatable '
                        '(default: http://127.0.0.1:8080)')
    parser.add_argument('--ollama-url', action='append', type=server_url, help='Ollama HTTP base URL (http:// only); repeatable (default http://127.0.0.1:11434)')
    parser.add_argument('--no-discover', action='store_true', help='skip listener discovery, keep configured and default URLs')
    parser.add_argument('--no-ollama', action='store_true', help='skip Ollama URLs and discovered Ollama listeners')
    parser.add_argument('--no-gpu', action='store_true', help='disable GPU telemetry in direct collectors and probes')
    parser.add_argument('--server-log', action='append', metavar='[PORT=]PATH',
                        help='llama-server log file for exact request facts; found automatically from --log-file')
    parser.add_argument('--no-server-log', action='store_true', help='disable automatic logs, journals and PolyStrata RAM notices')
    parser.add_argument('--pi-agent-dir', help="Pi agent directory: shows Pi's context window and compaction threshold")
    parser.add_argument('--interval', type=int, default=500, help='llama.cpp /slots poll interval in ms (250..5000, default 500)')
    parser.add_argument('--fps', type=float, default=4.0, help='screen refresh rate (1..10, default 4)')
    parser.add_argument('--temp-warn', type=int, help="GPU temperature warning in °C (default: the GPU's own regulation "
                        'target from NVML, else 80)')
    parser.add_argument('--temp-alarm', type=int, help="GPU temperature alarm in °C (default: the GPU's maximum operating "
                        'temperature from NVML, else warning + 5)')
    parser.add_argument('--cpu-temp-warn', type=int, default=90, help='CPU temperature warning in °C (default 90)')
    parser.add_argument('--cpu-temp-alarm', type=int, default=97, help='CPU temperature alarm in °C (default 97)')
    parser.add_argument('--cpu-temp-zone', metavar='NAME', help='ACPI thermal zone to show as CPU temperature when the '
                        'machine has several (part of its name, e.g. TZ01)')
    parser.add_argument('--no-cpu-sensors', action='store_true', help='do not read CPU temperature and CPU power')
    parser.add_argument('--no-pcie', action='store_true', help='do not sample PCIe throughput (two NVML calls of 30 ms per second)')
    parser.add_argument('--demo', action='store_true', help='synthetic data, no GPU or server needed')
    parser.add_argument('--demo-at', type=float, default=21.0, help='virtual second of the demo shown by --once')
    parser.add_argument('--once', action='store_true', help='print one frame and exit (for scripts and logs)')
    parser.add_argument('--collect', type=float, default=3.0, help='seconds of live collection before --once prints')
    parser.add_argument('--color', action='store_true', help='keep ANSI colours with --once')
    parser.add_argument('--width', type=int, help='frame width (default: terminal width, 120 with --once)')
    parser.add_argument('--height', type=int, help='frame height (default: terminal height, 30 with --once)')
    parser.add_argument('--version', action='version', version=f'InferDeck {VERSION}')
    options = parser.parse_args(argv)
    if options.hybrid_only:
        if options.local or options.demo or options.no_server_log:
            parser.error('--hybrid-only needs the inventory and server logs')
        options.infrastructure = options.infrastructure or ''
    saved = os.path.join(os.path.dirname(__file__), 'infrastructure.json')
    options.local_probe = bool(saved_inventory and LINUX and not options.demo
                               and os.path.isfile(os.path.join(os.path.dirname(__file__), 'host_probe.py')))
    local_only = options.local_probe and (options.local or (options.once and options.infrastructure is None))
    if options.local_probe:
        if options.infrastructure is None or local_only:
            options.infrastructure = ''
    else:
        if (saved_inventory and options.infrastructure is None and not (options.local or options.demo or options.once)
                and os.path.isfile(saved)):
            options.infrastructure = ''
        if options.local:
            options.infrastructure = None
    try:
        options.inventory = None
        if options.infrastructure is not None:
            from infrastructure import inventory
            path = options.infrastructure or (saved if os.path.isfile(saved) else None)
            options.inventory = inventory(None if local_only else path)
    except (ValueError, TypeError, KeyError, OSError, AttributeError, ImportError) as error:
        parser.error(f'invalid infrastructure inventory: {error}')
    options.interval = max(250, min(5000, options.interval))
    options.fps = max(1.0, min(10.0, options.fps))
    options.server_log = parse_server_logs(options.server_log)
    # Repeating the same base URL must not create another poller. Distinct proxy paths remain separate.
    for urls in (options.llamacpp_url, options.ollama_url):
        if urls:
            unique = {}
            for url in urls:
                parts = direct_url(url)
                unique.setdefault((parts.hostname, parts.port or 80, parts.path), url)
            urls[:] = unique.values()
    options.default_llamacpp, options.default_ollama = not options.llamacpp_url, not options.ollama_url
    options.llamacpp_url = options.llamacpp_url or ['http://127.0.0.1:8080']
    options.ollama_url = [] if options.no_ollama else (options.ollama_url or ['http://127.0.0.1:11434'])
    if options.hybrid_only:
        options.inventory['hosts'] = [h for h in options.inventory['hosts'] if h.get('hybrid')]
        if not options.inventory['hosts']:
            parser.error('--hybrid-only needs at least one hybrid host')
        options.llamacpp_url, options.ollama_url = [], []
        options.local_probe, options.no_discover = False, True
    return options


if __name__ == '__main__':
    main()
