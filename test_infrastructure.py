import collections
import json
import re
import http.server
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import host_probe
import inferdeck as deck
import infrastructure as infra


def done_row(line):
    """A finished request's row in a recent table: a normal end leaves the status column empty."""
    return re.match(r'^ {11}\d\d:\d\d:\d\d ', line) is not None


def led_fields(lines):
    """LED fields whose caption names no port (one endpoint with LEDs on the host). Captions sit on the LED rows,
    the only rows with the upper half block; the slot table's #N rows have none."""
    return sum(len(re.findall(r'(?<!\d )#\d', line)) for line in lines if '▀' in line)


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        # A fixed inventory: the live infrastructure.json is the user's own and changes (extra endpoints, LED choice).
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        inventory = Path(folder.name) / 'infrastructure.json'
        inventory.write_text(json.dumps(dict(local='LAPTOP', hosts=[dict(
            name='GPUBOX', ssh='gpubox', unified_memory=True, discover_engine_logs=True,
            endpoints=[dict(name='Inference', adapter='llama.cpp', port=18194,
                            key_file='~/.config/inference/api.key', engine_log=True)])])), encoding='utf-8')
        self.options = deck.parse_options(['--infrastructure', str(inventory), '--no-ollama', '--llamacpp-url', 'http://localhost:18194'])
        self.monitor = deck.Monitor(self.options)
        self.host = self.monitor.hosts[0]
        self.ep = self.host.endpoints['Inference']
        self.sample = dict(model_status=200, models=['example'], health_status=200, health='ok',
                           slots_status=200, slots=[{'id': 0, 'is_processing': False, 'n_ctx': 4096}])

    def test_local_first_and_inventory_without_endpoints(self):
        options = deck.parse_options([])
        monitor = deck.Monitor(options)
        snap = monitor.snapshot(5)
        self.assertFalse(snap['overview_default'])
        self.assertEqual([h['name'] for h in snap['hosts']], [infra.socket.gethostname()])
        self.assertIn('Infrastructure', ''.join(deck.render(snap, 110, 25, {'infrastructure': True})))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'hosts.json')
            path.write_text('{"hosts":[{"name":"other","ssh":"test"}]}')
            self.assertEqual(infra.inventory(path)['hosts'][0]['endpoints'], [])
            with patch.object(deck, '__file__', str(Path(tmp, 'inferdeck.py'))):
                self.assertEqual(deck.parse_options(['--infrastructure']).inventory['hosts'], [])

    def test_gpu_work_without_listener_or_known_process_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            pid = proc / '42'
            for directory in ('fd', 'fdinfo'):
                (pid / directory).mkdir(parents=True)
            (pid / 'fd' / '7').touch()
            (pid / 'comm').write_text('arbitrary-runner')
            (pid / 'cmdline').write_bytes(b'runner\0-m\0/data/m.gguf\0--key\0private\0')
            def birth(value):
                (pid / 'stat').write_text('42 (some name) S ' + '0 ' * 18 + str(value))
            def counter(value):
                (pid / 'fdinfo' / '7').write_text(
                    f'drm-driver: amdgpu\ndrm-client-id: 8\ndrm-engine-gfx: {value} ns\n')
            birth(123)
            counter(11)
            with patch.object(host_probe.os, 'readlink', return_value='/dev/dri/renderD128'):
                rows, previous = host_probe.drm_processes({}, proc)
                self.assertEqual(rows, [dict(name='arbitrary-runner', pid=42,
                                             activity='device open', model_arg='data/m.gguf')])
                self.assertEqual(host_probe.drm_processes(previous, proc)[0][0]['activity'], 'no counter advance')
                counter(12)
                self.assertEqual(host_probe.drm_processes(previous, proc)[0][0]['activity'], 'active')
                birth(124)
                self.assertEqual(host_probe.drm_processes(previous, proc)[0][0]['activity'], 'device open')
                (pid / 'fd' / '7').unlink()
                self.assertEqual(host_probe.drm_processes(previous, proc), ([], {}))

    def test_recent_gpu_client_expires(self):
        sampler = host_probe.GPUProcessSampler()
        row = dict(pid=8, name='example', activity='active')
        samples = [([row], {('8', '42'): {}}), ([], {}), ([], {})]
        with patch.object(host_probe, 'drm_processes', side_effect=samples):
            self.assertEqual(sampler.sample(100), [row])
            self.assertEqual(sampler.sample(103), [dict(row, activity='last seen', seen_ago=3)])
            self.assertEqual(sampler.sample(161), [])

    def test_linux_cpu_temperature_uses_label_and_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (driver, label, value) in enumerate([
                ('nvme', 'Composite', 65000), ('amdgpu', 'edge', 55000),
                ('k10temp', 'Tctl', 34875), ('k10temp', 'Tccd1', 50000)
            ]):
                chip = root / f'hwmon{i}'
                chip.mkdir()
                (chip/'name').write_text(driver)
                (chip/'temp1_label').write_text(label)
                (chip/'temp1_input').write_text(str(value))
            self.assertEqual(host_probe.cpu_thermal(root), dict(temp=34.875, sensor='Tctl', driver='k10temp'))
            (root/'hwmon2'/'temp1_input').unlink()
            self.assertEqual(host_probe.cpu_thermal(root), {})

    def test_host_leds_use_current_slot_and_host_sensors(self):
        slot = dict(id=1, observed=True, activity='decode', decode_rate=20)
        ep = dict(name='test', port=9001, slots=[slot])
        host = dict(hardware=dict(gpus=[dict(temp=34)]), endpoints=[ep])
        rows = deck.host_led_rows(host, 120, False)
        self.assertEqual(len(rows), 3)
        self.assertIn('DECODE', rows[0])
        self.assertIn(' #1', rows[2])
        self.assertNotIn(':9001', rows[2])                          # one endpoint: no port in the caption
        self.assertIn('GPU', rows[0])
        self.assertNotIn('CPU', rows[0])
        for width in (80, 120, 160):
            line = deck.ANSI.sub('', deck.host_led_rows(host, width, True)[0])
            self.assertEqual(len(line), width)
            self.assertEqual(line.index('GPU'), width - 6)
            self.assertLess(line.index('DECODE'), 24)
        slot.update(activity='prefill', prefill_rate=200, cached=0, new_total=20000)
        self.assertIn(deck.COLD_BLUE, deck.host_led_rows(host, 120, False)[0])
        slot.update(observed=False, activity='idle')                 # an idle slot keeps an unlit field
        idle = deck.ANSI.sub('', deck.host_led_rows(host, 120, False)[0])
        self.assertIn('IDLE', idle)
        self.assertLess(idle.index('IDLE'), 24)
        ep['slots'] = None
        self.assertNotIn('tok/s', ''.join(deck.host_led_rows(host, 120, False)))
        self.assertEqual(deck.ANSI.sub('', deck.host_led_rows(host, 120, False)[0]).index('GPU'), 114)
        host['hardware'] = {}
        self.assertEqual(deck.host_led_rows(host, 120, False), [])

    def test_short_window_drops_wrapped_led_rows_not_the_whole_display(self):
        # GPUBOX on 2026-12-05: Gufo with four slots plus a discovered embedding server with two.
        self.host.ingest(None, dict(gpus=[dict(temp=56)], cpu_thermal=dict(temp=56), ram_available=12e9, ram_total=59e9), 1)
        self.host.ingest('Inference', dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 262144}
                                                               for i in range(4)]), 1)
        key = (18210, '127.0.0.1', 'llama-server', 153636)
        self.host.ingest('!discovery', {'available': True, 'listeners': [
            (key, dict(port=18210, address='127.0.0.1', name='llama-server :18210', adapter='llama.cpp'))]}, 1)
        self.host.ingest(list(key), dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 4096}
                                                             for i in range(2)]), 1)
        def leds(width, height):
            text = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(2), width, height, {'infrastructure': True})))
            remote = text.split(self.host.config['name'], 1)[1]
            return [s for s in (':18194 #0', ':18194 #3', ':18210 #1') if s in remote], '°C' in remote
        self.assertEqual(leds(160, 70), ([':18194 #0', ':18194 #3', ':18210 #1'], True))
        # Shrink the window until the first LED row goes: it is the last wrapped one, the first row stays.
        for height in range(60, 20, -1):
            shown, temperatures = leds(123, height)
            if ':18210 #1' not in shown:
                break
        self.assertTrue(temperatures)
        self.assertIn(':18194 #0', shown)                # the first LED row stays
        self.assertNotIn(':18210 #1', shown)             # the last wrapped row goes first

    def test_host_leds_wrap_all_slots_into_a_fixed_grid(self):
        slots = [dict(id=i, observed=i < 2, activity='prefill' if i < 2 else 'idle', prefill_rate=(1353, 87)[i]
                      if i < 2 else None) for i in range(4)]
        host = dict(hardware=dict(gpus=[dict(temp=66)], cpu_thermal=dict(temp=66)),
                    endpoints=[dict(name='Inference', port=18194, slots=slots)])
        def screen(width, ghost=True):
            return [deck.ANSI.sub('', row) for row in deck.host_led_rows(host, width, ghost)]
        narrow, wide = screen(123), screen(200)
        self.assertEqual((len(narrow), len(wide)), (6, 3))              # every slot shown, idle ones too
        self.assertEqual([row for row in narrow if '#' in row][1].count('#'), 2)
        self.assertTrue(narrow[0].rstrip().endswith('CPU') and 'CPU' not in narrow[3])
        # Columns line up across rows, and a slot keeps its place whatever the slots are doing.
        self.assertEqual(narrow[2].index('#0'), narrow[5].index('#2'))
        self.assertEqual(narrow[2].index('#1'), narrow[5].index('#3'))
        for slot in slots:
            slot.update(observed=True, activity='decode', decode_rate=42)
        self.assertEqual([row.index('#') for row in screen(123) if '#' in row],
                         [row.index('#') for row in narrow if '#' in row])

    def test_led_ports_choose_and_order_the_led_endpoints(self):
        def slots(n):
            return [dict(id=i, observed=False, activity='idle') for i in range(n)]
        host = dict(hardware=dict(gpus=[dict(temp=66)]), led_ports=[18196, 18194],
                    endpoints=[dict(name='Inference', port=18194, slots=slots(4)), dict(name='embed', port=18210, slots=slots(2)),
                               dict(name='gufo', port=18196, slots=slots(2))])
        text = '\n'.join(deck.ANSI.sub('', row) for row in deck.host_led_rows(host, 200, True))
        self.assertNotIn(':18210', text)
        self.assertLess(text.index(':18196 #1'), text.index(':18194 #0'))
        host.pop('led_ports')
        self.assertIn(':18210', '\n'.join(deck.ANSI.sub('', row) for row in deck.host_led_rows(host, 200, True)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'inventory.json'
            for ports, ok in (([18196], True), (['18196'], False), (18196, False)):
                path.write_text(json.dumps(dict(local='LAPTOP', hosts=[dict(name='GPUBOX', ssh='gpubox', led_ports=ports)])))
                if ok:
                    self.assertEqual(infra.inventory(path)['hosts'][0]['led_ports'], ports)
                else:
                    self.assertRaises(ValueError, infra.inventory, path)

    def test_listener_scope_replacement_and_late_sample(self):
        listing = '\n'.join([
            'LISTEN 0 512 127.0.0.1:1234 0.0.0.0:* users:(("llama-server",pid=91,fd=4))',
            'LISTEN 0 512 [::1]:1234 [::]:* users:(("llama-server",pid=91,fd=5))',
            'LISTEN 0 512 0.0.0.0:18194 0.0.0.0:* users:(("llama-server",pid=19,fd=4))',
            'LISTEN 0 512 127.0.0.1:5555 0.0.0.0:* users:(("claude",pid=35,fd=16))',
        ])
        targets = host_probe.inference_listeners(listing, {18194})
        key, = targets
        self.assertEqual(key, (1234, '127.0.0.1', 'llama-server', 91))
        self.assertNotIn('key_file', targets[key])
        def register(entries, now):
            self.host.ingest('!discovery', {'available': True, 'listeners': list(entries.items())}, now)
        register(targets, 1)
        self.host.ingest(list(key), self.sample, 2)
        self.assertEqual(self.host.endpoints[key].view(2, True)['models'], ['example'])
        self.host.ingest('!discovery', {'available': False}, 3)
        self.assertIn(key, self.host.endpoints)
        next_targets = host_probe.inference_listeners(listing.replace('pid=91', 'pid=92'), {18194})
        register(next_targets, 4)
        self.host.ingest(list(key), self.sample, 5)
        self.assertNotIn(key, self.host.endpoints)
        self.assertIsNone(self.host.endpoints[next(iter(next_targets))].view(5, True)['slots'])
        register({}, 7)                                               # the listener ends: its block stays
        replacement = next(iter(next_targets))
        self.assertEqual(list(self.host.endpoints), ['Inference', replacement])
        self.assertEqual(self.host.endpoints[replacement].view(8, True)['state'], 'offline')
        other = host_probe.inference_listeners(listing.replace(':1234', ':5678').replace('pid=91', 'pid=93'), {18194})
        register(other, 9)                                            # a new server takes the ended block's place
        self.assertEqual(list(self.host.endpoints), ['Inference', next(iter(other))])
        register({**other, **next_targets}, 10)                       # two at once: a block is added at the end
        self.assertEqual(list(self.host.endpoints), ['Inference', next(iter(other)), replacement])

    def test_finish_reason_and_observed_counts(self):
        self.host.ingest('Inference', self.sample, 10)
        self.ep.recent = [
            dict(slot=0, task=1, end=10, source='metrics', status='limit', output=6144, output_exact=True,
                 engine_first_token_s=4.671),
            dict(slot=1, task=2, end=9, source='slots', status='done', input=None, new=0, output=0),
            dict(slot=2, task=3, end=8, source='slots', status='done', new=4, output=35),
        ]
        snap = self.monitor.snapshot(11)
        text = deck.ANSI.sub('', '\n'.join(deck.render(snap, 150, 35)))
        rows = {}
        for line in text.splitlines():
            parts = line.split()
            if line.startswith('    ') and len(parts) > 3 and parts[0] == 'limit':
                rows[parts[2]] = parts
            elif line.startswith('    ') and len(parts) > 3 and deck.re.fullmatch(r'\d\d:\d\d:\d\d', parts[0]):
                rows[parts[1]] = parts                                   # a normal end leaves the first column empty
        self.assertEqual(rows['1'][0], 'limit')
        self.assertIn("6'144", rows['1'])
        self.assertEqual(rows['1'][-2:], ['4.7', 's'])                  # TTFT as the engine reports it
        self.assertIn('TTFT   metrics, poll', text)                   # the sources, once in the header
        self.assertEqual(rows['2'][-3:], ['—', '—', '—'])              # output, decode and TTFT unknown
        self.assertIn('≥35', rows['3'])
        narrow = deck.ANSI.sub('', '\n'.join(deck.render(snap, 90, 35)))     # two-line form below the table width
        for expected in ('limit ', "output 6'144", 'TTFT', 'fresh —', 'output —', 'output ≥35',
                         'recent requests   metrics, poll'):          # the table's words, the sources once
            self.assertIn(expected, narrow)
        for old in ('Token limit', 'Done ', ' @ ', 't/s', '[metrics]', 'duration'):
            self.assertNotIn(old, narrow)
        at80 = deck.ANSI.sub('', '\n'.join(deck.render(snap, 80, 35))).splitlines()
        self.assertTrue(any(line.rstrip().endswith('TTFT 4.7 s') for line in at80))   # 80 columns hold the line

    def test_overview_shows_ten_recent_completions_and_highlights_model(self):
        self.host.ingest('Inference', self.sample, 100)
        self.ep.recent = [
            dict(slot=0, task=i, end=90+i, source='metrics', status='done')
            for i in range(-3, 8)
        ]
        frame = '\n'.join(deck.render(self.monitor.snapshot(100), 145, 48))
        self.assertIn('example', frame)
        self.assertNotIn(deck.GOLD + 'example', frame)                 # served names are not highlighted
        plain = deck.ANSI.sub('', frame)
        endpoint = next(line for line in plain.splitlines() if 'example' in line)
        self.assertNotIn(' ago', endpoint)
        self.assertEqual([int(line.split()[1]) for line in plain.splitlines()
                          if done_row(line)], list(range(7, -3, -1)))                          # newest first, ten rows
        self.assertEqual(sum(line.lstrip().startswith('result ') for line in plain.splitlines()), 1)
        header = next(line for line in plain.splitlines() if line.lstrip().startswith('result '))
        self.assertEqual(header.split()[:12], ['result', 'ended', 'req', 'dur', 'prompt', 'reuse', 'fresh',
                                               'prefill', 'output', 'decode', 'TTFT', 'metrics'])
        later = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(400), 145, 48)))
        self.assertEqual(sum(done_row(line) for line in later.splitlines()), 10)  # rows do not expire

    def test_failed_slot_read_keeps_slots_and_history(self):
        busy = dict(self.sample, slots=[{'id': 0, 'id_task': 9, 'is_processing': True, 'n_ctx': 4096,
                                         'n_prompt_tokens': 100, 'n_prompt_tokens_processed': 100,
                                         'next_token': [{'n_decoded': 3}]}])
        self.host.ingest('Inference', busy, 1)
        tracker = self.ep.source
        tracker.history.append(dict(slot=0, task=8, end=0.5, source='metrics', status='done'))
        self.ep.recent = list(tracker.history)
        self.host.ingest('Inference', dict(self.sample, slots_status=None, slots=None), 4)    # one read timed out
        view = self.ep.view(4, True)
        self.assertEqual([s['id'] for s in view['slots']], [0])
        self.assertEqual([r['task'] for r in view['history']], [8])
        self.host.ingest('Inference', busy, 7)
        self.assertIs(self.ep.source, tracker)                       # no fresh tracker after a single miss
        self.host.ingest('Inference', dict(busy, models=['other']), 10)   # another model: new tracker
        self.assertIsNot(self.ep.source, tracker)
        self.assertEqual([r['task'] for r in self.ep.view(10, True)['history']], [8])   # rows carried over
        self.host.ingest('Inference', dict(busy, slots_status=401, slots=None), 11)
        self.assertEqual(self.ep.view(11, True)['history'], [])        # access denied clears them

    def test_gpu_process_rows_keep_their_place(self):
        trends = infra.HostTrends()
        def sample(processes, now):
            host = dict(name='h', hardware=dict(gpu_processes=processes), endpoints=[])
            trends.annotate([host], now)
            return host
        a = dict(pid=1, name='llama-server', activity='active', ports=[18196])
        b = dict(pid=2, name='llama-bench', activity='device open', ports=[])
        host = sample([a], 10)
        self.assertEqual([r and r['pid'] for r in host['process_rows']], [1, None])
        host = sample([a, b], 11)
        self.assertEqual([r['pid'] for r in host['process_rows']], [1, 2])
        host = sample([b, dict(a, activity='last seen', seen_ago=1)], 12)   # 1 ended; the probe's leftover ignored
        self.assertEqual([r and r['pid'] for r in host['process_rows']], [None, 2])    # its row is empty at once
        c, d = dict(pid=3, name='gufo', activity='active'), dict(pid=4, name='x', activity='active')
        host = sample([b, c, d], 31)                                  # 3 takes the empty row; 4 does not fit
        self.assertEqual([r['pid'] for r in host['process_rows']], [3, 2])
        self.assertEqual(host['process_more'], 1)
        host = dict(name='h', hardware={}, endpoints=[])              # stale host: rows unchanged
        trends.annotate([host], 32)
        self.assertEqual([r['pid'] for r in host['process_rows']], [3, 2])
        snap = dict(now=32.0, wall_offset=0.0, hosts=[dict(host, platform='Linux', state='connected', age=0)])
        text = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 20, {})))
        self.assertIn('+1 more', text)
        first = next(i for i, l in enumerate(text.splitlines()) if l.startswith('  PID '))
        self.assertIn('+1 more', text.splitlines()[first + infra.PROCESS_ROWS - 1])   # the rows keep their number
        host = sample([dict(a, pid=5)], 40)                            # both ended, a new one with its port
        snap = dict(now=40.0, wall_offset=0.0, hosts=[dict(host, platform='Linux', state='connected', age=0)])
        plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 20, {}))).splitlines()
        first = next(i for i, l in enumerate(plain) if l.startswith('  PID '))
        lines = plain[first:first + infra.PROCESS_ROWS]
        self.assertEqual([l.split() for l in lines], [['PID', '5', 'llama-server'], []])   # no model file: the name
        self.assertFalse(plain[first + infra.PROCESS_ROWS].strip() == '')     # the blank place is kept, not dropped
        self.assertNotIn('ended', '\n'.join(lines))

    def test_gpu_process_gets_only_the_endpoint_ports_of_its_own_pid(self):
        rows = [dict(pid=10, name='.gufo-wrapped'), dict(pid=20, name='strata-engine'), dict(pid=30, name='bench')]
        pids = {18196: 10, 8080: 10, 18300: 19}                       # 8080 is no endpoint; 18300 is the parent's
        host_probe.attach_ports(rows, pids, {18194, 18196, 18300})
        self.assertEqual([r['ports'] for r in rows], [[18196], [], []])

    def test_unreachable_endpoint_keeps_slot_rows_and_led(self):
        slots = [dict(id=i, is_processing=False, n_ctx=32768) for i in range(2)]
        self.host.ingest(None, dict(ram_total=8 * 2**30, gpus=[dict(temp=40)]), 1)
        self.host.ingest('Inference', dict(self.sample, slots=slots), 1)
        def lines(now):
            self.host.ingest(None, dict(ram_total=8 * 2**30, gpus=[dict(temp=40)]), now)
            return [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(now), 130, 60)]
        before = lines(2)
        self.host.ingest('Inference', dict(model_status=None, health_status=None, slots_status=None,
                                           metrics_status=None, models=None), 30)
        after = lines(31)
        rows = lambda text: [i for i, line in enumerate(text) if line.lstrip().startswith(('#0 ', '#1 ', 'slot ', 'result '))]
        self.assertEqual(rows(before), rows(after))
        self.assertIn('offline', '\n'.join(after))
        self.assertEqual(sum('OFFLINE' in line for line in after), 1)    # one LED caption row, both fields in it

    def test_recent_block_keeps_its_height(self):
        self.host.ingest('Inference', self.sample, 10)
        def block(recent):
            self.ep.recent = recent
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(10), 140, 60)]
            head = next(i for i, line in enumerate(lines) if line.lstrip().startswith('result '))
            slots = next(i for i, line in enumerate(lines) if line.lstrip().startswith('slot '))
            return head, slots
        empty = block([])
        one = block([dict(slot=0, task=1, end=9, source='metrics', status='done')])
        self.assertEqual(empty, one)                                  # same height with and without a request
        self.assertLess(empty[1], empty[0])                           # live slots above the history

    def test_history_height_does_not_follow_the_window(self):
        self.host.ingest('Inference', self.sample, 100)
        self.ep.recent = [dict(slot=0, task=i, end=50+i, source='metrics', status='done') for i in range(1, 31)]
        def rows(height):
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(100), 140, height)]
            self.assertEqual(len(lines), height)
            return sum(done_row(line) for line in lines)
        self.assertEqual([rows(40), rows(70)], [deck.RECENT_ROWS] * 2)

    def test_short_window_shrinks_histories_to_three_rows_before_dropping_leds(self):
        # GPUBOX as on 2026-12-05: four Gufo slots with a full history plus a discovered embedding server.
        self.host.ingest(None, dict(gpus=[dict(temp=56)], cpu_thermal=dict(temp=56), ram_available=12e9, ram_total=59e9), 1)
        self.host.ingest('Inference', dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 262144}
                                                               for i in range(4)]), 1)
        key = (18210, '127.0.0.1', 'llama-server', 153636)
        self.host.ingest('!discovery', {'available': True, 'listeners': [
            (key, dict(port=18210, address='127.0.0.1', name='llama-server :18210', adapter='llama.cpp'))]}, 1)
        self.host.ingest(list(key), dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 4096}
                                                             for i in range(2)]), 1)
        self.ep.recent = [dict(slot=0, task=i, end=-50+i, source='metrics', status='done') for i in range(1, 31)]
        def screen(height):
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(2), 123, height)]
            return sum(done_row(line) for line in lines), sum('▀' in line for line in lines)
        full_leds = screen(120)[1]
        seen = [screen(height) for height in range(120, 30, -1)]
        self.assertIn((deck.RECENT_ROWS_MIN, full_leds), seen)                # three rows, every LED still there
        for done, leds in seen:
            if leds < full_leds:
                self.assertLessEqual(done, deck.RECENT_ROWS_MIN)             # an LED goes only after the history shrank

    def test_short_window_gives_up_empty_offline_slot_details_before_leds(self):
        # GPUBOX at 23:17 on 2026-12-05: Strata's eight-slot probe profile has gone (8 offline slots kept), Gufo runs.
        self.host.ingest(None, dict(gpus=[dict(temp=63)], cpu_thermal=dict(temp=63), ram_available=15e9, ram_total=59e9), 100)
        self.host.ingest('Inference', dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 131072}
                                                               for i in range(8)]), 1)
        self.host.ingest('Inference', dict(model_status=None), 100)                # unreachable: rows kept offline
        key = (18210, '127.0.0.1', 'llama-server', 153636)
        self.host.ingest('!discovery', {'available': True, 'listeners': [
            (key, dict(port=18210, address='127.0.0.1', name='llama-server :18210', adapter='llama.cpp'))]}, 100)
        self.host.ingest(list(key), dict(self.sample, slots=[{'id': i, 'is_processing': False, 'n_ctx': 4096}
                                                             for i in range(4)]), 100)
        def screen(height):
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(101), 123, height)]
            remote = lines[next(i for i, line in enumerate(lines) if 'GPUBOX' in line):]
            offline = [i for i, line in enumerate(remote) if line.startswith('    #') and 'offline' in line]
            return len(offline), sum('▀' in line for line in lines)
        slots, full_leds = screen(120)
        self.assertEqual(slots, 8)                                # one row per slot, no detail rows
        seen = [screen(height) for height in range(120, 40, -1)]
        self.assertIn((8, full_leds), seen)                       # a shorter window keeps every LED and slot row

    def test_plain_start_opens_saved_overview(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(deck, '__file__', str(Path(tmp, 'inferdeck.py'))):
            # A fresh checkout has no infrastructure.json: a plain start keeps to this computer.
            self.assertIsNone(deck.parse_options([], saved_inventory=True).inventory)
            Path(tmp, 'infrastructure.json').write_text(json.dumps(dict(local='LAPTOP', hosts=[])), encoding='utf-8')
            self.assertIsNotNone(deck.parse_options([], saved_inventory=True).inventory)
            self.assertIsNone(deck.parse_options(['--local'], saved_inventory=True).inventory)
            self.assertIsNone(deck.parse_options(['--demo'], saved_inventory=True).inventory)
        self.assertIsNone(deck.parse_options([]).inventory)

    def test_example_inventory_is_valid_and_names_this_computer(self):
        config = infra.inventory(str(Path(__file__).with_name('infrastructure.example.json')))
        self.assertEqual(config['local'], infra.socket.gethostname())
        self.assertEqual([(h['name'], h['ssh']) for h in config['hosts']], [('GPUBOX', 'gpubox')])
        options = deck.parse_options(['--infrastructure', str(Path(__file__).with_name('infrastructure.example.json'))])
        self.assertEqual([h['name'] for h in options.inventory['hosts']], ['GPUBOX'])

    def test_length_reported_by_loop_guard_and_model_alias(self):
        source = self.monitor.sources[0]
        source.ingest(10, dict(slots=(200, [dict(id=0, n_ctx=139264, is_processing=False)], None),
                               props=(200, dict(model_alias='example-model', model_path='/models/Bonsai-IQ2_XXS.gguf'), None),
                               strata=dict(time=100, engine={}, live={'state': 'idle'},
                                           requests=[dict(id='abc', time=80, duration_s=20, finish='length',
                                                          output_tokens=6144, reasoning_repeat_coverage=.254)])))
        row, = source.history
        self.assertEqual((row['status'], row['repeat_coverage']), ('length', .254))
        frame = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(10), 150, 35)))
        for expected in ('example-model', 'Weights  Bonsai-IQ2_XXS.gguf', 'repeat 25.4%'):
            self.assertIn(expected, frame)
        row = next(line for line in frame.splitlines() if 'repeat 25.4%' in line)
        self.assertEqual(row.split()[0], 'length')
        self.assertNotIn('limit', row)

    def test_stopped_local_server_keeps_its_history_until_a_new_one_takes_the_port(self):
        monitor = deck.Monitor(deck.parse_options([]))
        first, = monitor.discover(0, {8195: 10}, {10: 'llama-server.exe'})
        first.history.appendleft(dict(slot=0, task=1, end=5, source='metrics', status='done'))
        monitor.discover(10, {}, {})                         # one missed listener snapshot keeps the source
        first.state = 'offline'
        monitor.discover(11, {}, {})
        self.assertTrue(first.retired)
        ep, = monitor.snapshot(4000)['hosts'][0]['endpoints']  # an hour later the history is still there
        self.assertTrue(ep['state'].startswith('stopped '))
        self.assertEqual([r['task'] for r in ep['history']], [1])
        second, = monitor.discover(4001, {8195: 11}, {11: 'llama-server.exe'})
        self.assertEqual([r['task'] for r in second.history], [1])
        self.assertEqual(len(monitor.snapshot(4002)['hosts'][0]['endpoints']), 1)

    def test_strata_request_list_replaces_poll_estimates(self):
        record = dict(id='5f5eced22c22', time=time.time() - 80, duration_s=69.9, finish='length', prompt_tokens=6373,
                      reused=0, output_tokens=3000, first_engine_token_s=11.927, prompt_ms=12094.2, decode_tok_s=51.6)
        def get(port, path, headers, address='127.0.0.1'):
            data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'x'}]},
                    '/slots': [{'id': 0, 'n_ctx': 262144, 'is_processing': False}],
                    '/metrics': json.dumps({'live': {'state': 'idle'}, 'requests': [record]})}
            return 200, data[path]
        poll = lambda: host_probe.poll_endpoint(dict(name='Strata', adapter='llama.cpp', port=18300), get)
        self.ep.ingest(5, poll())
        self.ep.ingest(8, poll())                            # the same request on the next poll is not a second row
        row, = self.ep.view(8, True)['history']
        self.assertEqual((row['source'], row['status'], row['input'], row['output'], row['decode_rate']),
                         ('strata', 'length', 6373, 3000, 51.6))
        self.assertAlmostEqual(row['prefill_rate'], 526.9, places=1)
        self.host.ingest(None, dict(ram_total=8 * 2**30, gpus=[dict(temp=40)]), 8)
        frame = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(8), 150, 60, {'infrastructure': True})))
        line = next(l for l in frame.splitlines() if l.lstrip().startswith('length '))
        self.assertIn('5f5ece', line)                         # Strata's own request id, not a number
        self.assertIn('TTFT   strata', frame)                 # the source, once in the table header

    def test_process_replacement_rechecks_adapter_and_readiness(self):
        monitor = deck.Monitor(deck.parse_options([]))
        first, = monitor.discover(0, {59201: 10}, {10: 'llama-server.exe'})
        second, = monitor.discover(2, {59201: 11}, {11: 'ollama.exe'})
        self.assertTrue(first.retired)
        self.assertIsInstance(second, deck.OllamaSource)
        second.ingest(3, {'ps': (404, None, None)})
        self.assertEqual(second.view(3)['state'], 'model list unavailable')
        second.ingest(4, {'ps': (200, {'models': []}, None)})
        ep, = monitor.snapshot(5)['hosts'][0]['endpoints']
        self.assertEqual(ep['state'], 'models listed · readiness unknown')
        self.assertEqual(monitor.snapshot(25)['hosts'][0]['endpoints'][0]['state'], 'stale')
        monitor.discover(26, {59201: 12}, {12: 'python.exe'})
        self.assertTrue(second.retired)
        self.assertFalse(monitor.snapshot(26)['hosts'][0]['endpoints'])

    def test_permission_failure_reconnect_and_expiry(self):
        self.host.ingest(None, {'ram_total': 64 * 2**30}, 1)
        self.host.ingest('Inference', self.sample, 1)
        self.assertEqual(self.ep.view(2, True)['state'], 'ready · metrics unavailable')
        self.assertIsNone(self.ep.view(2, True)['slots'][0]['occupancy'])
        self.assertEqual(self.host.view(20)['hardware'], {})
        stale, = self.ep.view(20, True)['slots']                     # the row stays, without values
        self.assertEqual((stale['id'], stale['phase'], stale['occupancy'], stale['n_ctx']), (0, 'offline', None, 4096))
        self.host.ingest('Inference', dict(self.sample, slots_status=401, slots=None), 21)
        self.assertEqual(self.ep.view(22, True)['state'], 'health OK · access denied (slots)')
        self.assertIsNone(self.ep.view(22, True)['slots'])
        self.host.ingest('Inference', self.sample, 23)
        self.assertIsNone(self.ep.view(24, False)['models'])
        self.assertEqual(self.ep.view(24, True)['state'], 'ready · metrics unavailable')
        self.assertEqual(infra.endpoint_status({'model_status': 200, 'models': ['m']}, 'openai'),
                         'models listed · readiness unknown')

    def test_local_and_remote_same_port_and_slot_id(self):
        self.monitor.apply_ports(0, {18194: 123})
        self.host.ingest('Inference', self.sample, 1)
        snap = self.monitor.snapshot(2)
        self.assertEqual(len(snap['servers']), 1)
        self.assertEqual(snap['processes'][18194]['pid'], 123)
        self.assertNotIn('processes', snap['hosts'][0])
        for w, h in [(60, 15), (120, 30)]:
            lines = deck.render(snap, w, h)
            self.assertEqual([deck.visible(line) for line in lines], [w]*h)
            self.assertIn('GPUBOX', ''.join(lines))
        self.assertNotIn('GPUBOX', ''.join(deck.render(snap, 120, 30, {'infrastructure': False})))

    def test_scoped_auth_and_read_only_wire_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp, 'key')
            config = dict(self.ep.config, key_file=str(key))
            self.assertEqual(host_probe.poll_endpoint(config), {'key_error': True})
            key.write_text('fixture-key')
            def get(port, path, headers):
                self.assertEqual(port, 18194)
                self.assertEqual(headers, {'Authorization': 'Bearer fixture-key'})
                data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'm'}]},
                        '/slots': [{'id': 1, 'prompt': 'private', 'is_processing': True}],
                        '/metrics': '# comment\nllamacpp:prompt_tokens_total 10'}
                return 200, data[path]
            data = host_probe.poll_endpoint(config, get)
            self.assertEqual(data['slots'], [{'id': 1, 'is_processing': True}])
            self.assertNotIn('fixture-key', json.dumps(data))
            self.assertEqual(data['models'], ['m'])

    def test_gufo_listener_is_polled_like_llama_cpp(self):
        listing = 'LISTEN 0 512 127.0.0.1:18200 0.0.0.0:* users:((".gufo-wrapped",pid=77,fd=9))'
        (key, target), = host_probe.inference_listeners(listing, {18194}).items()
        self.assertEqual(key, (18200, '127.0.0.1', '.gufo-wrapped', 77))
        self.assertEqual((target['name'], target['adapter']), ('gufo :18200', 'gufo'))
        paths = []
        def get(port, path, headers, address):
            paths.append(path)
            data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'coder-q4kxl'}]},
                    '/slots': [{'id': 0, 'n_ctx': 131072, 'is_processing': False}],
                    '/metrics': 'gufo_request_success_total 3\nllamacpp:prompt_tokens_total 26200'}
            return 200, data[path]
        data = host_probe.poll_endpoint(target, get)
        self.assertEqual(paths, ['/v1/models', '/health', '/slots', '/metrics'])
        self.assertEqual(data['metrics'], 'llamacpp:prompt_tokens_total 26200')
        self.assertEqual(infra.endpoint_status(data, 'gufo'), 'ready')

    def test_gufo_image_server_rows_from_its_journal(self):
        # gufo-image (qwen-image-2.1-turbo) on GPUBOX on 2026-12-05, lines as its journal printed them (shortened).
        paths = []
        def get(port, path, headers, address):
            paths.append(path)
            data = {'/health': {'status': 'ok'},
                    '/v1/models': {'data': [{'id': 'qwen-image-2.1-turbo', 'capability': 'image'}]}}
            return (200, data[path]) if path in data else (404, None)
        data = host_probe.poll_endpoint(dict(name='gufo :18196', adapter='gufo', port=18196, address='127.0.0.1'), get)
        self.assertEqual(paths, ['/v1/models', '/health'])                      # no 404 polling of /slots, /metrics
        self.assertEqual(infra.endpoint_status(data, 'gufo'), 'ready · image generation')
        t = '2026-12-05T22:01:30.000000000+01:00 2026-12-05 21:01:30 '
        lines = [
            t + '[WARN] [http] request=r104 event=completed method=GET path=/slots status=404 duration_ms=0.0 '
            'outcome=completed  error_code=not_found',
            t + '[INFO] [http] request=r75 event=received method=POST path=/v1/images/generations body_bytes=226',
            t + '[INFO] [image] request=r75 event=generated mode=generate seed=144863436610412 size=1024x1024 '
            'references=0 steps=8 guidance_scale=1 prompt_ms=96.3579 denoise_ms=20009.8 vae_ms=857.638 total_ms=20969.1',
            t + '[INFO] [http] request=r75 event=completed method=POST path=/v1/images/generations status=200 '
            'duration_ms=21012.6 outcome=completed rss_mib=530',
            t.replace(':30', ':53') + '[WARN] [http] request=r135 event=completed method=POST '
            'path=/v1/images/generations status=400 duration_ms=1.8 outcome=completed  error_code=invalid_request',
        ]
        journal = host_probe.GufoJournal()
        records = [r for r in map(journal.parse, lines) if r]
        self.assertEqual([(r['request'], r.get('kind')) for r in records], [('r75', 'image'), ('r135', 'image')])
        self.assertNotIn('seed', records[0])
        self.assertEqual((records[0]['size'], records[0]['steps'], records[0]['denoise_ms']), ('1024x1024', 8, 20009.8))
        self.assertEqual(journal.images, {})

        self.ep.ingest(100, dict(data, engine='gufo', journal=records))
        view = self.ep.view(100, True)
        self.assertTrue(view['image'])
        self.assertEqual([(r['task'], r['status']) for r in view['history']], [(135, 'failed'), (75, 'image')])
        header, rows, _ = deck.recent_table_rows(view['history'], 160, wall_offset=time.time() - 100)
        text = deck.ANSI.sub('', '\n'.join(rows))
        self.assertIn('error invalid_request', text)
        self.assertIn('1024x1024   8 steps   encode', text)
        self.assertIn('denoise 20', text)
        self.assertIn('  21 s', text)
        self.assertIn('2 ms', text)                                               # the refused request

    def test_strata_request_outside_its_slots_has_a_fixed_row(self):
        # Bulk-S on GPUBOX, 2026-12-05 22:49: two slots idle in /slots, one request running outside them.
        live = {"state": "generating", "queued": 0, "phase": "thinking", "prompt_tokens": 25456, "prompt_read": None,
                "prompt_total": None, "generated": 6580, "max_tokens": 16384, "elapsed_s": 171.3, "tok_s": 53.1,
                "tok_s_mean": 44.7, "prefill_tok_s_mean": 1064.2, "reused": 0, "parallel": 2, "running": 1,
                "slots": [{"slot": 0, "state": "idle", "held_tokens": 121899}], "outside_slots": 1, "waiting": 0}
        slots = [{'id': 0, 'n_ctx': 262144, 'is_processing': False, 'n_prompt_tokens': 121899},
                 {'id': 1, 'n_ctx': 262144, 'is_processing': False, 'n_prompt_tokens': 1628}]
        def get(port, path, headers, address='127.0.0.1'):
            data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'bulk-strata'}]}, '/slots': slots,
                    '/metrics': json.dumps({'live': live, 'requests': []})}
            return 200, data[path]
        poll = lambda: host_probe.poll_endpoint(dict(name='Strata', adapter='llama.cpp', port=18300), get)
        def screen(at):
            self.host.ingest('Inference', poll(), at)
            lines = [deck.ANSI.sub('', line).rstrip() for line in deck.render(self.monitor.snapshot(at), 140, 80)]
            return lines, self.ep.view(at, True)
        busy, view = screen(5)
        self.assertEqual([s['observed'] for s in view['slots']], [False, False])       # the slots are idle
        self.assertEqual((view['outside']['phase'], view['outside']['rate']), ('decode', 53.1))
        self.assertIn("    outside slots  generating, thinking   prompt 25'456   output 6'580 / 16'384   decode 53.1 tok/s", busy)
        self.assertEqual(infra.slot_rates(dict(endpoints=[view]))[0], 53.1)
        live.update(state='reading', phase=None, prompt_read=12000, prompt_total=25456, generated=None, tok_s=None)
        reading, view = screen(6)
        self.assertIn("    outside slots  reading   prompt 12'000 / 25'456   prefill 1064 tok/s", reading)
        self.assertEqual(infra.slot_rates(dict(endpoints=[view]))[1], 1064.2)
        live.update(state='idle', running=0, outside_slots=0)
        idle, view = screen(7)
        self.assertIsNone(view['outside'])
        self.assertIn('    outside slots  —', idle)
        row = lambda lines: next(i for i, line in enumerate(lines) if 'outside slots' in line)
        self.assertEqual(row(busy), row(idle))                                         # nothing moves

    def test_strata_per_slot_live_rates_reach_both_leds(self):
        # Bulk-S on GPUBOX, 2026-12-06 00:06:57: two blind-test runs decoding in parallel.
        live = {"state": "generating", "phase": "thinking", "prompt_tokens": 129, "generated": 1717, "tok_s": 57.6,
                "tok_s_mean": 53.6, "prefill_tok_s_mean": 71.8, "reused": 124, "parallel": 2, "running": 2,
                "slots": [{"slot": 0, "state": "decoding", "prompt_tokens": 130, "prompt_read": None, "generated": 1691,
                           "elapsed_s": 63.7, "tok_s": 26.6, "note": "dropped"},
                          {"slot": 1, "state": "decoding", "prompt_tokens": 129, "prompt_read": None, "generated": 1717,
                           "elapsed_s": 63.7, "tok_s": 27.1}],
                "outside_slots": 0, "waiting": 0}
        slots = [{'id': 0, 'n_ctx': 131072, 'is_processing': True, 'n_prompt_tokens': 130},
                 {'id': 1, 'n_ctx': 131072, 'is_processing': True, 'n_prompt_tokens': 129}]
        def get(port, path, headers, address='127.0.0.1'):
            data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'bulk-strata'}]}, '/slots': slots,
                    '/metrics': json.dumps({'live': live, 'requests': []})}
            return 200, data[path]
        poll = lambda: host_probe.poll_endpoint(dict(name='Strata', adapter='llama.cpp', port=18300), get)
        data = poll()
        self.assertEqual(data['strata_live']['slots'][0], {'slot': 0, 'state': 'decoding', 'prompt_tokens': 130,
                                                           'generated': 1691, 'elapsed_s': 63.7, 'tok_s': 26.6})
        self.ep.ingest(5, data)
        view = self.ep.view(5, True)
        self.assertEqual([(s['phase'], s['decode_rate']) for s in view['slots']], [('decode', 26.6), ('decode', 27.1)])
        self.assertAlmostEqual(infra.slot_rates(dict(endpoints=[view]))[0], 53.7)
        live['slots'][1].update(state='reading', generated=None, tok_s=None, prompt_read=900)
        self.ep.ingest(6, poll())
        view = self.ep.view(6, True)
        self.assertEqual([(s['phase'], s.get('prefill_rate')) for s in view['slots']][1], ('prefill', 71.8))

    def test_strata_live_block_gives_the_led_its_phase_and_rate(self):
        live = {'state': 'writing', 'generated': 120, 'tok_s': 61.5, 'prompt_tokens': 6373, 'elapsed_s': 14.0}
        def get(port, path, headers, address='127.0.0.1'):
            data = {'/health': {'status': 'ok'}, '/v1/models': {'data': [{'id': 'x'}]},
                    '/slots': [{'id': 0, 'n_ctx': 262144, 'is_processing': True, 'n_prompt_tokens': 6373}],
                    '/metrics': json.dumps({'engine': {'version': '0.1.73'}, 'live': live})}
            return 200, data[path]
        data = host_probe.poll_endpoint(dict(name='Strata', adapter='llama.cpp', port=18300), get)
        self.assertNotIn('metrics', data)
        self.assertEqual(data['strata_live']['tok_s'], 61.5)
        self.ep.ingest(5, data)
        slot, = self.ep.view(5, True)['slots']
        self.assertEqual((slot['phase'], slot['decode_rate']), ('decode', 61.5))
        live.update(state='reading', tok_s=None, prefill_tok_s_mean=812.0)
        self.ep.ingest(6, host_probe.poll_endpoint(dict(name='Strata', adapter='llama.cpp', port=18300), get))
        slot, = self.ep.view(6, True)['slots']
        self.assertEqual((slot['phase'], slot['prefill_rate']), ('prefill', 812.0))

    def test_configured_port_names_the_engine_that_owns_it(self):
        listing = '\n'.join([
            'LISTEN 0 512 127.0.0.1:18194 0.0.0.0:* users:((".gufo-wrapped",pid=139593,fd=9))',
            'LISTEN 0 512 127.0.0.1:18195 0.0.0.0:* users:(("python3",pid=33475,fd=3))',
            'LISTEN 0 512 192.0.2.10:445 0.0.0.0:* users:(("smbd",pid=5,fd=3))',
        ])
        self.assertEqual(host_probe.port_owners(listing), {18194: 'gufo', 18195: 'python3'})
        self.host.ingest('Inference', dict(self.sample, engine='gufo'), 1)
        self.assertEqual(self.ep.view(1, True)['engine'], 'gufo')
        self.host.ingest('Inference', dict(self.sample), 2)             # an owner not seen keeps the last name
        self.assertEqual(self.ep.view(2, True)['engine'], 'gufo')
        snap = self.monitor.snapshot(2)
        text = deck.ANSI.sub('', '\n'.join(deck.render(snap, 120, 60, {'infrastructure': True})))
        self.assertIn('Gufo :18194   ready', text)          # the engine that owns the port names the block

    def test_gufo_journal_rows_replace_poll_estimates(self):
        # Lines as `podman logs -t gufo-coder` printed them on GPUBOX on 2026-12-05 (fields shortened).
        stamp = '2026-12-05T00:42:15.350267000+01:00'
        lines = [
            f'{stamp} 2026-12-04 23:42:15 [INFO] [http] request=r2101 event=completed method=GET path=/v1/models '
            'status=200 duration_ms=0.2 outcome=completed',
            f'{stamp} 2026-12-04 23:42:15 [INFO] [http] request=r2102 event=received method=POST '
            'path=/v1/chat/completions body_bytes=900',
            '2026-12-05T00:42:03.471420000+01:00 2026-12-04 23:42:03 [INFO] [http] request=r2099 event=completed '
            'method=POST path=/v1/chat/completions status=200 duration_ms=3408.1 outcome=completed prompt_tokens=27690 '
            'prefill_tokens=204 generated_tokens=200 finish=length cache=memory cached_tokens=27486 queue_ms=12.0 '
            'ttft_ms=180.5 prefill_tps=1130.2 decode_tps=62.3 batch_width=1 acceptance_pct=55.0',
            f'{stamp} 2026-12-04 23:42:15 [INFO] [http] request=r2102 event=completed method=POST '
            'path=/v1/chat/completions status=200 duration_ms=2950.0 outcome=disconnected prompt_tokens=52 '
            'prefill_tokens=52 generated_tokens=200 finish=cancelled cache=miss cached_tokens=0 ttft_ms=60.0 '
            'prefill_tps=866.7 decode_tps=68.8 batch_width=1',
        ]
        journal = host_probe.GufoJournal()
        records = [r for r in map(journal.parse, lines) if r]
        self.assertEqual([r['request'] for r in records], ['r2099', 'r2102'])     # chat completions only
        self.assertNotIn('path', records[0])
        self.assertEqual((records[0]['decode_tps'], records[0]['cached_tokens']), (62.3, 27486))
        self.assertEqual(host_probe.GufoJournal.container_of(
            '0::/user.slice/user@1000.service/user.slice/libpod-' + 'ab' * 32 + '.scope/container\n'), 'ab' * 32)

        self.host.ingest('Inference', dict(self.sample, engine='gufo', journal=[]), 100)
        self.assertEqual(self.ep.view(100, True)['history'], [])                 # attached: no poll rows any more
        self.host.ingest('Inference', dict(self.sample, engine='gufo', journal=records), 101)
        history = self.ep.view(101, True)['history']
        self.assertEqual([(r['task'], r['status']) for r in history], [(2102, 'cancelled'), (2099, 'length')])
        self.assertEqual((history[1]['input'], history[1]['cached'], history[1]['new'], history[1]['output']),
                         (27690, 27486, 204, 200))
        self.assertTrue(history[1]['decode_exact'] and history[1]['output_exact'])
        self.assertAlmostEqual(history[0]['end'] - history[1]['end'], 11.879, places=2)
        self.host.ingest('Inference', dict(self.sample, engine='gufo', journal=[]), 104)
        self.assertEqual(len(self.ep.view(104, True)['history']), 2)              # rows stay until replaced
        header, rows, source = deck.recent_table_rows(history, 140, wall_offset=time.time() - 104)
        text = deck.ANSI.sub('', '\n'.join(rows))
        self.assertIn('cancel', text)
        self.assertEqual(source, 'journal')                               # named once, in the header
        self.assertIn('62.3', text)

    def test_replay_recorded_llama_counters(self):
        fixture = Path(__file__).parent / 'tests/fixtures/b12651-slots.jsonl'
        for line in fixture.read_text().splitlines():
            event = json.loads(line)
            slot = event['slot']
            metrics = '\n'.join(f'{k} {v}' for k, v in event.get('metrics', {}).items())
            self.ep.ingest(event['t'], dict(self.sample, slots=[slot], metrics=metrics, metrics_status=200))
        row = next(row for row in self.ep.source.history if row['task'] == 5234)
        self.assertEqual((row['input'], row['cached'], row['new']), (65888, 32608, 33280))

    def test_public_health_does_not_override_401(self):
        source = self.monitor.sources[0]
        source.ingest(1, {'slots': (401, None, None), 'health': (200, {'status': 'ok'}, None)})
        self.assertEqual(source.state, 'access denied')

    def test_assignment_progress_and_shared_pool(self):
        slot = dict(id=1, id_task=2996, is_processing=True, n_ctx=720896, n_prompt_tokens=131072,
                    n_prompt_tokens_processed=0, next_token=[{'n_decoded': 0}])
        sample = dict(self.sample, slots=[slot], kv_pool=720896)
        self.host.ingest('Inference', sample, 0)
        text = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(0), 120, 30)))
        self.assertIn('assigned', text)
        self.assertNotIn('no observed token progress', text)             # at 0 s the phase says enough
        for t in (0, 3, 6, 9, 12, 15):
            self.host.ingest('Inference', sample, t)
        s = self.ep.view(15, True)['slots'][0]
        self.assertEqual((s['phase'], s['unchanged']), ('assigned', 15))
        text = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(15), 120, 30)))
        self.assertEqual(text.count("720'896"), 1)
        self.assertIn('no observed token progress 15 s', text)
        self.assertIsNone(self.ep.view(40, True)['kv_pool'])
        slot = dict(slot, n_prompt_tokens_processed=4, next_token=[{'n_decoded': 1}])
        self.host.ingest('Inference', dict(sample, slots=[slot]), 18)
        s = self.ep.view(18, True)['slots'][0]
        self.assertEqual((s['phase'], s['unchanged']), ('decode', 0))

    def test_between_poll_completion_and_pool_evidence(self):
        initial = ('llama_context: n_ctx = 720896\n'
                   "srv load_model: initializing, n_slots = 4, n_ctx_slot = 720896, kv_unified = 'true'\n")
        lines = ('18.04.220.509 I slot launch_slot_: id  0 | task 2716 | processing task, is_child = 0\n'
                 '18.04.220.529 I slot   operator(): id  0 | task 2716 | new prompt, n_ctx_slot = 720896, n_keep = 0, task.n_tokens = 262144\n'
                 '18.08.843.186 I slot print_timing: id  0 | task 2716 | prompt eval time = 89.22 ms / 4 tokens (22.31 ms per token, 44.83 tokens per second)\n'
                 '18.08.843.190 I slot print_timing: id  0 | task 2716 | eval time = 4533.41 ms / 128 tokens (35.70 ms per token, 28.01 tokens per second)\n'
                 '18.08.847.938 I slot release: id  0 | task 2716 | stop processing: n_tokens = 262271, truncated = 0')
        probe = host_probe.EngineLog(18201)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'engine.log')
            path.write_bytes(initial.encode())
            try:
                self.assertTrue(probe.follow(path, 'test'))
                self.host.ingest('Inference', dict(self.sample, **probe.sample(True)), 0)
                with path.open('ab') as f:
                    f.write(lines.encode())
                event = probe.sample(True)
                self.assertEqual(event['kv_pool'], 720896)
                self.assertNotIn('is_child', str(event['log_lines']))
                self.host.ingest('Inference', dict(self.sample, **event), 4)
                self.assertFalse(self.ep.view(4, True)['history'])
                with path.open('ab') as f:
                    f.write(b'\n')
                self.host.ingest('Inference', dict(model_status=None, **probe.sample(False)), 5)
                row, = self.ep.view(5, True)['history']
                self.assertEqual((row['input'], row['cached'], row['new'], row['output']), (262144, 262140, 4, 128))
                self.assertEqual((row['prefill_rate'], row['decode_rate']), (44.83, 28.01))
                self.assertAlmostEqual(row['server_elapsed'], 4.627429, places=5)
                self.assertEqual(len(self.ep.view(66, True)['history']), 1)    # kept until replaced
                path.write_text(initial.replace("'true'", "'false'"))
                self.assertTrue(probe.follow(path, 'new'))
                self.assertIsNone(probe.sample(True)['kv_pool'])
            finally:
                probe.close()

    def test_embedding_requests_from_a_service_journal(self):
        # embedder (llama-server b12977 --embedding under systemd) logs only start and release of each input.
        journal = [b'0.03.273.859 I slot launch_slot_: id  1 | task 3 | processing task, is_child = 0\n',
                   b'0.03.273.865 I slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = 0\n',
                   b'1160.26.940.079 I slot launch_slot_: id  1 | task 23270 | processing task, is_child = 0\n',
                   b'1160.27.420.684 I slot      release: id  1 | task 23270 | stop processing: n_tokens = 6, truncated = 0\n']
        probe = host_probe.EngineLog(18210)
        probe._read_journal(type('Process', (), {'stdout': iter(journal)})())
        self.assertEqual(len(probe.journal_lines), 3)               # the slot selection line is not a request fact
        lines = probe.journal_lines[1:]
        self.host.ingest('Inference', dict(self.sample, log_id='journal:1', log_lines=lines, embedding=True), 10)
        row, = self.ep.view(10, True)['history']
        self.assertEqual((row['status'], row['input'], row['cached'], row['new'], row['output']), ('embed', 6, 0, 6, 0))
        self.assertAlmostEqual(row['server_elapsed'], 0.480605, places=5)
        text = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(10), 160, 60)))
        line = next(l for l in text.splitlines() if '0/1 busy' in l)          # one fixed line for an embedder
        self.assertIn('481 ms   6 tokens', line)
        # Without the --embedding flag the same lines stay an ordinary request without invented counts.
        self.host.ingest('Inference', dict(self.sample, log_id='journal:2', log_lines=lines, embedding=False), 20)
        row = next(r for r in self.ep.source.history if r['task'] == 23270)
        self.assertNotEqual(row['status'], 'embed')
        self.assertIsNone(row['input'])

    def test_host_trends_sample_once_per_second_and_keep_ram_low(self):
        trends = infra.HostTrends(length=3)
        def host(util, ram, slots):
            return dict(name='h', hardware=dict(gpus=[dict(util=util)], ram_available=ram),
                        endpoints=[dict(slots=slots)])
        busy = [dict(id=0, observed=True, activity='decode', decode_rate=40.0),
                dict(id=1, observed=True, activity='decode', decode_rate=30.0),
                dict(id=2, observed=True, activity='prefill', prefill_rate=800.0),
                dict(id=3, observed=False, activity='idle', decode_rate=99.0)]
        hosts = [host(50, 9, busy)]
        trends.annotate(hosts, 10)
        self.assertEqual((hosts[0]['trend']['decode'], hosts[0]['trend']['prefill']), ([70.0], [800.0]))
        trends.annotate([host(60, 5, busy)], 10.5)                 # same second: no new sample, but a new low
        hosts = [host(70, 7, None)]                                # no slot data: a gap, not zero
        trends.annotate(hosts, 11)
        trend = hosts[0]['trend']
        self.assertEqual((trend['util'], trend['decode'], trend['ram_low']), ([50, 70], [70.0, None], (5, 10.5)))
        for t in (12, 13):
            trends.annotate([host(80, 8, [dict(id=0, observed=False, activity='idle')])], t)   # idle: zero
        self.assertEqual(trends.series['h']['util'], collections.deque([70, 80, 80], maxlen=3))
        self.assertEqual(trends.series['h']['decode'][-1], 0.0)
        trends.clear()
        self.assertEqual((trends.series, trends.lows), ({}, {}))

    def test_overview_shows_slot_budget_reserve_trend_and_tiny_prefill(self):
        ram = 3.5 * 2**30
        hw = dict(ram_total=60 * 2**30, ram_available=int(ram), cpu=5.0,
                  gpus=[dict(name='AMD Radeon 8060S Graphics', util=90, temp=61, watts=80.0,
                             gtt_used=20 * 2**30, gtt_total=56 * 2**30, vram_used=2 * 2**30, vram_total=2 * 2**30)])
        slot = dict(id=0, id_task=7, is_processing=True, n_ctx=32768, n_prompt_tokens=8192,
                    n_prompt_tokens_processed=100, n_prompt_tokens_cache=0, next_token=[{'n_decoded': 4}])
        for t in range(4):
            self.host.ingest(None, hw, t)
            self.host.ingest('Inference', dict(self.sample, slots=[slot]), t)
            self.monitor.snapshot(t)
        self.ep.recent = [dict(slot=0, task=5, end=3, source='metrics', status='done', input=102, cached=0, new=102,
                               output=60, output_exact=True, prefill_rate=314.8, prefill_exact=True, decode_rate=70.0),
                          dict(slot=0, task=4, end=2, source='metrics', status='done', input=20000, cached=16000,
                               new=4000, output=60, output_exact=True, prefill_rate=850.0, prefill_exact=True)]
        frame = '\n'.join(deck.render(self.monitor.snapshot(3), 130, 45))
        plain = deck.ANSI.sub('', frame)
        self.assertIn("context / 32'768", plain)                    # the slot limit once, in the table header
        self.assertRegex(plain, r"#0 +decode +\S+ +8'192 +25\.0%")
        self.assertIn(deck.YELLOW + '3.5', frame)                    # below the 4 GiB reserve
        self.assertIn('min 3.5', plain)
        self.assertIn('Radeon 8060S', plain)
        self.assertNotIn('AMD Radeon', plain)                         # the identifying part of the name
        header = next(i for i, line in enumerate(plain.splitlines()) if line.split()[:3] == ['now', 'last', '16'])
        self.assertTrue(plain.splitlines()[header + 1].lstrip().startswith('GPU '))   # the graphs below their header
        rows = {line.split()[1]: line for line in plain.splitlines() if done_row(line)}
        self.assertIn('(314.8)', rows['5'])
        self.assertIn('850.0', rows['4'])
        self.assertNotIn('(850.0)', rows['4'])
        self.assertIn(' 0.0% C', rows['5'])
        self.assertIn('80.0% M', rows['4'])

    def test_overview_power_from_nvml_and_layout(self):
        host = dict(name='LOCAL', platform='Windows', state='', age=0.5, unified_memory=False, endpoints=[],
                    hardware=dict(ram_total=32 * 2**30, ram_available=1 * 2**30,
                                  gpus=[dict(name='NVIDIA test GPU', util=9, temperature=50, power=47.8,
                                             vram_used=7 * 2**30, vram_total=8 * 2**30)]))
        snap = dict(now=100.0, wall_offset=0.0, hosts=[host])
        for width in (80, 100, 120, 160):
            lines = deck.infrastructure_frame(snap, width, 20, {})
            self.assertEqual([deck.visible(line) for line in lines], [width] * 20)
        frame = '\n'.join(deck.infrastructure_frame(snap, 120, 20, {}))
        self.assertIn('47.8 W   test', deck.ANSI.sub('', frame))       # watts and the identifying name, no filler
        self.assertIn(deck.RED + '1.0', frame)                       # below the 2 GiB alarm level

    def test_storage_sampler_rates_stalls_and_slow_readings(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, sysfs = Path(tmp, 'proc'), Path(tmp, 'sys')
            (sysfs / 'block' / 'nvme0n1' / 'device').mkdir(parents=True)
            (sysfs / 'block' / 'loop0').mkdir()                          # no device link: not a physical disk
            group = sysfs / 'fs' / 'cgroup' / 'user.slice' / 'libpod-1.scope' / 'container'
            group.mkdir(parents=True)
            (proc / 'pressure').mkdir(parents=True)
            (proc / '4242').mkdir()
            (proc / '4242' / 'cgroup').write_text('0::/user.slice/libpod-1.scope/container\n')
            chip = sysfs / 'class' / 'hwmon' / 'hwmon2'
            chip.mkdir(parents=True)
            (chip / 'name').write_text('nvme\n')
            (chip / 'temp1_input').write_text('55850\n')

            def write(reads, rsec, rms, writes, wsec, wms, weighted, host, engine):
                (proc / 'diskstats').write_text(
                    f' 259 0 nvme0n1 {reads} 0 {rsec} {rms} {writes} 0 {wsec} {wms} 0 1 {weighted} 0 0 0 0\n'
                    f' 259 1 nvme0n1p1 999 0 999 999 999 0 999 999 0 1 999 0 0 0 0\n'     # a partition: not summed
                    f'   7 0 loop0 5000 0 5000 5000 0 0 0 0 0 1 5000 0 0 0 0\n'
                    f' 252 0 dm-0 999 0 999 999 999 0 999 999 0 1 999 0 0 0 0\n')
                (proc / 'pressure' / 'io').write_text(f'some avg10=0.00 avg60=0.00 avg300=0.00 total={host}\n'
                                                      f'full avg10=0.00 avg60=0.00 avg300=0.00 total={host}\n')
                (group / 'io.pressure').write_text(f'some avg10=0.00 avg60=0.00 avg300=0.00 total={engine}\n'
                                                   f'full avg10=0.00 avg60=0.00 avg300=0.00 total={engine}\n')

            fs = type('fs', (), dict(f_blocks=100, f_bfree=40, f_bavail=30, f_frsize=4096))
            sampler = host_probe.StorageSampler(proc, sysfs, statvfs=lambda path: fs)
            self.assertEqual(sampler.disks, ['nvme0n1'])
            write(1000, 8000, 500, 100, 20000, 300, 4000, 10_000_000, 2_000_000)
            first = sampler.sample(100.0, 4242, 'gufo')
            self.assertNotIn('read_iops', first)                         # one reading gives no rate
            self.assertEqual((first['temp'], first['engine'], first['devices']), (55.85, 'gufo', ['nvme0n1']))
            self.assertAlmostEqual(first['fs_used'], 60 / 90)            # as df counts it: used / (used + available)
            write(1100, 8400, 650, 110, 20800, 320, 6000, 10_400_000, 2_396_000)
            second = sampler.sample(102.0, 4242, 'gufo')
            self.assertEqual((second['read_iops'], second['write_iops']), (50.0, 5.0))
            self.assertEqual((second['read_bps'], second['write_bps']), (400 * 512 / 2, 800 * 512 / 2))
            self.assertEqual((second['read_ms'], second['write_ms']), (1.5, 2.0))
            self.assertEqual(second['queue'], 1.0)                       # 2000 weighted ms in 2000 ms
            self.assertAlmostEqual(second['host_stall'], 20.0)
            self.assertAlmostEqual(second['engine_stall'], 19.8)
            write(1100, 8400, 650, 110, 20800, 320, 6000, 10_400_000, 2_396_000)
            idle = sampler.sample(103.0, 4242, 'gufo')
            self.assertEqual((idle['read_iops'], idle['read_ms'], idle['engine_stall']), (0.0, None, 0.0))
            write(10, 80, 5, 1, 8, 3, 60, 10_500_000, 2_400_000)        # counters went back: no rates
            self.assertNotIn('read_iops', sampler.sample(104.0, 4242, 'gufo'))
            write(20, 160, 10, 2, 16, 6, 120, 10_600_000, 2_500_000)
            other = sampler.sample(105.0, 5151, 'gufo')                  # another process: no engine stall this tick
            self.assertEqual((other['engine'], other.get('engine_stall')), (None, None))
            self.assertAlmostEqual(other['host_stall'], 10.0)

    def test_overview_grid_shares_one_time_axis_and_keeps_its_rows(self):
        hw = dict(ram_total=60 * 2**30, ram_available=20 * 2**30, cpu=40.0,
                  gpus=[dict(name='AMD Radeon 8060S Graphics', util=50, temp=61, watts=80.0,
                             gtt_used=20 * 2**30, gtt_total=56 * 2**30, vram_used=2 * 2**30, vram_total=2 * 2**30)])
        storage = dict(devices=['nvme0n1'], engine='gufo', interval=1.0, read_bps=82.4 * 2**20, write_bps=12.3 * 2**20,
                       read_iops=17914.0, write_iops=842.0, read_ms=1.53, write_ms=0.92, queue=27.41,
                       host_stall=18.1, engine_stall=19.82, temp=55.85, fs_used=0.59, fs_free=374 * 2**30)
        for t in range(4):
            self.host.ingest(None, hw, t)                              # the full hardware sample (every 3 s)
            self.host.ingest('!second', dict(cpu=4.0, gpu_util=[86 + t],   # and the probe's one-second readings
                                             storage=dict(storage, engine_stall=[0.5, 1.0, 4.2, 19.82][t])), t)
            self.host.ingest('Inference', self.sample, t)
            self.monitor.snapshot(t)
        snap = self.monitor.snapshot(3)
        host = next(h for h in snap['hosts'] if h['name'] == 'GPUBOX')
        self.assertEqual((host['trend']['io_stall'][-1], host['trend']['util'][-1], host['trend']['cpu'][-1]),
                         (19.82, 89, 4.0))                             # the one-second readings, not the 3-s sample
        for width in (80, 110, 140):
            lines = deck.render(snap, width, 60)
            self.assertEqual([deck.visible(line) for line in lines], [width] * 60)
        plain = deck.ANSI.sub('', '\n'.join(deck.render(snap, 130, 60))).splitlines()
        remote = plain[next(i for i, line in enumerate(plain) if 'GPUBOX' in line):]
        labels = ('GPU', 'CPU', 'decode', 'prefill', 'Gufo I/O', 'NVMe read', 'NVMe write', 'RAM', 'GTT')
        rows = {line[2:13].strip(): line for line in remote if line[2:13].strip() in labels}
        self.assertEqual(list(rows), list(labels))                     # this order, storage right under IO stall
        for label, line in rows.items():
            self.assertTrue(line[23] != ' ' and line[24:26] == '  ', label)   # every value ends in the same column
        self.assertNotIn('disk /', '\n'.join(remote))                 # no capacity row for the file system
        self.assertEqual(rows['GPU'].split()[1], '89%')                # the value now is the graph's newest sample
        self.assertIn('19.8%', rows['Gufo I/O'])
        self.assertIn('Host I/O 18.1%', rows['Gufo I/O'])                # the engine's and the host's stall, each named
        self.assertRegex(rows['RAM'], r'/ 60\.0 GiB   avail 20\.0 GiB   min 20\.0 GiB \d\d:\d\d')   # min with its time
        self.assertEqual(rows['RAM'].split()[1:3], ['40.0', 'GiB'])     # bars show the used share, like GTT
        read, write = rows['NVMe read'], rows['NVMe write']
        self.assertEqual(read.split()[2:4], ['82.4', 'MiB/s'])
        self.assertEqual(write.split()[2:4], ['12.3', 'MiB/s'])
        self.assertIn("17'914 IOPS   await  1.53 ms   QD  27.4    56°C", read)
        self.assertIn('842 IOPS   await  0.92 ms', write)
        self.assertEqual(read.index('IOPS'), write.index('IOPS'))       # operations and await in fixed columns
        graph = slice(26, 42)                                           # the 16-s graph column of every row
        self.assertTrue(read[graph].strip() and write[graph].strip())   # both directions draw their history
        rows_before = len(deck.render(snap, 130, 200))
        stale = self.monitor.snapshot(3 + infra.STALE_SECONDS + 1)       # no sample for a while: same rows, as —
        frame = deck.render(stale, 130, 200)
        self.assertEqual(len(frame), rows_before)
        nvme = next(line for line in frame if deck.ANSI.sub('', line).lstrip().startswith('NVMe read'))
        self.assertTrue(nvme.startswith(deck.GREY))
        self.assertIn('— MiB/s', deck.ANSI.sub('', nvme))
        self.assertIn('— IOPS   await     — ms', deck.ANSI.sub('', nvme))

    def test_a_cancelled_strata_request_reads_cancel(self):
        # 2026-12-14: PolyStrata reports `finish: cancel`; the table showed the catch-all `ended` for it.
        for finish in ('cancel', 'cancelled'):
            row = infra.strata_row(dict(id='cb8eb6cd3b52', time=time.time() - 30, duration_s=20, finish=finish,
                                        prompt_tokens=22942, output_tokens=64), 100.0)
            self.assertEqual((row['status'], deck.result_word(row)), ('cancelled', 'cancel'))
        self.assertEqual(deck.result_word(dict(status='done')), '')

    def test_every_grid_value_keeps_the_graph_in_its_columns(self):
        # 2026-12-14: `134.0 tok/s` was one character wider than the value column and moved the decode graph right.
        rates = [0.0, 5.0, 55.1, 134.0, 999.94, 999.96, 2362.0, 12345.0]
        values = ([f'{deck.rate_text(v)} tok/s' for v in rates] + ['— tok/s', '0.0 MiB/s', '99.9 MiB/s', '100.0 MiB/s',
                  '1234 MiB/s', '13350 MiB/s', '— MiB/s', '100.0%', '— GiB', '123.4 GiB'])
        starts = {deck.ANSI.sub('', deck.grid_text('NVMe write', value, '▁▂▃')).index('▁') for value in values}
        self.assertEqual(starts, {2 + deck.GRID_LABEL + deck.GRID_NOW + 2})
        self.assertEqual(deck.rate_text(999.96), '1000')

    def test_a_host_without_readings_keeps_every_row_in_place(self):
        # Before 2026-12-14 a stale host lost its temperature fields (the slot LEDs reflowed) and its GTT row.
        hw = dict(ram_total=60 * 2**30, ram_available=20 * 2**30, cpu=5.0, cpu_thermal=dict(temp=60),
                  gpus=[dict(name='AMD Radeon 8060S Graphics', util=50, temp=61, watts=80.0,
                             gtt_used=20 * 2**30, gtt_total=56 * 2**30, vram_used=2 * 2**30, vram_total=2 * 2**30)])
        slots = [{'id': i, 'is_processing': False, 'n_ctx': 262144} for i in range(4)]
        for t in range(3):
            self.host.ingest(None, hw, t)
            self.host.ingest('Inference', dict(self.sample, slots=slots), t)
            self.monitor.snapshot(t)
        def places(now):
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(now), 130, 60)]
            remote = lines[next(i for i, line in enumerate(lines) if 'GPUBOX' in line):]
            found = {}
            for index, line in enumerate(remote):
                key = line[:16].strip()
                for label in ('GPU', 'CPU', 'RAM', 'GTT', 'slot  phase', '#0', '#3', 'result'):
                    if key.startswith(label):
                        found.setdefault(label, index)
            return found, sum('°C' in line for line in remote)
        live, live_temperatures = places(2)
        stale, stale_temperatures = places(2 + infra.STALE_SECONDS + 5)
        self.assertEqual(live, stale)
        self.assertEqual(len(live), 8)
        self.assertEqual(live_temperatures, stale_temperatures)          # the temperature fields keep their place

    def test_overview_without_storage_keeps_its_rows(self):
        host = dict(name='LOCAL', platform='Windows', state='', age=0.5, unified_memory=False, endpoints=[],
                    hardware=dict(ram_total=32 * 2**30, ram_available=8 * 2**30,
                                  gpus=[dict(name='NVIDIA test GPU', util=9, temperature=50, power=47.8,
                                             vram_used=7 * 2**30, vram_total=8 * 2**30)]))
        plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(dict(now=1.0, wall_offset=0.0, hosts=[host]),
                                                                       120, 30, {})))
        self.assertNotIn('NVMe', plain)
        self.assertNotIn('IO stall', plain)
        # A stopped server is one status line: no slot or rate rows of dashes under it.
        host['endpoints'] = [dict(name='127.0.0.1:8195', adapter='llama.cpp', engine=None, port=8195, state='offline',
                                  models=None, slots=None, rates={}, history=[], kv_pool=None, age=None, group=None)]
        plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(dict(now=1.0, wall_offset=0.0, hosts=[host]),
                                                                       120, 30, {}))).splitlines()
        title = next(i for i, line in enumerate(plain) if '8195' in line)
        self.assertEqual(plain[title].split(), ['llama.cpp', ':8195', 'offline'])
        self.assertEqual(plain[title + 1].strip(), '')

    def test_amdgpu_name_from_libdrm_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp, 'device')
            dev.mkdir()
            (dev / 'device').write_text('0x1586\n')
            (dev / 'revision').write_text('0xc1\n')
            table = Path(tmp, 'amdgpu.ids')
            table.write_text('# comment\n1.0.0\n1586,\tC2,\tAMD Radeon 8050S Graphics\n'
                             '1586,\tC1,\tAMD Radeon 8060S Graphics\n')
            self.assertEqual(host_probe.amdgpu_name(dev, table), 'AMD Radeon 8060S Graphics')
            other = Path(tmp, 'other')
            other.mkdir()
            self.assertIsNone(host_probe.amdgpu_name(other, table))

    def test_real_http_auth_and_model_only_capability(self):
        requests = []
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append(self.path)
                code, reply = 404, {}
                if self.path == '/health':
                    code, reply = 200, {'status': 'ok'}
                if self.path == '/v1/models':
                    code = 200 if self.headers.get('Authorization') == 'Bearer valid' else 401
                    reply = {'data': [{'id': 'model-A'}]} if code == 200 else {}
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

        with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as httpd, tempfile.TemporaryDirectory() as tmp:
            worker = threading.Thread(target=httpd.serve_forever, daemon=True)
            worker.start()
            try:
                key = Path(tmp, 'token')
                config = dict(self.ep.config, port=httpd.server_port, key_file=str(key))
                key.write_text('wrong')
                data = host_probe.poll_endpoint(config)
                self.assertEqual(infra.endpoint_status(data, 'llama.cpp'), 'health OK · access denied (models)')
                self.assertEqual(requests, ['/v1/models', '/health'])
                key.write_text('valid')
                config['adapter'] = 'openai'
                data = host_probe.poll_endpoint(config)
                self.assertEqual(data['models'], ['model-A'])
                self.assertNotIn('slots', data)
                self.assertEqual(requests[-1], '/v1/models')
            finally:
                httpd.shutdown()
                worker.join(2)


class InferenceListenersTests(unittest.TestCase):
    """host_probe.inference_listeners. scan_listeners (host_probe.py:559) hands it the
    raw output of listening(), i.e. `ss -Hltnp`, whose columns the lines below imitate."""

    @staticmethod
    def ss_line(local, peer, process, pid):
        return f'LISTEN 0 512 {local} {peer} users:(("{process}",pid={pid},fd=4))'

    def test_ipv4_listener_on_configured_port_is_left_out(self):
        # 127.0.0.1 needs no mapping and passes the loopback filter (host_probe.py:520-521),
        # but 18194 is in configured_ports, so `port not in configured_ports` (host_probe.py:544)
        # drops it before any entry is built; with no entry the IPv4 preference pass
        # (host_probe.py:549-551) has nothing to remove and the empty dict of
        # host_probe.py:542 is what the function returns (host_probe.py:552).
        listing = self.ss_line('127.0.0.1:18194', '0.0.0.0:*', 'llama-server', 91)
        self.assertEqual(host_probe.inference_listeners(listing, {18194}), {})

    def test_ipv6_listener_keeps_the_port_after_the_brackets(self):
        # rpartition(':') (host_probe.py:518) reads the port from the position after the
        # last colon — outside the brackets of `[::1]:18196`, the spot 4b51f58 corrected;
        # strip('[]') and the wildcard map then yield '::1', which passes the loopback
        # filter (host_probe.py:519-521). The port must arrive as int 18196 (host_probe.py:526),
        # gufo is a known engine (host_probe.py:540-541), and the entry from
        # host_probe.py:547 carries port/address as parsed, the label 'gufo'
        # (host_probe.py:546, adapter 'gufo') and no key_file.
        listing = self.ss_line('[::1]:18196', '[::]:*', 'gufo', 42)
        targets = host_probe.inference_listeners(listing, {18194})
        key, = targets
        self.assertEqual(key, (18196, '::1', 'gufo', 42))
        self.assertEqual(targets[key], dict(port=18196, address='::1', name='gufo :18196', adapter='gufo'))

    def test_unconfigured_port_is_listed_with_mapped_loopback(self):
        # 0.0.0.0 maps to 127.0.0.1 (host_probe.py:520) and passes the filter
        # (host_probe.py:521-522); 1234 is not in configured_ports and llama-server is a
        # known engine (host_probe.py:544), so the entry from host_probe.py:547 gets the
        # mapped address and a name with the process as label — the adapter 'llama.cpp'
        # is not 'gufo', so the label stays the process name (host_probe.py:546).
        listing = self.ss_line('0.0.0.0:1234', '0.0.0.0:*', 'llama-server', 77)
        targets = host_probe.inference_listeners(listing, {18194})
        key, = targets
        self.assertEqual(key, (1234, '127.0.0.1', 'llama-server', 77))
        self.assertEqual(targets[key], dict(port=1234, address='127.0.0.1',
                                            name='llama-server :1234', adapter='llama.cpp'))

    def test_empty_listing_yields_no_target(self):
        # An empty listing has no line that could supply the six `ss -Hltnp` fields
        # (host_probe.py:515-517), so loopback_listeners yields nothing and the
        # inference_listeners loop (host_probe.py:543) never runs — the dict stays as
        # built at host_probe.py:542 and is returned unchanged (host_probe.py:552).
        self.assertEqual(host_probe.inference_listeners('', {18194}), {})


class ProfileGroupTests(unittest.TestCase):
    """GPUBOX on 2026-12-06: Gufo (coder) and Strata (bulk, bulk1) replace each other through the switcher."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        inventory = Path(folder.name) / 'infrastructure.json'
        inventory.write_text(json.dumps(dict(local='LAPTOP', hosts=[dict(
            name='GPUBOX', ssh='gpubox', unified_memory=True, discover_engine_logs=True,
            profile_lock='~/.local/state/switcher/lock', profile_log='~/.local/state/switcher/switch.log',
            led_ports=[18194, 18300],
            endpoints=[dict(name='Inference', adapter='llama.cpp', port=18194, group='inference',
                            profiles=dict(coder='gufo-coder.service')),
                       dict(name='Bulk-S', adapter='llama.cpp', port=18300, group='inference',
                            profiles=dict(bulk='strata-bulk-2v.service', bulk1='strata-bulk.service')),
                       dict(name='Embeddings', adapter='llama.cpp', port=18210, engine_log=True)])])),
            encoding='utf-8')
        self.options = deck.parse_options(['--infrastructure', str(inventory), '--no-ollama', '--llamacpp-url', 'http://localhost:18194'])
        self.monitor = deck.Monitor(self.options)
        self.host = self.monitor.hosts[0]
        self.host.ingest(None, dict(gpus=[dict(temp=64)], cpu_thermal=dict(temp=65), ram_available=13e9, ram_total=59e9), 1)

    def sample(self, slots, n_ctx):
        return dict(model_status=200, models=['coder-35b-a3b-q4km'], health_status=200, health='ok', slots_status=200,
                    slots=[{'id': i, 'is_processing': False, 'n_ctx': n_ctx} for i in range(slots)])

    def units(self, now, coder='active', bulk='inactive', switching=False, target='coder'):
        self.host.ingest('!profiles', dict(units={'gufo-coder.service': coder, 'strata-bulk-2v.service': bulk,
                                                  'strata-bulk.service': 'inactive'},
                                           switching=switching, target=target, since='2026-12-06 00:15:19'), now)

    def screen(self, now):
        return [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(now), 123, 80)]

    def test_chosen_profile_has_the_leds_and_profiles_at_rest_are_not_named(self):
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.host.ingest('Bulk-S', dict(model_status=None), 1)
        views = {v['name']: v for v in self.host.view(2)['endpoints']}
        self.assertEqual((views['Inference']['profile'], views['Inference']['standby']), ('coder', False))
        self.assertTrue(views['Bulk-S']['standby'])
        self.assertEqual(views['Inference']['alternatives'], [])
        lines = self.screen(2)
        self.assertTrue(any(line.startswith('  llama.cpp :18194   ready') for line in lines))
        self.assertFalse(any('standby' in line or 'Bulk-S' in line or ':18300' in line for line in lines))
        self.assertEqual(led_fields(lines), 4)
        self.units(5, bulk='failed')                                  # a failed start of the other profile is named
        lines = [line.rstrip() for line in self.screen(6)]
        self.assertIn('    profile  Bulk-S :18300 (bulk failed)', lines)

    def test_switch_keeps_the_place_and_says_where_it_goes_then_bulk_has_two_leds(self):
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.units(3, coder='deactivating', switching=True, target='bulk')
        self.host.ingest('Inference', dict(model_status=None), 3)
        self.host.ingest('Bulk-S', dict(model_status=None), 3)
        lines = self.screen(4)
        self.assertTrue(any('llama.cpp :18194   switching to bulk' in line for line in lines))
        self.assertEqual(led_fields(lines), 4)                        # height kept during the switch
        self.units(40, coder='inactive', bulk='active', switching=False, target='bulk')
        self.host.ingest('Bulk-S', self.sample(2, 131072), 40)
        lines = self.screen(41)
        self.assertTrue(any(line.startswith('  llama.cpp :18300   ready') for line in lines))
        self.assertFalse(any('Inference :18194' in line or 'Inference · coder' in line for line in lines))
        self.assertEqual(led_fields(lines), 2)                        # bulk's two slots, no port: one endpoint

    def test_chosen_but_unreachable_stays_shown_with_its_profile(self):
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.units(30)
        self.host.ingest('Inference', dict(model_status=None), 30)
        self.host.ingest('Bulk-S', dict(model_status=None), 30)
        lines = self.screen(31)
        self.assertTrue(any(line.startswith('  llama.cpp :18194   API unreachable') for line in lines))
        self.assertFalse(any('Bulk-S' in line for line in lines))

    def test_embeddings_without_detail_rows_and_ended_test_servers_leave(self):
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.host.ingest('Embeddings', dict(self.sample(2, 4096), models=['qwen3-embedding'], embedding=True,
                                            log_id='153636'), 1)
        key = (18197, '127.0.0.1', 'llama-server', 721)
        listener = dict(port=18197, address='127.0.0.1', name='llama-server :18197', adapter='llama.cpp')
        self.host.ingest('!discovery', {'available': True, 'listeners': [(key, listener)]}, 1)
        self.host.ingest(list(key), dict(self.sample(1, 16384), models=['bolt-e2b']), 1)
        self.host.endpoints[key].journal = [dict(slot=0, task=i, end=-10 + i, source='log', status='done') for i in range(5)]
        self.host.ingest('!discovery', {'available': True, 'listeners': []}, 5)
        lines = self.screen(6)
        self.assertTrue(any(line.startswith('  Embeddings   llama.cpp   ready   0/2 busy   qwen3-embedding')
                            for line in lines))
        start = next(i for i, line in enumerate(lines) if line.startswith('  Embeddings'))
        self.assertFalse(any(line.startswith('        prompt') for line in lines[start:start + 6]))
        self.assertFalse(any(':18197' in line or line.startswith('  ended') for line in lines))

    def test_no_profile_running_is_not_shown_unless_a_start_failed_and_a_test_server_gets_its_led(self):
        # 2026-12-06 11:11: gufo-coder stopped by hand, the Q4/Q8 A/B test runs a one-slot Gufo on :18196.
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.units(20, coder='inactive')
        self.host.ingest('Inference', dict(model_status=None), 20)
        self.host.ingest('Bulk-S', dict(model_status=None), 20)
        key = (18196, '127.0.0.1', '.gufo-wrapped', 782291)
        self.host.ingest('!discovery', {'available': True, 'listeners': [
            (key, dict(port=18196, address='127.0.0.1', name='gufo :18196', adapter='gufo'))]}, 20)
        self.host.ingest(list(key), dict(self.sample(1, 262144), models=['coder-ab-q4']), 20)
        lines = self.screen(21)
        self.assertFalse(any('no profile running' in line or 'Inference' in line or 'Bulk-S' in line for line in lines))
        self.assertFalse(any('API unreachable' in line or line.startswith('    #') and 'offline' in line for line in lines))
        self.assertTrue(any(line.startswith('  Gufo :18196') for line in lines))
        self.assertFalse(any('No inference endpoint observed' in line for line in lines[6:]))
        self.assertEqual(led_fields(lines), 1)                        # the test server's one slot
        self.units(30, coder='failed')
        lines = [line.rstrip() for line in self.screen(31)]
        self.assertIn('  Inference  no profile running   Inference :18194 (coder failed)', lines)
        self.assertEqual(led_fields(lines), 1)                        # only the test server's slot has an LED
        self.units(40, coder='activating', switching=True)          # a profile switch coder: the old place returns
        lines = self.screen(41)
        self.assertTrue(any('llama.cpp :18194   switching to coder' in line for line in lines))
        # Two endpoints with LEDs on the host (the test server still runs): the captions name their ports.
        self.assertEqual(sum(line.count(':18194 #') for line in lines), 4)

    def test_probe_reads_unit_states_and_the_last_switch_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'switch.log').write_text('2026-12-06 00:15:19 switch coder (active: bulk)\n'
                                               '2026-12-06 00:15:53 coder healthy after 28s\n')
            Path(tmp, 'lock').touch()
            result = type('R', (), {'stdout': 'active\ninactive\n'})
            with patch.object(host_probe.subprocess, 'run', return_value=result) as run:
                state = host_probe.profile_state(['a.service', 'b.service'], str(Path(tmp, 'lock')),
                                                 str(Path(tmp, 'switch.log')))
            self.assertEqual(run.call_args[0][0], ['systemctl', '--user', 'is-active', 'a.service', 'b.service'])
            self.assertEqual(state['units'], {'a.service': 'active', 'b.service': 'inactive'})
            self.assertEqual((state['target'], state['since']), ('coder', '2026-12-06 00:15:19'))

    def test_profiles_without_systemd_or_switcher(self):
        # No profile switcher configured: nothing is read but the units, and nothing at all without units.
        with patch.object(host_probe.subprocess, 'run') as run:
            self.assertEqual(host_probe.profile_state([]), dict(units={}, switching=None, target=None, since=None))
        run.assert_not_called()
        # A host without systemctl (or a missing lock file and log) reports no unit states and no switch.
        with patch.object(host_probe.subprocess, 'run', side_effect=FileNotFoundError('systemctl')):
            state = host_probe.profile_state(['a.service'], '/nonexistent/lock', '/nonexistent/switch.log')
        self.assertEqual(state, dict(units={}, switching=None, target=None, since=None))
        # Unknown unit states leave a group as configured: the endpoint that answers is shown with its slots.
        self.units(1, coder=None, bulk=None)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.host.ingest('Bulk-S', dict(model_status=None), 1)
        lines = self.screen(2)
        self.assertTrue(any(line.startswith('  llama.cpp :18194   ready') for line in lines))
        self.assertEqual(led_fields(lines), 4)


class LocalProbeTests(unittest.TestCase):
    """On Linux this computer is read by the probe, started here without SSH (parse_options as main calls it)."""

    SAVED = dict(local='BOX', hosts=[dict(name='GPUBOX', ssh='gpubox', endpoints=[])])

    def checkout(self, inventory=None):
        """A folder that looks like a clone: the probe beside inferdeck.py, an inventory only when given."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        Path(folder.name, 'host_probe.py').write_text('', encoding='utf-8')
        if inventory is not None:
            Path(folder.name, 'infrastructure.json').write_text(json.dumps(inventory), encoding='utf-8')
        return patch.object(deck, '__file__', str(Path(folder.name, 'inferdeck.py')))

    def host(self, **config):
        return infra.RemoteHost(dict(endpoints=[], **config), deck.LlamaCppSource, deck.parse_prometheus, discover=False)

    def test_linux_start_opens_the_overview_for_this_computer_without_inventory(self):
        with self.checkout(), patch.object(deck, 'LINUX', True):
            options = deck.parse_options([], saved_inventory=True)
        self.assertTrue(options.local_probe)
        self.assertEqual(options.inventory['hosts'], [])
        monitor = deck.Monitor(options)
        self.assertEqual([(h.local, h.config['name']) for h in monitor.hosts], [(True, monitor.host_name)])
        snap = monitor.snapshot(1)
        self.assertTrue(snap['overview_default'])
        self.assertEqual([h['name'] for h in snap['hosts']], [monitor.host_name])      # no direct block beside it

    def test_local_switch_and_once_leave_the_ssh_hosts_out_and_this_computer_appears_once(self):
        with self.checkout(self.SAVED), patch.object(deck, 'LINUX', True):
            plain = deck.parse_options([], saved_inventory=True)
            local = deck.parse_options(['--local'], saved_inventory=True)
            once = deck.parse_options(['--once'], saved_inventory=True)
            demo = deck.parse_options(['--demo'], saved_inventory=True)
        self.assertEqual([h['name'] for h in plain.inventory['hosts']], ['GPUBOX'])
        self.assertEqual((local.local_probe, local.inventory['hosts']), (True, []))
        self.assertEqual((once.local_probe, once.inventory['hosts']), (True, []))
        self.assertEqual((demo.local_probe, demo.inventory), (False, None))
        monitor = deck.Monitor(plain)
        self.assertEqual([h.local for h in monitor.hosts], [True, False])
        self.assertEqual([h['name'] for h in monitor.snapshot(1)['hosts']], ['BOX', 'GPUBOX'])
        self.assertEqual([h.local for h in deck.Monitor(local).hosts], [True])

    def test_other_platforms_and_library_use_keep_the_direct_view(self):
        with self.checkout(self.SAVED), patch.object(deck, 'LINUX', False):
            self.assertFalse(deck.parse_options([], saved_inventory=True).local_probe)
            self.assertIsNone(deck.parse_options(['--local'], saved_inventory=True).inventory)
        with patch.object(deck, 'LINUX', True):
            options = deck.parse_options([])                   # not from main: no probe is started
        self.assertFalse(options.local_probe)
        monitor = deck.Monitor(options)
        self.assertFalse(any(h.local for h in monitor.hosts))
        self.assertEqual(monitor.snapshot(1)['hosts'][0]['name'], monitor.host_name)     # the direct block

    def test_local_probe_command_has_no_ssh_and_the_same_probe_arguments(self):
        local = self.host(name='BOX', local=True).command('CONFIG')
        remote = self.host(name='GPUBOX', ssh='gpubox').command('CONFIG')
        self.assertEqual(local, [sys.executable, '-I', '-B', '-u', '-', 'CONFIG'])
        self.assertEqual((remote[0], remote[-7:]), ('ssh', ['gpubox', 'python3', '-I', '-B', '-u', '-', 'CONFIG']))

    def test_local_probe_reads_as_this_computer_not_as_a_connection(self):
        host = self.host(name='BOX', local=True)
        self.assertEqual(host.view(0)['state'], 'starting')
        host.ingest(None, dict(ram_total=1, ram_available=1), 1)
        view = host.view(1)
        self.assertEqual((view['state'], view['platform'], view['hardware']['ram_total']), ('', 'Linux', 1))
        remote = self.host(name='GPUBOX', ssh='gpubox')
        remote.ingest(None, dict(ram_total=1), 1)
        self.assertEqual(remote.view(1)['state'], 'SSH connected')

    @unittest.skipUnless(Path('/proc/self/stat').exists(), 'needs /proc')
    def test_ending_a_local_probe_ends_the_followers_it_started(self):
        # A stand-in for the probe with one follower, as the real one keeps `podman logs -f` and `journalctl -f`.
        code = "import subprocess, time; subprocess.Popen(['sleep', '60']); print('up', flush=True); time.sleep(60)"
        probe = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE)
        self.addCleanup(probe.stdout.close)
        self.addCleanup(probe.kill)
        probe.stdout.readline()
        followers = infra.descendants(probe.pid)
        self.assertEqual(len(followers), 1)
        infra.end_probe(probe, local=True)
        probe.wait(5)
        deadline = time.time()+5
        while time.time() < deadline and Path('/proc', str(followers[0])).exists():
            time.sleep(0.05)
        self.assertFalse(Path('/proc', str(followers[0])).exists())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'the probe reads Linux interfaces')
    def test_local_probe_delivers_hardware_without_ssh_and_stops_on_close(self):
        host = self.host(name='BOX', local=True)
        stop = threading.Event()
        thread = threading.Thread(target=host.run, args=(stop,), daemon=True)
        thread.start()
        try:
            deadline = time.time()+10
            while time.time() < deadline and not host.view(time.monotonic())['hardware']:
                time.sleep(0.1)
            view = host.view(time.monotonic())
            self.assertIn('ram_total', view['hardware'])
            self.assertEqual(view['state'], '')
        finally:
            stop.set()
            host.close()
            thread.join(5)
        self.assertFalse(thread.is_alive())


class ClientReachTests(unittest.TestCase):
    """An endpoint's client URL is checked from the computer InferDeck runs on, apart from the probe on the host."""

    def serve(self, status):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get('Authorization')))
                self.send_response(status)
                self.send_header('Content-Length', '0')
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f'http://127.0.0.1:{server.server_address[1]}', seen

    def inventory(self, url):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name, 'infrastructure.json')
        path.write_text(json.dumps(dict(local='LAPTOP', hosts=[dict(name='GPUBOX', ssh='gpubox', endpoints=[
            dict(name='Inference', adapter='gufo', port=8080, client_url=url)])])), encoding='utf-8')
        return infra.inventory(path)

    def test_the_inventory_takes_an_http_url_with_a_host_and_nothing_else(self):
        for url in ('http://127.0.0.1:18194', 'https://box.example/api', 'http://[::1]:8080/v1/chat/completions'):
            self.assertEqual(self.inventory(url)['hosts'][0]['endpoints'][0]['client_url'], url)
        for url in ('ftp://box/x', 'http://', 'http://user:secret@box/', 'http://box:port/', 'http://box/a b', 18194):
            with self.assertRaises(ValueError, msg=url):
                self.inventory(url)

    def test_the_check_asks_a_light_route_on_the_clients_base_url(self):
        self.assertEqual(infra.client_check_url('http://127.0.0.1:18194/v1/chat/completions', 'gufo'),
                         'http://127.0.0.1:18194/health')
        self.assertEqual(infra.client_check_url('https://box/api', 'openai'), 'https://box/api/v1/models')
        self.assertEqual(infra.client_check_url('https://box/api/v1', 'llama.cpp'), 'https://box/api/health')
        self.assertEqual(infra.client_target('https://box/api'), 'box:443')
        self.assertEqual(infra.client_target('http://[::1]:8080/'), '[::1]:8080')

    def test_an_answer_counts_as_reached_and_no_key_is_sent(self):
        url, seen = self.serve(200)
        result = infra.check_client(url + '/v1/chat/completions', 'gufo')
        self.assertEqual((result['ok'], result['code'], result['text']), (True, 200, None))
        self.assertEqual(seen, [('/health', None)])
        url, _ = self.serve(401)
        self.assertEqual(infra.check_client(url, 'openai')['code'], 401)
        self.assertTrue(infra.check_client(url, 'openai')['ok'])
        url, _ = self.serve(502)                         # a proxy that answers while what is behind it does not
        self.assertEqual((infra.check_client(url, 'gufo')['ok'], infra.check_client(url, 'gufo')['code']), (False, 502))

    def test_a_port_where_nothing_listens_reads_connection_refused(self):
        import socket
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        result = infra.check_client(f'http://127.0.0.1:{port}', 'gufo')
        self.assertEqual((result['ok'], result['code'], result['text']), (False, None, 'connection refused'))

    def test_the_probe_on_the_host_is_not_told_the_client_url(self):
        config = self.inventory('http://127.0.0.1:18194')['hosts'][0]
        host = infra.RemoteHost(config, deck.LlamaCppSource, deck.parse_prometheus, origin='LAPTOP')
        self.assertNotIn('client_url', json.dumps(host.probe_options()))
        self.assertEqual(config['endpoints'][0]['client_url'], 'http://127.0.0.1:18194')

    def test_the_view_says_from_where_and_what_was_observed(self):
        config = self.inventory('http://127.0.0.1:18194/v1/chat/completions')['hosts'][0]
        host = infra.RemoteHost(config, deck.LlamaCppSource, deck.parse_prometheus, origin='LAPTOP')
        client = host.view(0)['endpoints'][0]['client']
        self.assertEqual((client['origin'], client['target'], client['ok']), ('LAPTOP', '127.0.0.1:18194', None))
        self.assertIn('LAPTOP → 127.0.0.1:18194   checking', deck.ANSI.sub('', deck.client_text(client, 15)))
        stop = threading.Event()
        calls = []

        def refused(url, adapter):
            calls.append((url, adapter))
            stop.set()
            return dict(ok=False, code=None, ms=None, text='connection refused')

        host.watch_clients(stop, check=refused)
        self.assertEqual(calls, [('http://127.0.0.1:18194/v1/chat/completions', 'gufo')])
        now = host.clients['Inference']['at']
        client = host.view(now)['endpoints'][0]['client']
        self.assertEqual(deck.ANSI.sub('', deck.client_text(client, 15)),
                         'LAPTOP → 127.0.0.1:18194   connection refused')
        stale = deck.ANSI.sub('', deck.client_text(dict(client, age=40), 15))
        self.assertTrue(stale.endswith('connection refused   checked 40 s ago'), stale)
        reached = deck.ANSI.sub('', deck.client_text(dict(client, ok=True, code=401, ms=3, text=None), 15))
        self.assertEqual(reached, 'LAPTOP → 127.0.0.1:18194   HTTP 401   3 ms   no key sent')

    def test_the_overview_shows_the_client_line_under_its_endpoint(self):
        config = self.inventory('http://127.0.0.1:18194')['hosts'][0]
        host = infra.RemoteHost(config, deck.LlamaCppSource, deck.parse_prometheus, origin='LAPTOP')
        host.clients['Inference'] = dict(ok=False, code=None, ms=None, text='connection refused', at=0)
        host.ingest(None, dict(ram_total=1), 0)
        snap = dict(now=1.0, wall_offset=0.0, hosts=[host.view(1)])
        lines = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 30, {}))).splitlines()
        rule = next(l for l in lines if 'GPUBOX' in l)
        self.assertIn('SSH connected', rule)
        title = next(l for l in lines if ':18194   ' in l)
        self.assertIn('LAPTOP → 127.0.0.1:18194   connection refused', title)    # in the endpoint's status line
        no_client = infra.RemoteHost(dict(config, endpoints=[dict(config['endpoints'][0], client_url=None)]),
                                     deck.LlamaCppSource, deck.parse_prometheus)
        self.assertNotIn(' → ', '\n'.join(deck.infrastructure_frame(dict(snap, hosts=[no_client.view(1)]), 120, 30, {})))


class ObservationFindingsTests(unittest.TestCase):
    """Findings of 2026-12-11 and 12: nothing old, and nothing from another server, is shown as current. Every
    fix keeps the number of rows."""
    setUp = ProfileGroupTests.setUp
    sample = ProfileGroupTests.sample
    units = ProfileGroupTests.units
    screen = ProfileGroupTests.screen

    def test_rates_are_missing_not_zero_when_no_slot_has_a_reading(self):
        kept = dict(endpoints=[dict(slots=[dict(id=0, phase='no data', activity='no data', observed=None)])])
        self.assertEqual(infra.slot_rates(kept), (None, None))
        idle = dict(endpoints=[dict(slots=[dict(id=0, phase='idle', activity='idle', observed=False)])])
        self.assertEqual(infra.slot_rates(idle), (0.0, 0.0))
        # An engine with slots is replaced by one without (/slots 404): the slot rows stay, the host rate reads —.
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        before = self.screen(2)
        def remote_rates(lines):
            remote = lines[next(i for i, line in enumerate(lines) if 'GPUBOX' in line):]
            return [line.split()[:3] for line in remote if line.strip().startswith(('decode ', 'prefill '))]
        no_slots = dict(model_status=200, models=['other'], health_status=200, health='ok', slots_status=404)
        self.units(8)
        self.host.ingest(None, dict(gpus=[dict(temp=64, util=98)], ram_available=13e9, ram_total=59e9), 8)
        self.host.ingest('Inference', no_slots, 8)
        # Within STALE_SECONDS of the last /slots answer the last slot rows stand in (one failed read is no change).
        self.assertEqual(remote_rates(self.screen(9)), [['decode', '0.0', 'tok/s'], ['prefill', '0.0', 'tok/s']])
        self.units(20)
        self.host.ingest(None, dict(gpus=[dict(temp=64, util=98)], ram_available=13e9, ram_total=59e9), 20)
        self.host.ingest('Inference', no_slots, 20)
        after = self.screen(21)                                        # rows kept without readings: the rate reads —
        self.assertEqual(remote_rates(after), [['decode', '—', 'tok/s'], ['prefill', '—', 'tok/s']])
        self.assertEqual(len(after), len(before))

    def test_gpu_process_rows_say_when_they_are_old(self):
        trends = infra.HostTrends()
        process = dict(pid=7, name='gufo', activity='active', ports=[18194])
        host = dict(name='h', hardware=dict(gpu_processes=[process]), endpoints=[])
        trends.annotate([host], 1)
        self.assertFalse(host['process_stale'])
        def rows(host, now):
            snap = dict(now=float(now), wall_offset=0.0, hosts=[dict(host, platform='Linux', state='connected', age=0)])
            plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 20, {}))).splitlines()
            first = next(i for i, l in enumerate(plain) if l.startswith('  PID '))
            return plain[first:first + infra.PROCESS_ROWS]
        fresh = rows(host, 1)
        host = dict(name='h', hardware={}, endpoints=[])               # disconnected: no process list
        trends.annotate([host], 30)
        self.assertTrue(host['process_stale'])
        old = rows(host, 30)
        self.assertEqual(len(old), len(fresh))
        self.assertEqual(old[0].split(), ['PID', '7', 'gufo', 'stale'])
        self.assertNotIn('active', old[0])

    def test_the_title_stays_while_the_switcher_is_unknown(self):
        # The title names endpoint and engine, not the profile: an unknown switcher state changes nothing in it.
        self.units(1)
        self.host.ingest('Inference', self.sample(4, 262144), 1)
        self.assertTrue(any(l.startswith('  llama.cpp :18194   ready') for l in self.screen(2)))
        view = self.host.view(40)['endpoints'][0]                      # the switcher's state is 39 s old
        self.assertEqual((view['profile'], view['profile_last']), (None, 'coder'))
        self.assertTrue(any(l.startswith('  llama.cpp :18194   stale') for l in self.screen(40)))
        self.units(50, coder='inactive')                               # known again, and nothing chosen
        self.assertIsNone(self.host.view(50)['endpoints'][0]['profile_last'])

    def test_the_recent_table_marks_where_another_process_took_the_port(self):
        row = lambda task, end: dict(slot='–', task=task, end=end, source='journal', status='done')
        ep = self.host.endpoints['Inference']
        self.units(1)
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=100), 1)
        ep.journal = [row(3, 4), row(2, 3), row(1, 2)]
        plain = self.screen(5)
        self.assertFalse(any('rows below' in l for l in plain))
        self.units(10)
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=200), 10)   # restarted
        ep.journal = [row(4, 12)] + ep.journal
        self.units(13)
        lines = self.screen(13)
        self.assertEqual(len(lines), len(plain))                       # the line takes a row, it adds none
        table = ['row' if done_row(l) else l.split()[0] for l in lines if done_row(l) or 'rows below' in l]
        self.assertEqual(table, ['row', '──', 'row', 'row', 'row'])
        marker = next(l for l in lines if 'rows below' in l)
        self.assertIn('Gufo restarted, rows below are from before', marker)
        self.units(20)
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='loom-serve', owner_pid=300), 20)
        self.units(21)
        lines = self.screen(21)
        self.assertEqual(len(lines), len(plain))
        markers = [l for l in lines if 'rows below' in l]
        self.assertIn('another server answers here, rows below are from Gufo', markers[0])
        self.assertIn('Gufo restarted', markers[1])
        first = next(i for i, l in enumerate(lines) if 'rows below' in l)
        self.assertTrue(done_row(lines[first + 1]))

    def test_a_boundary_takes_a_row_and_is_left_out_with_nothing_below_it(self):
        row = lambda end: dict(end=end)
        self.assertEqual(deck.mark_boundaries([row(5)], ['r5'], [dict(at=3, engine='gufo', same=True)], 0.0, 6), ['r5'])
        marked = deck.mark_boundaries([row(12), row(4)], ['r12', 'r4'], [dict(at=10, engine='gufo', same=True)], 0.0, 2)
        self.assertEqual(marked, ['r12', ''])
        self.assertEqual(deck.mark_boundaries([row(12)], ['r12'], [], 0.0, 6), ['r12'])

    def test_the_line_under_no_endpoint_names_the_search_by_process(self):
        def frame(discover):
            host = dict(name='LAPTOP', platform='Windows', state='', age=0, hardware={}, endpoints=[],
                        candidates=['127.0.0.1:8080', '127.0.0.1:11434'], discover=discover, unified_memory=False)
            snap = dict(now=1.0, wall_offset=0.0, hosts=[host])
            return deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 20, {}))).splitlines()
        with_search, without = frame(True), frame(False)
        line = next(l for l in with_search if '127.0.0.1:8080' in l)
        self.assertTrue(line.rstrip().endswith('other ports: found by their process'), line)
        self.assertFalse(any('found by their process' in l for l in without))
        self.assertEqual(len(with_search), len(without))

    def test_a_port_owner_seen_only_now_and_then_makes_no_boundary(self):
        ep = self.host.endpoints['Inference']
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo'), 1)       # no PID seen yet
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=5), 2)
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo'), 3)
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=5), 4)
        self.assertEqual(ep.boundaries, [])
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=6), 5)
        self.assertEqual([(b['at'], b['engine'], b['same']) for b in ep.boundaries], [(5, 'gufo', True)])
