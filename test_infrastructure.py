import collections
import json
import http.server
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import host_probe
import inferdeck as deck
import infrastructure as infra


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        inventory = str(Path(__file__).with_name('infrastructure.example.json'))
        self.options = deck.parse_options(['--infrastructure', inventory, '--no-ollama', '--llamacpp-url', 'http://localhost:18194'])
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
                                             activity='device open', model_arg='m.gguf')])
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
        self.assertIn(':9001 slot 1', rows[2])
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
        rows = {line.split()[3]: line.split() for line in
                deck.ANSI.sub('', '\n'.join(deck.render(snap, 150, 35))).splitlines()
                if line.startswith('    ') and len(line.split()) > 3 and line.split()[0] in ('limit', 'done')}
        self.assertEqual(rows['1'][0], 'limit')
        self.assertIn("6'144", rows['1'])
        self.assertIn('engine', rows['1'])
        self.assertIn('poll', rows['2'])
        self.assertEqual((rows['2'][-3], rows['2'][-1]), ('—', '—'))   # output and decode unknown
        self.assertIn('≥35', rows['3'])
        narrow = deck.ANSI.sub('', '\n'.join(deck.render(snap, 90, 35)))     # two-line form below the table width
        for expected in ('Token limit', "out 6'144", 'engine 1st', 'fresh —', 'out —', 'out ≥35'):
            self.assertIn(expected, narrow)

    def test_overview_shows_six_recent_completions_and_highlights_model(self):
        self.host.ingest('Inference', self.sample, 100)
        self.ep.recent = [
            dict(slot=0, task=i, end=90+i, source='metrics', status='done')
            for i in range(1, 8)
        ]
        frame = '\n'.join(deck.render(self.monitor.snapshot(100), 145, 48))
        self.assertIn(deck.GOLD + 'example' + deck.RESET, frame)
        plain = deck.ANSI.sub('', frame)
        endpoint = next(line for line in plain.splitlines() if 'example' in line)
        self.assertNotIn(' ago', endpoint)
        self.assertEqual([int(line.split()[3]) for line in plain.splitlines()
                          if line.startswith('    done ')], [7, 6, 5, 4, 3, 2])               # newest first
        self.assertEqual(sum(line.lstrip().startswith('recent ') for line in plain.splitlines()), 1)
        later = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(400), 145, 48)))
        self.assertEqual(sum(line.startswith('    done ') for line in later.splitlines()), 6)   # rows do not expire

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
        a = dict(pid=1, name='llama-server', activity='active')
        b = dict(pid=2, name='llama-bench', activity='device open')
        host = sample([a], 10)
        self.assertEqual([r and r['pid'] for r in host['process_rows']], [1, None])
        host = sample([a, b], 11)
        self.assertEqual([r['pid'] for r in host['process_rows']], [1, 2])
        host = sample([b, dict(a, activity='last seen', seen_ago=1)], 12)   # 1 ended; the probe's leftover ignored
        self.assertEqual([(r['pid'], r['ended']) for r in host['process_rows']], [(1, 12), (2, None)])
        host = sample([b], 30)                                        # an ended row stays without a timer
        self.assertEqual(host['process_rows'][0]['ended'], 12)
        c, d = dict(pid=3, name='gufo', activity='active'), dict(pid=4, name='x', activity='active')
        host = sample([b, c, d], 31)                                  # 3 takes the ended row; 4 does not fit
        self.assertEqual([r['pid'] for r in host['process_rows']], [3, 2])
        self.assertEqual(host['process_more'], 1)
        host = dict(name='h', hardware={}, endpoints=[])              # stale host: rows unchanged
        trends.annotate([host], 32)
        self.assertEqual([r['pid'] for r in host['process_rows']], [3, 2])
        snap = dict(now=32.0, wall_offset=0.0, hosts=[dict(host, platform='Linux', state='connected', age=0)])
        text = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, 20, {})))
        self.assertIn('+1 more', text)
        self.assertEqual(text.count('GPU process'), infra.PROCESS_ROWS)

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
        rows = lambda text: [i for i, line in enumerate(text) if line.lstrip().startswith(('#0 ', '#1 ', 'Slots ', 'recent '))]
        self.assertEqual(rows(before), rows(after))
        self.assertIn('offline', '\n'.join(after))
        self.assertEqual(sum('OFFLINE' in line for line in after), 1)    # one LED caption row, both fields in it

    def test_recent_block_keeps_its_height(self):
        self.host.ingest('Inference', self.sample, 10)
        def block(recent):
            self.ep.recent = recent
            lines = [deck.ANSI.sub('', line) for line in deck.render(self.monitor.snapshot(10), 140, 60)]
            head = next(i for i, line in enumerate(lines) if line.lstrip().startswith('recent '))
            slots = next(i for i, line in enumerate(lines) if line.lstrip().startswith('Slots '))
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
            return sum(line.startswith('    done ') for line in lines)
        self.assertEqual([rows(40), rows(70)], [deck.RECENT_ROWS] * 2)

    def test_plain_start_opens_saved_overview(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(deck, '__file__', str(Path(tmp, 'inferdeck.py'))):
            # A fresh checkout has no infrastructure.json: a plain start keeps to this computer.
            self.assertIsNone(deck.parse_options([], saved_inventory=True).inventory)
            Path(tmp, 'infrastructure.json').write_text(json.dumps(dict(local='LAPTOP', hosts=[])), encoding='utf-8')
            self.assertIsNotNone(deck.parse_options([], saved_inventory=True).inventory)
            self.assertIsNone(deck.parse_options(['--local'], saved_inventory=True).inventory)
            self.assertIsNone(deck.parse_options(['--demo'], saved_inventory=True).inventory)
        self.assertIsNone(deck.parse_options([]).inventory)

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
        self.assertIn("8'192 / 32'768 25.0%", plain)
        self.assertIn(deck.YELLOW + '3.5', frame)                    # below the 4 GiB reserve
        self.assertIn('min 3.5', plain)
        self.assertIn('AMD Radeon 8060S Graphics', plain)
        trend = next(line for line in plain.splitlines() if line.lstrip().startswith('last '))
        self.assertIn('GPU', trend)
        rows = {line.split()[3]: line for line in plain.splitlines() if line.startswith('    done ')}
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
        self.assertIn('power 47.8 W', deck.ANSI.sub('', frame))
        self.assertIn(deck.RED + '1.0', frame)                       # below the 2 GiB alarm level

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
