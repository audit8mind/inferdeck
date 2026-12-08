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
        self.assertIn('9001 #1', rows[2])
        self.assertIn('GPU', rows[0])
        self.assertNotIn('CPU', rows[0])
        for width in (80, 120, 160):
            line = deck.ANSI.sub('', deck.host_led_rows(host, width, True)[0])
            self.assertEqual(len(line), width)
            self.assertEqual(line.index('GPU'), width - 6)
            self.assertLess(line.index('DECODE'), 24)
        slot.update(activity='prefill', prefill_rate=200, cached=0, new_total=20000)
        self.assertIn(deck.COLD_BLUE, deck.host_led_rows(host, 120, False)[0])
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
        register({}, 7)
        self.assertEqual(list(self.host.endpoints), ['Inference'])

    def test_finish_reason_and_observed_counts(self):
        self.host.ingest('Inference', self.sample, 10)
        self.ep.recent = [
            dict(slot=0, task=1, end=10, source='metrics', status='limit', output=6144, output_exact=True,
                 engine_first_token_s=4.671),
            dict(slot=1, task=2, end=9, source='slots', status='done', input=None, new=0, output=0),
            dict(slot=2, task=3, end=8, source='slots', status='done', new=4, output=35),
        ]
        frame = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(11), 150, 35)))
        for expected in ('Token limit', "out 6'144", 'engine 1st', 'fresh —', 'out —', 'out ≥35'):
            self.assertIn(expected, frame)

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
        self.assertEqual([int(line.split(' req ')[1].split()[0]) for line in plain.splitlines()
                          if 'Done #0 req ' in line], [7, 6, 5, 4, 3, 2])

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
        for expected in ('example-model', 'Weights  Bonsai-IQ2_XXS.gguf', 'Ended (length)', 'repeat 25.4%'):
            self.assertIn(expected, frame)
        self.assertNotIn('Token limit', frame)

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
        self.assertIsNone(self.ep.view(20, True)['slots'])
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
                self.assertFalse(self.ep.view(66, True)['history'])
                path.write_text(initial.replace("'true'", "'false'"))
                self.assertTrue(probe.follow(path, 'new'))
                self.assertIsNone(probe.sample(True)['kv_pool'])
            finally:
                probe.close()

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
