import collections
import json
import os
import re
import http.server
from pathlib import Path
import struct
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


class DiscoveryBoundaries(unittest.TestCase):
    listing = 'LISTEN 0 80 127.0.0.1:9001 0.0.0.0:* users:(("python3",pid=10,fd=3))'
    table = {10: (1, 'python.exe'), 20: (10, 'strata.exe')}

    def test_only_one_worker_and_one_port_per_listener(self):
        other = self.listing.replace(':9001', ':9002')
        dual = self.listing.replace('127.0.0.1', '[::1]')
        child = lambda pid: (20, 'strata')
        with patch.object(host_probe, 'engine_hint', return_value=None):
            for configured in (set(), {9002}):
                self.assertFalse(host_probe.inference_listeners(self.listing + '\n' + other, configured, child))
            self.assertEqual(len(host_probe.inference_listeners(self.listing + '\n' + dual, set(), child)), 1)
            conflict = dual.replace('pid=10', 'pid=11')
            self.assertFalse(host_probe.inference_listeners(self.listing + '\n' + conflict, set(), child))
        monitor = deck.Monitor(deck.parse_options(['--no-gpu', '--no-ollama']))
        engines = deck.strata_engines({10}, self.table)
        self.assertEqual(engines, {10: (20, 'strata.exe')})
        self.assertFalse(monitor.discover(0, {9001: 10, 9002: 10}, {10: 'python.exe'}, engines))
        self.assertFalse(deck.strata_engines({10}, {**self.table, 21: (10, 'basalt.exe')}))
        with patch.object(Path, 'glob', return_value=[Path('children')]), \
                patch.object(Path, 'read_text', return_value='20 21'), \
                patch.object(os, 'readlink', side_effect=['/opt/strata', '/opt/basalt']):
            self.assertIsNone(host_probe.controller_child(10))

    def test_helpers_are_not_servers(self):
        for name in ('strata-backup', 'strata-vision', 'strata-next'):
            self.assertFalse(host_probe.inference_listeners(self.listing.replace('python3', name), set()))
            self.assertFalse(deck.SERVER_IMAGES.fullmatch(name + '.exe'))
            self.assertFalse(deck.strata_engines({10}, {10: (1, 'python.exe'), 20: (10, name + '.exe')}))

    def test_named_server_with_multiple_ports_cannot_claim_a_discovery_key(self):
        direct = self.listing.replace('python3', 'llama-server')
        listing = direct + '\n' + direct.replace(':9001', ':9002')
        self.assertEqual(len(host_probe.inference_listeners(listing, set())), 2)
        self.assertFalse(host_probe.inference_listeners(listing, {9002}, protected={'9001'}))
        monitor = deck.Monitor(deck.parse_options(['--no-gpu', '--no-ollama']))
        monitor.inventory = {'discovery_keys': {'9001': {}}}
        src, = monitor.discover(0, {9001: 10, 9002: 10}, {10: 'llama-server.exe'})
        self.assertEqual(src.port, 9002)
        self.assertIsNone(src.client.auth)

    def test_linux_rechecks_controller_before_reading_key(self):
        cfg = dict(listener_pid=10, listener_process='python3', port=9001, address='127.0.0.1',
                   worker=20, worker_image='strata', key_file='/unused', executable='/opt/python', adapter='llama.cpp')
        with patch.object(host_probe, 'listening', return_value=self.listing) as scan, \
                patch.object(host_probe, 'controller_child', return_value=(20, 'strata')) as child, \
                patch.object(Path, 'open') as key:
            self.assertTrue(host_probe.current_listener(cfg))
            for child.return_value in (None, (21, 'strata'), (20, 'basalt')):
                self.assertEqual(host_probe.poll_endpoint(cfg, self.fail), {'key_error': True})
            child.return_value = (20, 'strata')
            scan.return_value += '\n' + self.listing.replace(':9001', ':9002')
            self.assertEqual(host_probe.poll_endpoint(cfg, self.fail), {'key_error': True})
            scan.side_effect = subprocess.TimeoutExpired('ss', 2)
            self.assertEqual(host_probe.poll_endpoint(cfg, self.fail), {'key_error': True})
            key.assert_not_called()

    def test_linux_auth_reaches_only_the_pinned_listener(self):
        cfg = dict(listener_pid=10, listener_process='python3', port=9001, address='127.0.0.1',
                   worker=20, worker_image='strata', key_file='/unused', executable='/opt/python', adapter='llama.cpp')
        with patch.object(host_probe, 'listening', return_value=self.listing) as scan, \
                patch.object(host_probe, 'controller_child', return_value=(20, 'strata')), \
                patch.object(Path, 'resolve', return_value=Path('/opt/python')), \
                patch.object(Path, 'stat', return_value=unittest.mock.Mock(st_uid=1)), \
                patch.object(os, 'getuid', return_value=1, create=True), \
                patch.object(Path, 'open', unittest.mock.mock_open(read_data='fixture')) as key:
            get = unittest.mock.Mock(return_value=(None, None))
            host_probe.poll_endpoint(cfg, get)
            get.assert_called_once_with(9001, '/v1/models', {'Authorization': 'Bearer fixture'}, '127.0.0.1', 10)
            key.reset_mock()
            scan.return_value = self.listing.replace('python3', 'other')
            self.assertEqual(host_probe.poll_endpoint(cfg, self.fail), {'key_error': True})
            key.assert_not_called()

    def test_windows_authenticated_source_follows_only_the_original_worker(self):
        system = unittest.mock.Mock()
        system.image_name.return_value = '/opt/python.exe'
        system.listening_pids.return_value = {9001: 10}
        system.process_table.return_value = self.table
        sock = unittest.mock.Mock()
        sock.getpeername.return_value = ('127.0.0.1', 9001)
        sock.getsockname.return_value = ('127.0.0.1', 55001)
        monitor = deck.Monitor(deck.parse_options(['--no-gpu', '--no-ollama']))
        monitor.windows = system
        monitor.inventory = {'discovery_keys': {'9001': dict(executable='/opt/python.exe', key_file='/unused')}}
        discover = lambda now: monitor.discover(now, {9001: 10}, {10: 'python.exe'},
                                                deck.strata_engines({10}, system.process_table()))
        source, = discover(1)
        with patch('builtins.open', unittest.mock.mock_open(read_data='fixture')) as key:
            self.assertTrue(source.client.auth(sock))
            key.reset_mock()
            system.listening_pids.return_value = {9001: 10, 9002: 10}
            self.assertIsNone(source.client.auth(sock))
            system.listening_pids.return_value = {9001: 10}
            system.process_table.return_value = {10: (1, 'python.exe'), 21: (10, 'strata.exe')}
            self.assertIsNone(source.client.auth(sock))
            key.assert_not_called()
            replacement, = discover(2)
            self.assertTrue(source.retired)
            self.assertTrue(replacement.client.auth(sock))

    def test_implicit_local_name_falls_back_without_relaxing_inventory(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(deck, 'LINUX', True):
            path = Path(temp, 'test.json')
            for invalid in ('münchen', 'a' * 64, ''):
                with patch.object(deck.socket, 'gethostname', return_value=invalid):
                    options = deck.parse_options(['--local', '--once'], saved_inventory=True)
                    self.assertEqual(options.inventory['local'], 'local')
                    path.write_text(json.dumps({'hosts': [{'name': 'Local', 'ssh': 'box'}]}))
                    self.assertEqual(infra.inventory(path)['local'], 'local-1')
                    path.write_text(json.dumps({'local': invalid}))
                    with self.assertRaises(ValueError):
                        infra.inventory(path)


class LinuxHandoverTests(unittest.TestCase):
    loader = 'LISTEN 0 128 127.0.0.1:45020 0.0.0.0:* users:(("ld-linux-x86-64",pid=42,fd=3))'
    web = 'LISTEN 0 128 127.0.0.1:45000 0.0.0.0:* users:(("python3",pid=10,fd=7))'
    helper = 'LISTEN 0 128 127.0.0.1:45010 0.0.0.0:* users:(("llama-server",pid=20,fd=9))'

    def test_package_requires_the_bundled_loader_and_mapped_executable(self):
        from io import StringIO
        from pathlib import PurePosixPath
        from types import SimpleNamespace

        class Proc(PurePosixPath):
            def readlink(self):
                return Proc('/bundle/runtime/libc/lib/ld-linux-x86-64.so.2')

            def stat(self):
                return SimpleNamespace(st_dev=1, st_ino=123)

            def open(self, **kwargs):
                if row is None:
                    raise PermissionError
                return StringIO(row)

        valid = '0000-1000 r-xp 000000 fe:01 123 /bundle/bin/libexec/gufo\n'
        with patch.object(host_probe, 'Path', Proc), patch.object(host_probe, 'os') as system:
            system.major.return_value, system.minor.return_value = 254, 1
            for row in [valid, valid.replace('123', '124'), valid.replace('fe:01', 'fe:02'),
                        valid.replace('r-xp', 'r--p'), valid.replace('/bundle', '/other'), None]:
                self.assertEqual(host_probe.packaged_gufo(42), row == valid)
            row = valid
            with patch.object(Proc, 'readlink', return_value=Proc('/usr/lib/ld-linux-x86-64.so.2')):
                self.assertFalse(host_probe.packaged_gufo(42))

    def test_loader_alone_does_not_authorise_polling(self):
        with patch.object(host_probe, 'packaged_gufo', return_value=False):
            self.assertFalse(host_probe.inference_listeners(self.loader, []))
        with patch.object(host_probe, 'packaged_gufo', return_value=True) as check:
            rows = list(host_probe.loopback_listeners(self.loader))
            self.assertEqual(host_probe.port_owners(rows), {45020: 'gufo'})
            (key, cfg), = host_probe.inference_listeners(rows, []).items()
            self.assertEqual((key[2:], cfg['adapter']), (('gufo', 42), 'gufo'))
            self.assertFalse(host_probe.inference_listeners(rows, [45020]))
            check.assert_called_once_with(42)

    def owners(self, listing, args=b'server\0--embedding\0', endpoints=(), hybrid=None):
        with patch.object(host_probe, 'packaged_gufo', return_value=True), \
                patch.object(Path, 'read_bytes', return_value=args):
            listeners = list(host_probe.loopback_listeners(listing))
            targets = host_probe.inference_listeners(listeners, {e['port'] for e in endpoints}, lambda pid: None)
            return host_probe.io_owner(listeners, endpoints, targets, hybrid)

    def test_stall_owner_excludes_web_and_embeddings(self):
        helpers = self.web + '\n' + self.helper
        for flag in (b'--embedding', b'--embeddings'):
            self.assertIsNone(self.owners(helpers, flag))
            self.assertEqual(self.owners(helpers + '\n' + self.loader, flag), (42, 'gufo'))
        self.assertIsNone(self.owners(self.web, endpoints=[dict(port=45000)]))
        self.assertIsNone(self.owners(self.web + '\n' + self.loader, hybrid=dict(primary=45000)))

    def test_ambiguous_engine_selection_and_explicit_primary(self):
        listing = self.loader + '\n' + self.helper
        self.assertIsNone(self.owners(listing, b'server'))
        self.assertEqual(self.owners(listing, b'server', [dict(port=45010)]), (20, 'llama.cpp'))
        self.assertEqual(self.owners(listing, b'server', [dict(port=45010, cpu_helper=True)]), (42, 'gufo'))
        self.assertEqual(self.owners(listing, b'server', hybrid=dict(primary=45020)), (42, 'gufo'))
        self.assertIsNone(self.owners(self.loader + '\n' + self.loader.replace('pid=42', 'pid=44')))

    def test_stall_counters_do_not_span_reused_pid_or_moved_cgroup(self):
        with tempfile.TemporaryDirectory() as root:
            sampler = host_probe.StorageSampler(Path(root), Path(root))
            with patch.object(sampler, 'cgroup', side_effect=[Path('a'), Path('a'), Path('b'), Path('b')]), \
                    patch.object(host_probe, 'psi_full', side_effect=range(0, 800000, 100000)):
                first, reused, moved, stable = [sampler.sample(t, 42, 'gufo', birth)
                                               for t, birth in enumerate(['10', '11', '11', '11'])]
        for sample in (first, reused, moved):
            self.assertIsNone(sample.get('engine_stall'))
        self.assertAlmostEqual(stable['engine_stall'], 20)
        self.assertEqual(stable['engine_pid'], 42)

    def test_root_cgroup_is_not_engine_pressure(self):
        with tempfile.TemporaryDirectory() as root:
            proc = Path(root)
            (proc / '42').mkdir()
            sampler = host_probe.StorageSampler(proc, proc)
            for group in ('/', '/../../other'):
                (proc / '42' / 'cgroup').write_text('0::' + group + '\n')
                self.assertIsNone(sampler.cgroup(42))

    def test_stall_graph_does_not_relabel_host_or_predecessor(self):
        trends = infra.HostTrends()
        host = dict(name='Box', hardware={}, endpoints=[], storage=dict(host_stall=33))
        trends.annotate([host], 1)
        self.assertEqual(host['trend']['io_stall'], [33])
        for t, pid in [(2, 42), (3, 43)]:
            host['storage'] = dict(engine='gufo', engine_pid=pid, engine_stall=t)
            trends.annotate([host], t)
            self.assertEqual(host['trend']['io_stall'], [t])
        host['storage'] = dict(host_stall=7)
        trends.annotate([host], 4)
        self.assertEqual(host['trend']['io_stall'], [7])

    def status(self, warm, recognised, height, model='example.gguf'):
        h = infra.RemoteHost(dict(name='Box', ssh='box', endpoints=[]), deck.LlamaCppSource, deck.parse_prometheus)
        if warm:
            old = self.loader.replace('ld-linux-x86-64', 'crucible').replace('pid=42', 'pid=41')
            h.ingest('!discovery', dict(available=True, listeners=list(host_probe.inference_listeners(old, []).items())), 1)
        with patch.object(host_probe, 'packaged_gufo', return_value=recognised):
            rows = list(host_probe.loopback_listeners(self.helper + '\n' + self.loader))
            targets = host_probe.inference_listeners(rows, [])
        h.ingest('!discovery', dict(available=True, listeners=list(targets.items())), 4)
        for key in targets:
            embeds = key[0] == 45010
            h.ingest(key, dict(model_status=200, models=['fixture'], health_status=200, health='ok',
                               slots_status=200, metrics_status=200, metrics='llamacpp:requests_processing 0\n',
                               slots=[dict(id=j, is_processing=False, n_ctx=4096) for j in range(1 if embeds else 4)],
                               embedding=embeds), 4)
        v = h.view(5)
        v['process_rows'] = host_probe.attach_ports([dict(name='other', pid=42, model_arg=model)],
                                                    host_probe.port_pids(rows), {k[0] for k in targets})
        snap = dict(now=5, wall_offset=0, hosts=[v])
        return deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(snap, 120, height, {})))

    def test_unmatched_model_is_visible_with_only_embeddings(self):
        for height in (48, 60):
            fresh = self.status(False, False, height)
            self.assertEqual(fresh, self.status(True, False, height))
            self.assertIn('GPU · no endpoint match', fresh)
            self.assertIn('Embeddings', fresh)
            self.assertNotIn('crucible', fresh.lower())

    def test_generic_gpu_work_is_not_an_inference_warning(self):
        self.assertNotIn('no endpoint match', self.status(True, False, 48, model=None))

    def test_packaged_gufo_matches_after_a_switch_and_at_startup(self):
        for height in (48, 60):
            fresh = self.status(False, True, height)
            self.assertEqual(fresh, self.status(True, True, height))
            self.assertIn('Gufo :45020   ready   0/4 busy', fresh)
            self.assertNotIn('no endpoint match', fresh)
            self.assertNotIn('offline', fresh)
            self.assertNotIn('Shared KV pool', fresh)


class GufoLifecycleTests(unittest.TestCase):
    """Synthetic slot and listener sequences. No client, machine or model is required."""

    def setUp(self):
        self.config = dict(name='Test', port=48081, adapter='gufo')
        self.host = infra.RemoteHost(dict(name='Box', endpoints=[]), deck.LlamaCppSource, deck.parse_prometheus)
        self.key = (48081, '127.0.0.1', 'gufo', 81)
        self.host.ingest('!discovery', dict(available=True, listeners=[(self.key, self.config)]), 0)
        self.ep = self.host.endpoints[self.key]

    @staticmethod
    def slot(i, task=-1, decoded=0, prompt=80, fresh=60):
        return dict(id=i, id_task=task, n_ctx=4096, is_processing=task != -1,
                    n_prompt_tokens=prompt if task != -1 else 0, n_prompt_tokens_cache=20 if task != -1 else 0,
                    n_prompt_tokens_processed=fresh if task != -1 else 0, next_token=[dict(n_decoded=decoded)])

    def sample(self, now, *slots, **extra):
        data = dict(engine='gufo', owner_pid=81, model_status=200, models=['test'], health_status=200,
                    health='ok', slots_status=200, slots=list(slots), metrics_status=200)
        self.ep.ingest(now, dict(data, **extra))
        return self.ep.view(now, True)

    def test_one_release_preserves_other_decoders_and_rate_window(self):
        self.sample(1, self.slot(0, 12, 7), self.slot(1, 13, 9))
        view = self.sample(2, self.slot(0), self.slot(1, 13, 19))
        self.assertEqual([(r['task'], r['output']) for r in view['history']], [(12, 7)])
        self.assertFalse(view['history'][0]['output_exact'])
        self.assertIsNone(view['slots'][0]['task'])
        self.assertEqual(view['slots'][1]['decode_rate'], 10)
        self.assertFalse(view['boundaries'])
        self.sample(3, self.slot(0), self.slot(1))
        view = self.sample(4, self.slot(0), self.slot(1))
        self.assertEqual([r['task'] for r in view['history']], [13, 12])
        self.assertEqual([s['last']['task'] for s in view['slots']], [12, 13])
        self.assertTrue(all(r['status'] == 'ended' for r in view['history']))

    def test_released_and_back_to_back_requests_reach_past_once(self):
        self.sample(1, self.slot(0))
        self.sample(2, self.slot(0, 11, 8))
        self.sample(3, self.slot(0, 12, 4))
        self.sample(4, self.slot(0))
        self.sample(5, self.slot(0, 13, 1))
        self.sample(6, self.slot(0))
        self.host.ingest('!discovery', dict(available=True, listeners=[]), 7)
        self.assertEqual([r['task'] for r in self.host.view(7)['retired']], [13, 12, 11])

    def test_prompt_is_fixed_while_logical_context_grows(self):
        for t, (fresh, out, used) in enumerate([(0, 0, 20), (40, 0, 60), (60, 1, 81), (60, 27, 107)]):
            slot = self.sample(t, self.slot(0, 1, out, fresh=fresh))['slots'][0]
            self.assertEqual((slot['input'], slot['occupancy']), (80, used))
            self.assertTrue(slot['context_estimate'])
        v = self.host.view(3)
        text = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(dict(hosts=[v], now=3, wall_offset=0), 120, 48, {})))
        self.assertIn('~107', text)
        row, = self.sample(4, self.slot(0))['history']
        self.assertEqual((row['input'], row['new'], row['cached'], row['output']), (80, 60, 20, 27))
        self.assertIsNone(row['ctx_end'])

    def test_missing_or_inconsistent_counts_do_not_fabricate_context(self):
        for t, slot in enumerate([self.slot(0, 1, 0, fresh=None), self.slot(0, 1, 0, fresh=75),
                                  self.slot(0, 1, 2, prompt=None), self.slot(0, 1, 40, prompt=4090)]):
            self.assertIsNone(self.sample(t, slot)['slots'][0]['occupancy'])

    def test_llama_native_occupancy_is_not_incremented_twice(self):
        view = self.sample(1, self.slot(0, 1, 7, prompt=87), engine='llama.cpp')
        self.assertEqual(view['slots'][0]['occupancy'], 87)
        self.assertFalse(view['slots'][0]['context_estimate'])

    def test_a_new_owner_can_reuse_task_and_slot_numbers(self):
        self.sample(1, self.slot(0, 41, 10))
        self.sample(2, self.slot(0))
        self.sample(3, self.slot(0, 41, 3), owner_pid=82)
        view = self.sample(4, self.slot(0), owner_pid=82)
        self.assertEqual([r['output'] for r in view['history']], [3, 10])
        self.assertEqual(len(view['boundaries']), 1)

    def test_a_journal_does_not_mask_a_standalone_successor(self):
        self.sample(1, self.slot(0), journal=[])
        self.ep.journal.append(dict(task=5, end=1, status='done', source='journal'))
        self.ep.ingest(2, dict(engine='gufo', owner_pid=82, health_status=503))
        self.sample(3, self.slot(0, 1, 2), owner_pid=82)
        result = self.sample(4, self.slot(0), owner_pid=82)
        self.assertEqual([r['task'] for r in result['history']], [1, 5])

    def test_discovery_resolves_the_exact_pid_before_the_next_hardware_tick(self):
        rows = [dict(pid=81, name='gufo', ports=[]), dict(pid=82, name='gufo', ports=[48081])]
        self.host.ingest(None, dict(gpu_processes=rows), 1)
        self.ep.ingest(1, dict(engine='gufo', owner_pid=81, health_status=503))
        self.assertEqual([r['ports'] for r in self.host.view(1)['hardware']['gpu_processes']], [[48081], []])
        self.sample(2, self.slot(0))
        self.assertEqual([r['ports'] for r in self.host.view(2)['hardware']['gpu_processes']], [[48081], []])
        self.assertEqual(rows[0]['ports'], [])
        self.host.ingest('!discovery', dict(available=True, listeners=[], bindings=[]), 3)
        self.assertEqual([r['ports'] for r in self.host.view(3)['hardware']['gpu_processes']], [[], []])

    def test_matching_numbers_on_two_slots_are_independent(self):
        self.sample(1, self.slot(0, 7, 4), self.slot(1, 7, 8))
        self.sample(2, self.slot(0), self.slot(1))
        self.host.ingest('!discovery', dict(available=True, listeners=[]), 3)
        self.assertEqual(sorted(r['output'] for r in self.host.view(3)['retired']), [4, 8])

    def test_real_counter_reset_keeps_the_engine_semantics(self):
        self.sample(1, self.slot(0, 40, 5))
        view = self.sample(2, self.slot(0, 1, 2))
        self.assertEqual(view['history'][0]['status'], 'lost')
        self.assertEqual(view['slots'][0]['occupancy'], 82)

    def test_past_shows_three_latest_then_embeddings_without_trimming_history(self):
        for task in range(1, 11):
            self.sample(2*task, self.slot(0, task, 3))
            self.sample(2*task+1, self.slot(0))
        host = self.host.view(21)
        current = host['endpoints'][0]
        history = current['history']
        self.assertEqual(len(history), 10)
        # Earlier servers and a standby profile share one display budget, ordered by completion.
        host['retired'] = [dict(history[0], port=49000+i, end=i) for i in range(10)]
        standby = dict(current, port=49010, standby=True, discovered=False, history=history[:1])
        embedding = dict(current, port=49011, embedding=True, models=['vector'], history=[])
        host['endpoints'] = [embedding, current, standby]
        snap = dict(hosts=[host], now=21, wall_offset=0)
        for height in (48, 60):
            with self.subTest(height=height):
                lines = deck.infrastructure_frame(snap, 120, height, {})
                body = [deck.ANSI.sub('', line).strip() for line in lines[:-1] if line.strip()]
                past = next(i for i, line in enumerate(body) if line.startswith('Past '))
                self.assertEqual(sum(line.startswith('ended ') for line in body[:past]), 10)
                self.assertEqual([line.split()[0] for line in body[past+1:-1]], ['49010', '49009', '49008'])
                self.assertTrue(body[-1].startswith('Embeddings '))
                self.assertEqual([r['end'] for r in host['retired']], list(range(10)))
                self.assertEqual(len(current['history']), 10)

    def test_all_sixteen_observed_results_survive_engine_changes(self):
        # Two standalone requests, seven journal completions, seven more standalone requests.
        self.sample(1, self.slot(0, 8, 3), self.slot(1, 9, 4))
        self.sample(2, self.slot(0), self.slot(1))
        c = self.key[:2] + ('crucible', 82)
        self.host.ingest('!discovery', dict(available=True, listeners=[(c, dict(self.config, adapter='crucible'))]), 3)
        for i in range(7):
            record = host_probe.CrucibleJournal.turn_record(f'2026-01-01T00:00:0{i}Z',
                                                            dict(request_id=i+1, completion_tokens=12))
            self.host.ingest('!journal', dict(endpoint=c, instance=82, journal=[record]), 4+i)
        key = self.key[:3] + (83,)
        self.host.ingest('!discovery', dict(available=True, listeners=[(key, self.config)]), 11)
        self.ep = self.host.endpoints[key]
        for i in range(1, 4):
            self.sample(11+i, self.slot(0, i, 2), owner_pid=83)
        self.sample(15, self.slot(0), owner_pid=83)
        self.sample(16, *(self.slot(i, 4+i, 9) for i in range(4)), owner_pid=83)
        self.sample(17, *(self.slot(i) for i in range(4)), owner_pid=83)
        host = self.host.view(17)
        self.assertEqual(len(host['retired']), 9)
        recent = host['endpoints'][0]['history']
        self.assertEqual(sorted(r['task'] for r in recent), list(range(1, 8)))
        self.assertTrue(all(r['status'] not in ('lost', 'unseen') for r in recent + host['retired']))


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

    def test_experimental_listeners_stay_passive_until_recognized(self):
        listing = '\n'.join(f'LISTEN 0 42 127.0.0.1:{port} 0.0.0.0:* users:(("{name}",pid={pid},fd=3))'
                            for port, name, pid in [(31333, 'python3', 301), (31334, 'python3', 302),
                                                    (31335, 'vllm-experimental', 303), (31336, 'ssh', 304)])
        unknown = set()
        with patch.object(host_probe, 'engine_hint', return_value='DMTP5'):
            targets = host_probe.inference_listeners(listing, set(), {301: (601, 'strata-nemochonk')}.get, unknown)
        key, = targets
        self.assertEqual(key, (31333, '127.0.0.1', 'python3', 301))
        self.assertEqual(targets[key]['worker'], 601)
        self.assertEqual(unknown, {(31335, 303, 'vllm-experimental')})
        self.assertEqual(host_probe.inference_listeners(listing, {31333}, lambda pid: None), {})
        self.assertEqual(deck.strata_engines({301}, {301: (1, 'python.exe'), 601: (301, 'strata-nemochonk.exe'),
                                                    602: (301, 'strata-vision.exe')}), {301: (601, 'strata-nemochonk.exe')})

    def test_live_profile_change_observed_offline_and_missing_telemetry(self):
        self.host.config['follow_listeners'] = True
        self.host.ingest(None, {}, 1)
        self.host.ingest('Inference', dict(model_status=None), 1)
        def scan(keys, listeners):
            self.host.ingest('!discovery', dict(available=True, listening=listeners,
                listeners=[[k, dict(name='worker', port=k[0], adapter='llama.cpp')] for k in keys]), 2)
            return self.host.view(2)['endpoints']
        self.assertEqual(scan([], [])[0]['state'], 'offline')
        self.assertIn('no telemetry', scan([], [18194])[0]['state'])
        key = [30123, '127.0.0.1', 'python3', 43]
        scan([key], [])
        data = dict(self.sample, engine='Strata', owner_pid=77, models=['alpha'], strata_live={'state':'idle'},
                    strata_requests=[dict(id='a12345', time=time.time())], strata_detail=dict(method='DMTP5'))
        self.host.ingest(key, data, 2)
        old, active = scan([key], [])
        self.assertTrue(old['standby'])
        self.assertEqual(active['slots'][0]['phase'], 'idle')
        self.assertEqual(active['detail']['method'], 'DMTP5')
        self.host.ingest(key, dict(data, models=['beta'], owner_pid=78, strata_requests=[]), 2)
        active = scan([key], [])[-1]
        self.assertEqual((active['models'], active['history']), (['beta'], []))
        self.host.ingest(key, dict(self.sample, metrics_status=403), 2)
        denied = scan([key], [])[-1]
        self.assertIn('denied', denied['state'])
        self.assertIsNone(denied['detail'])
        self.assertIsNone(denied['slots'])
        self.assertTrue(scan([], [])[-1]['gone'])

    def test_remote_strata_progress_and_speculation(self):
        live = dict(state='reading', prompt_read=45056, prompt_tokens=132096, reused=0, prefill_tok_s_mean=989.02)
        data = dict(self.sample, slots=[dict(id=0,n_ctx=262144,is_processing=True,n_prompt_tokens=132096)],
                    strata_live=live, strata_requests=[], metrics_status=200)
        self.ep.ingest(1, data)
        s = self.ep.view(1,True)['slots'][0]
        self.assertEqual((s['processed'],s['prefill_rate']), (45056,989.02))
        self.ep.ingest(2, dict(data, strata_live=dict(live,state='generating',generated=82,tok_s=47.3)))
        self.assertEqual(self.ep.view(2,True)['slots'][0]['decode_rate'],47.3)
        failed = dict(data,metrics_status=503)
        del failed['strata_live']
        self.ep.ingest(3,failed)
        view = self.ep.view(3,True)
        self.assertIn('no telemetry',view['state'])
        self.assertEqual(infra.slot_rates(dict(endpoints=[view])), (None,None))
        body = dict(engine=dict(drafting='off',custom=dict(drafting=dict(on=True))),
                    totals=dict(drafts_accepted=105,drafts_offered=180),
                    conversation_cache=dict(enabled=True,slots=12,parked=0,evictions=0,prompt_tokens=100,
                                            reused_tokens=40,private='not for display'))
        result = host_probe.strata_detail(body, 'DMTP5')
        line = deck.speculation_line(result)
        self.assertIn('DMTP5 total 105/180 (58.3%)',line)
        self.assertIn('reuse 40.0%',line)
        self.assertNotIn('private',str(result))
        body = dict(engine=dict(drafting='dflash2'),requests=[dict(drafts_accepted=3,drafts_offered=4)])
        self.assertIn('DFLASH2 last 3/4 (75.0%)',deck.speculation_line(host_probe.strata_detail(body)))
        self.assertNotIn('accepted',host_probe.strata_detail(dict(totals=dict(drafts_accepted=0,drafts_offered=0))))

    def test_draft_column_preserves_missing_and_zero(self):
        rows = [infra.strata_row(dict(time=time.time(), id='001122', drafts_accepted=0, drafts_offered=10), 8),
                infra.strata_row(dict(time=time.time(), id='002233'), 8)]
        self.assertEqual(deck.draft_percent(rows[0]), '0.0%')
        self.assertIsNone(deck.draft_percent(rows[1]))
        self.assertIsNone(rows[1]['cached'])
        self.assertEqual(deck.draft_percent(dict(acceptance_pct=34)), '34.0%')
        self.assertNotIn('draft', deck.recent_table_rows(rows, 90)[0])
        self.assertIn('draft', deck.recent_table_rows(rows, 124)[0])

    def test_local_slot_identity_on_engine_reload(self):
        source = deck.LlamaCppSource('http://127.0.0.1:31234', 1)
        for i, alias in enumerate(('first', 'second')):
            source.ingest(i, dict(slots=(200, [dict(id=0, is_processing=False, n_ctx=1000)], None),
                                  props=(200, dict(model_alias=alias, build_info='strata'), None),
                                  strata=dict(live=dict(state='idle'), engine=dict(drafting='dflash2'),
                                              totals=dict(drafts_accepted=i, drafts_offered=6))))
            view = source.view(i)
            self.assertEqual(view['model'], alias)
            self.assertEqual(view['detail']['accepted'], i)
            self.assertEqual(view['detail']['method'], 'DFLASH2')
        source.ingest(4, dict(slots=(200, [dict(id=0, is_processing=True, n_ctx=1000)], None),
                              strata=None, strata_status=403))
        view = source.view(4)
        view['local_machine'] = True
        self.assertEqual(infra.direct_endpoint(view, {})['state'], 'ready · metrics denied')
        self.assertNotIn('detail', view)

    def test_discovered_auth_is_pinned(self):
        from types import SimpleNamespace
        cfg = dict(executable='/bin/llama-server', key_file='/unused')
        system = SimpleNamespace(image_name=lambda pid,full: '/bin/llama-server', listening_pids=lambda peer_port=None:{19222: 11})
        sock = SimpleNamespace(getpeername=lambda:('127.0.0.1',19222),getsockname=lambda:('127.0.0.1',45678))
        with patch('builtins.open', unittest.mock.mock_open(read_data='fixture')) as f:
            self.assertIsNone(deck.local_auth(system,22,19222,cfg)(sock))
            self.assertIsNone(deck.local_auth(system,11,19223,cfg)(sock))
            f.assert_not_called()
            self.assertEqual(deck.local_auth(system,11,19222,cfg)(sock),{'Authorization':'Bearer fixture'})
        # A port reassigned between discovery and polling must receive no header.
        with patch.object(host_probe.http.client,'HTTPConnection') as http, patch.object(host_probe.subprocess,'run') as run:
            run.return_value.stdout = 'users:(("other",pid=22,fd=7))'
            self.assertEqual(host_probe.read_api(19222,'/metrics',{},owner=11), (403,None))
            http.return_value.request.assert_not_called()

    def test_local_first_and_inventory_without_endpoints(self):
        options = deck.parse_options([])
        monitor = deck.Monitor(options)
        snap = monitor.snapshot(5)
        self.assertFalse(snap['overview_default'])
        self.assertEqual([h['name'] for h in snap['hosts']], [infra.socket.gethostname()])
        for width, height, paused in ((110, 25, False), (120, 48, False), (120, 60, True)):
            lines = deck.render(snap, width, height, {'infrastructure': True, 'paused': paused})
            title = f'InferDeck {deck.VERSION}'
            right = ('PAUSED   ' if paused else '') + deck.clock(snap['now'] + snap['wall_offset'])
            self.assertEqual(deck.ANSI.sub('', lines[0]), title + right.rjust(width - len(title)))
            self.assertIn(infra.socket.gethostname(), deck.ANSI.sub('', lines[1]))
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

    def test_embedding_slots_stay_off_leds_even_with_explicit_ports(self):
        helper = dict(name='aux', port=9101, embedding=True, discovered=True,
                      slots=[dict(id=1, observed=True, activity='prefill', prefill_rate=200)])
        model = dict(name='text', port=9102, slots=[dict(id=0, observed=False, activity='idle')])
        host = dict(hardware={}, endpoints=[helper, model])
        for ports in (None, [9101, 9102], [9102]):
            host['led_ports'] = ports
            text = '\n'.join(deck.ANSI.sub('', row) for row in deck.host_led_rows(host, 120, True))
            self.assertIn('#0', text)
            self.assertNotIn('#1', text)
            self.assertNotIn('PREFILL', text)
            self.assertNotIn(':9102', text)
        host.update(endpoints=[helper], led_ports=None)
        self.assertEqual(deck.host_led_rows(host, 120, True), [])

    def test_overview_footer_shows_reset_and_available_controls(self):
        snap = self.monitor.snapshot(5)
        for remote in (False, True):
            snap['hybrid_only'] = remote
            for width in (80, 120):
                footer = deck.ANSI.sub('', deck.render(snap, width, 40)[-1])
                self.assertEqual('i local detail' in footer, not remote)
                self.assertIn('r reset   p pause   q quit', footer)
                self.assertTrue(footer.rstrip().endswith('— unavailable'))

    def test_passive_footer_fits_at_eighty_columns(self):
        snap = self.monitor.snapshot(5)
        snap['hosts'][-1]['hybrid'] = dict(passive=True, live={}, rows=[], caps=[], unmatched=[])
        footer = deck.ANSI.sub('', deck.render(snap, 80, 40)[-1])
        self.assertIn('h jobs   e Gufo   [ older   ] newer', footer)
        self.assertIn('r reset   p pause   q quit', footer)
        self.assertTrue(footer.rstrip().endswith('— unavailable'))

    def test_partial_reuse_in_wide_and_narrow_history(self):
        self.host.ingest('Inference', self.sample, 100)
        self.ep.recent = [dict(slot=0, task=1, end=97, source='metrics', status='done',
                               input=80000, cached=79984, new=16)]
        snap = self.monitor.snapshot(100)
        for width in (84, 130):
            text = deck.ANSI.sub('', '\n'.join(deck.render(snap, width, 48)))
            self.assertIn('99.98%', text)
            self.assertNotIn('100.0% M', text)
        text = deck.speculation_line(dict(cache=dict(prompt_tokens=80000, reused_tokens=79984)))
        self.assertIn('reuse 99.98%', text)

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

    def test_hybrid_example_needs_no_local_server_or_configured_endpoint(self):
        path = Path(__file__).with_name('infrastructure.hybrid.example.json')
        options = deck.parse_options(['--hybrid-only', '--infrastructure', str(path), '--once'], saved_inventory=True)
        monitor = deck.Monitor(options)
        host, = monitor.hosts
        self.assertEqual(host.config['hybrid'], dict(primary=8081, specialist=8082, gateway=8080))
        self.assertFalse(host.local or host.clients or host.endpoints or host.discover or monitor.sources)
        with patch('sys.stderr'):
            for args in (['--local'], ['--demo'], ['--no-server-log'],
                         ['--infrastructure', str(path.with_name('infrastructure.example.json'))]):
                with self.assertRaises(SystemExit) as refused:
                    deck.parse_options(['--hybrid-only', *args], saved_inventory=True)
                self.assertEqual(refused.exception.code, 2)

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

    def test_discovery_keys_are_independent_of_the_current_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'inventory.json')
            rule = dict(executable='/opt/engine/python', key_file='~/.config/engine/monitor.key')
            remote = dict(name='BOX', ssh='box', discovery_keys={'19100': rule})
            data = dict(local='MONITOR', hosts=[remote], discovery_keys={
                '19101': dict(executable=sys.executable, key_file=str(Path(tmp, 'monitor.key')))})
            path.write_text(json.dumps(data))
            self.assertEqual(infra.inventory(path)['hosts'][0]['discovery_keys']['19100'], rule)
            for bad in (dict(executable='python'), dict(key_file='monitor.key'), dict(token='invalid')):
                remote['discovery_keys']['19100'] = dict(rule, **bad)
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, 'discovery_keys'):
                    infra.inventory(path)

    def test_scoped_auth_and_read_only_wire_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp, 'key')
            config = dict(self.ep.config, key_file=str(key))
            self.assertEqual(host_probe.poll_endpoint(config), {'key_error': True})
            key.write_text('x' * 8193)
            self.assertEqual(host_probe.poll_endpoint(config, self.fail), {'key_error': True})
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

    def test_crucible_aggregate_slots_and_queue_are_visible_without_invented_rates(self):
        paths = []
        def get(port, path, headers, address='127.0.0.1'):
            paths.append(path)
            data = {
                '/v1/models': {'crucible_version': '0.56.0',
                               'data': [{'id': 'example-model', 'owned_by': 'crucible'}]},
                '/health': {'status': 'ok', 'active': 2, 'queued': 1, 'sessions': 4, 'context': 393216},
                '/metrics': 'crucible_active_requests 2\ncrucible_queued_requests 1\n'
                            'crucible_prompt_tokens_total 100\ncrucible_completion_tokens_total 20',
            }
            return (200, data[path]) if path in data else (404, None)

        data = host_probe.poll_endpoint(dict(name='Inference', adapter='llama.cpp', port=29090), get)
        self.assertEqual(data['engine'], 'Crucible')
        self.assertNotIn('/slots', paths)
        self.assertIn('crucible_prompt_tokens_total', data['metrics'])
        self.assertEqual(infra.endpoint_status(data, 'llama.cpp'), 'ready')
        self.host.ingest('Inference', data, 5)
        view = self.ep.view(5, True)
        self.assertEqual(view['state'], 'ready')
        self.assertEqual(view['queued'], 1)
        self.assertEqual(view['requests_processing'], 2)
        self.assertEqual(view['n_ctx'], 393216)
        self.assertEqual([s['observed'] for s in view['slots']], [True, True, False, False])
        self.assertEqual([s['phase'] for s in view['slots']], ['busy', 'busy', 'idle', 'idle'])
        self.assertEqual(infra.slot_rates(dict(endpoints=[view])), (None, None))
        frame = deck.ANSI.sub('', '\n'.join(deck.render(self.monitor.snapshot(5), 140, 60,
                                                        {'infrastructure': True})))
        self.assertIn('2/4 busy', frame)
        self.assertIn('1 queued', frame)
        self.assertIn("context / 393'216", frame)
        stale = self.ep.view(21, True)
        self.assertEqual(stale['state'], 'stale')
        self.assertEqual(len(stale['slots']), 4)
        self.assertEqual(stale['slots'][0]['n_ctx'], 393216)
        self.assertIsNone(stale['slots'][0]['observed'])

    @staticmethod
    def crucible_turn_line():
        return ('2026-12-25T16:42:56+01:00 testhost worker[4150]: crucible_turn '
                '{"request_id": 118, "prompt_tokens": 135381, "cached_tokens": 123426, '
                '"prefill_tokens": 11955, "completion_tokens": 1013, "queue_s": 0.0001, '
                '"prefill_s": 6.9586, "decode_s": 12.3137, "ttft_s": 6.9753, "finish": "stop", '
                '"slot_context": 393216}')

    def test_crucible_journal_rates_and_turn_history_are_measured(self):
        journal = host_probe.CrucibleJournal()
        prefix = '2026-12-25T16:42:42+01:00 testhost worker[4150]: '
        lines = [
            prefix + 'crucible_prefill {"request_id": 118, "done": 131618, "total": 135381, '
                     '"chunk_rows": 4096, "elapsed_s": 4.7154}',
            prefix + 'crucible_prefill {"request_id": 118, "done": 135381, "total": 135381, '
                     '"chunk_rows": 3763, "elapsed_s": 6.9752}',
            prefix + 'crucible_decode {"request_id": 118, "completion_tokens": 73, "elapsed_s": 1.03, '
                     '"tok_s": 70.8738, "active_decoders": 1}',
            prefix + 'crucible_decode {"request_id": 118, "completion_tokens": 148, "elapsed_s": 2.0505, '
                     '"tok_s": 72.1759, "active_decoders": 1}',
        ]
        for index, line in enumerate(lines[:2]):
            journal.handle(line, now=100 + index)
        prefill_rate = journal.live[118]['prefill_rate']
        for index, line in enumerate(lines[2:], start=2):
            journal.handle(line, now=100 + index)
        live = journal.live[118]
        self.assertEqual(live['phase'], 'decode')
        self.assertAlmostEqual(prefill_rate, (135381 - 131618) / (6.9752 - 4.7154))
        self.assertAlmostEqual(live['decode_rate'], (148 - 73) / (2.0505 - 1.03))
        self.assertFalse(live['decode_exact'])
        record = journal.handle(self.crucible_turn_line(), now=110)
        self.assertIsNotNone(record)
        self.assertNotIn(118, journal.live)
        self.assertEqual(record['request'], 'r118')
        self.assertEqual(record['duration_ms'], 19289.0)
        row = infra.journal_row(record, time.monotonic())
        self.assertEqual((row['task'], row['slot'], row['input'], row['cached'], row['new'], row['output']),
                         (118, '–', 135381, 123426, 11955, 1013))
        self.assertEqual((row['ctx_end'], row['slot_context']), (136394, 393216))
        self.assertAlmostEqual(row['prefill_rate'], 11955 / 6.9586)
        self.assertAlmostEqual(row['decode_rate'], 1013 / 12.3137)
        self.assertEqual(row['engine_first_token_s'], 6.9753)
        self.assertTrue(row['prefill_exact'] and row['decode_exact'] and row['output_exact'])

    def test_crucible_request_rows_reach_leds_graphs_context_and_history(self):
        stamp, _, fields = host_probe.CrucibleJournal.parse(self.crucible_turn_line())
        record = host_probe.CrucibleJournal.turn_record(stamp, fields)
        record['instance'] = 4150
        now = time.monotonic()
        data = dict(
            engine='Crucible', crucible_engine=True, owner_pid=4150, health='ok', health_status=200,
            model_status=200, slots_status=404, metrics_status=200, models=['example-model'],
            crucible=dict(active=1, queued=0, sessions=4, context=393216),
            crucible_kv_pool=dict(
                supported=True, sample_age_s=0,
                tokens=dict(active_tokens=136394, cached_tokens=250000, free_tokens=6822, total_tokens=393216),
                sessions=dict(active_streams=1, max_streams=4, items=[dict(
                    id='req-118', prompt_tokens=135381, generated_tokens=148, age_s=2.0,
                    private_pages=2100, shared_prefix_pages=0, spilled_pages=0)]),
                segments=dict(allocated_segments=6, max_segments=10, pressure_state='normal')),
            crucible_live=[dict(request_id=118, phase='decode', decode_rate=73.5, age_s=0.2,
                                generated_tokens=148)],
            journal=[record])
        self.host.ingest('Inference', data, now)
        view = self.ep.view(now, True)
        self.assertTrue(view['request_mode'])
        active = next(s for s in view['slots'] if s.get('request_label') == 'req-118')
        self.assertIsNone(active['slot'])
        self.assertEqual((active['phase'], active['decode_rate'], active['occupancy']),
                         ('decode', 73.5, 135529))
        self.assertEqual(len(view['slots']), 4)
        self.assertTrue(all(s['id'] is None for s in view['slots'] if not s['observed']))
        self.assertEqual(infra.slot_rates(dict(endpoints=[view])), (73.5, 0.0))
        led = [deck.ANSI.sub('', row) for row in deck.host_led_rows(self.host.view(now), 140, False)]
        text = '\n'.join(led)
        self.assertIn('DECODE', text)
        self.assertIn('req-118', text)
        self.assertIn('~tok/s', text)
        expected_led = [deck.ANSI.sub('', row) for row in deck.led_number(73.5, deck.GREEN, False)]
        self.assertTrue(all(any(piece in row for row in led) for piece in expected_led))
        self.assertTrue(any(any(char in row for char in '█▀▄') for row in led))
        self.assertNotIn('#0', text)
        high = self.host.view(now)
        high['endpoints'][0]['slots'][0]['decode_rate'] = 12000
        high_led = [deck.ANSI.sub('', row) for row in deck.host_led_rows(high, 140, False)]
        self.assertFalse(any(any(char in row for char in '█▀▄') for row in high_led))
        stale = self.ep.view(now + 20, True)
        self.assertEqual(stale['state'], 'stale')
        self.assertEqual(stale['slots'][0]['request_label'], '—')
        self.assertIsNone(stale['slots'][0]['slot'])
        snap = self.monitor.snapshot(now)
        host_snap = next(host for host in snap['hosts'] if host['name'] == self.host.config['name'])
        self.assertEqual(host_snap['trend']['decode'][-1], 73.5)
        self.assertEqual(host_snap['trend']['prefill'][-1], 0.0)
        frame = deck.ANSI.sub('', '\n'.join(deck.render(snap, 140, 60, {'infrastructure': True})))
        self.assertIn('req-118', frame)
        self.assertIn('Shared KV pool', frame)
        self.assertIn('136', frame)
        row, = view['history']
        self.assertEqual((row['task'], row['input'], row['cached'], row['new'], row['output']),
                         (118, 135381, 123426, 11955, 1013))
        header, rows, source = deck.recent_table_rows(view['history'], 160, time.time() - now)
        self.assertEqual(source, 'journal')
        self.assertIn('118', '\n'.join(rows))

    def test_crucible_pool_export_is_numeric_and_request_safe(self):
        exported = host_probe.crucible_kv_pool({
            'timestamp_s': 1798213723.564, 'supported': True,
            'tokens': {'active_tokens': 249984, 'cached_tokens': 116352, 'free_tokens': 26880,
                       'total_tokens': 393216},
            'sessions': {'active_streams': 1, 'max_streams': 4, 'items': [{
                'id': 'req-136', 'state': 'decode', 'prompt_tokens': 248695, 'generated_tokens': 1227,
                'private_pages': 3906, 'shared_prefix_pages': 0, 'spilled_pages': 0, 'age_s': 19.23,
                'content': 'must not be exported'}]},
            'segments': {'allocated_segments': 6, 'max_segments': 10, 'pressure_state': 'normal',
                         'items': [{'id': 0, 'state': 'active', 'pages_total': 1024, 'pages_free': 0}]}})
        self.assertEqual(exported['sessions']['items'][0]['id'], 'req-136')
        self.assertEqual(exported['tokens']['active_tokens'], 249984)
        self.assertNotIn('must not be exported', json.dumps(exported))
        self.assertNotIn('content', exported['sessions']['items'][0])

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
        self.assertIn('Embeddings', line)
        self.assertNotIn('IDLE', text)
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
        labels = ('GPU', 'decode', 'prefill', 'CPU', 'Gufo I/O', 'NVMe read', 'NVMe write', 'RAM', 'GTT')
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


def apu_table(activity=0, read=0, write=0, socket_mw=5000, gfx_mhz=600, form=3, content=0, fclk_mhz=0, uclk_mhz=0,
              **limits):
    """An amdgpu gpu_metrics table as the kernel writes it (format 3.0 unless told otherwise); bandwidths wrap."""
    words = [0] * 130
    words[19], words[45], words[46], words[85] = activity, read % 65536, write % 65536, gfx_mhz
    words[89], words[91] = fclk_mhz, uclk_mhz
    words[54], words[55] = socket_mw & 0xFFFF, socket_mw >> 16
    for name, value in limits.items():
        index = host_probe.APU_LIMITS[name]
        words[index], words[index + 1] = value & 0xFFFF, value >> 16
    return struct.pack('<HBB130H', 264, form, content, *words)


class TransitionTests(unittest.TestCase):
    setUp = InfrastructureTests.setUp
    ports = dict(primary=18194, specialist=18199, gateway=18204)

    @staticmethod
    def records():
        # Two real finishes 1.145 and 0.486 seconds before the Gufo container exited.
        return [dict(request='r280', completed='2026-12-19T23:41:37.006881+01:00', status=200,
                     prompt_tokens=7120, cached_tokens=7100, generated_tokens=22, ttft_ms=154.1),
                dict(request='r281', completed='2026-12-19T23:41:37.665909+01:00', status=200,
                     prompt_tokens=174164, cached_tokens=174125, generated_tokens=69, ttft_ms=200.1)]

    def screen(self, now, width=120, height=64):
        return '\n'.join(deck.ANSI.sub('', s) for s in deck.render(self.monitor.snapshot(now), width, height))

    def test_gufo_completions_are_independent_of_poll_and_retirement(self):
        # Run the real stream worker synchronously, without sockets, threads, files or Podman.
        listing = 'LISTEN 0 512 127.0.0.1:18194 0.0.0.0:* users:(("gufo",pid=77,fd=9))'
        records = self.records()
        lines = [r['completed'] + ' [http] event=completed path=/v1/chat/completions ' +
                 ' '.join(f'{k}={v}' for k, v in r.items() if k != 'completed') for r in records]
        for condition in ('control', 'between polls', 'during poll', 'reader gone', 'owner gone'):
            with self.subTest(condition=condition):
                reader = unittest.mock.Mock(stdout=lines)
                reader.poll.return_value = None
                journal = host_probe.GufoJournal()
                journal.pid, journal.process = 77, reader
                journal.container = lambda pid: None
                sent = []
                owners = {18194: 'gufo'}
                with patch.object(host_probe, 'GufoJournal', return_value=journal), \
                     patch.object(host_probe, 'EngineLog'), \
                     patch.object(host_probe.GPUProcessSampler, 'sample', return_value=[]), \
                     patch.object(host_probe, 'port_owners', return_value=owners), \
                     patch.object(host_probe, 'hardware', return_value=({}, None)), \
                     patch.object(host_probe, 'listening', return_value=listing), \
                     patch.object(host_probe, 'print', side_effect=lambda line, **kw: sent.append(json.loads(line))), \
                     patch.object(threading, 'Thread') as thread, patch.object(time, 'sleep', side_effect=StopIteration):
                    with self.assertRaises(StopIteration):
                        host_probe.stream([self.ep.config])
                    worker = thread.call_args_list[0].kwargs
                    topic, config, retired = worker['args']
                    def wait(seconds):
                        if wait.called:
                            retired.set()
                            return
                        wait.called = True
                        journal.read(reader)
                        if condition == 'owner gone':
                            owners.clear()
                        if condition == 'between polls':
                            retired.set()
                        if condition == 'reader gone':
                            reader.poll.return_value = 0
                    wait.called = False
                    def poll(_):
                        if wait.called and condition == 'during poll':
                            retired.set()
                        return dict(slots=[])
                    with patch.object(retired, 'wait', side_effect=wait), patch.object(host_probe, 'poll_endpoint', poll):
                        worker['target'](topic, config, retired)
                packets = [data for event, data in sent if event == '!journal']
                self.assertEqual([p['journal'][0]['request'] for p in packets], ['r280', 'r281'])
                for packet in packets * 2:
                    self.host.ingest('!journal', packet, 1)
                self.assertEqual([r['task'] for r in self.ep.journal], [281, 280])
                self.assertIsNone(self.ep.at)     # no implicit API heartbeat

    def test_freezer_gateway_and_port_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'inventory.json'
            for ports in (None, dict(self.ports, primary=True), dict(self.ports, specialist=18194),
                          dict(self.ports, gateway=65536), self.ports):
                path.write_text(json.dumps(dict(hosts=[dict(name='A', ssh='a', hybrid=ports)])))
                if ports == self.ports:
                    self.assertEqual(infra.inventory(path)['hosts'][0]['hybrid'], self.ports)
                else:
                    with self.assertRaises(ValueError):
                        infra.inventory(path)
        pids = {18194: 11, 18199: 12, 18204: 13}
        owners = {18194: 'gufo', 18199: 'llama.cpp'}
        with patch.object(Path, 'is_dir', return_value=True), patch.object(Path, 'read_text') as read:
            read.side_effect = ['0::/test.slice', 'populated 1\nfrozen 1\n', 'MemAvailable: 4096 kB']
            data = host_probe.hybrid_sample(self.ports, pids, owners)
            self.assertEqual((data['primary'], data['specialist'], data['ram']), (11, 12, 4096*1024))
            self.assertTrue(data['frozen'])
            read.side_effect = FileNotFoundError
            self.assertIsNone(host_probe.hybrid_sample(self.ports, pids, owners))
            del pids[18204]
            self.assertIsNone(host_probe.hybrid_sample(self.ports, pids, owners))

    def test_same_id_different_instance(self):
        for instance in ('a', 'b', 'a'):
            self.ep.completed(self.records(), instance, 1)
        self.assertEqual(len(self.ep.journal), 4)

    def test_last_record_reaches_history_even_after_replacement(self):
        key = (18198, '127.0.0.1', 'gufo', 72)
        def discover(pid):
            target = key[:3] + (pid,)
            config = dict(name='gufo :18198', adapter='gufo', port=18198)
            self.host.ingest('!discovery', dict(available=True, listeners=[(target, config)]), pid)
        def finish(record):
            self.host.ingest('!journal', dict(endpoint=list(key), instance='A', port=18198,
                                               journal=[record]), 74)
        discover(72)
        finish(self.records()[0])
        discover(73)
        finish(self.records()[1])
        finish(self.records()[0])
        host = self.host.view(75)
        self.assertEqual([r['task'] for r in host['retired']], [281, 280])
        self.assertFalse(host['endpoints'][-1]['history'])
        screen = self.screen(75)
        self.assertIn('Past', screen)
        self.assertIn("174'164", screen)
        self.assertIn("7'120", screen)

    def test_same_listener_returning_needs_a_new_sample(self):
        key = (8080, '127.0.0.1', 'gufo', 72)
        listeners = [(key, dict(name='Server', adapter='gufo', port=8080))]
        self.host.ingest('!discovery', dict(available=True, listeners=listeners), 1)
        active = dict(self.sample, slots=[dict(id=i, id_task=17+i, n_ctx=4096, is_processing=i == 0)
                                          for i in range(2)])
        self.host.ingest(key, active, 1)
        self.host.ingest('!journal', dict(endpoint=key, instance='A', journal=self.records()), 1)
        self.host.ingest('!discovery', dict(available=True, listeners=[]), 2)
        self.assertEqual(len(self.host.view(2)['retired']), 2)
        self.host.ingest('!discovery', dict(available=True, listeners=listeners), 3)
        host = self.host.view(3)
        view = host['endpoints'][-1]
        self.assertEqual([s['observed'] for s in view['slots']], [None, None])
        self.assertEqual([r['task'] for r in view['history']], [281, 280])
        self.assertFalse(host['retired'])
        self.host.ingest(key, active, 4)
        self.assertEqual([s['observed'] for s in self.host.view(4)['endpoints'][-1]['slots']], [True, False])

    def test_journal_reattaches_when_the_same_owner_returns(self):
        journal = host_probe.GufoJournal()
        process = unittest.mock.Mock(stdout=[])
        process.poll.return_value = None
        with patch.object(journal, 'container', return_value='container'), \
             patch.object(host_probe.subprocess, 'Popen', return_value=process) as popen:
            for _ in range(2):
                self.assertEqual(journal.sample(73), [])
                journal.close()
            self.assertEqual(popen.call_count, 2)

    def test_no_busy_or_rate_while_api_missing(self):
        active = dict(self.sample, slots=[dict(id=0, id_task=17, n_ctx=4096, is_processing=True)])
        for error in (dict(model_status=None), dict(health_status=503), dict(health='ok', slots_status=404)):
            self.host.ingest('Inference', active, 1)
            self.host.ingest('Inference', error, 2)
            view = self.ep.view(2, True)
            self.assertIsNone(view['slots'][0]['observed'])
            self.assertEqual(view['rates'], {})
            self.assertNotIn('1/1 busy', self.screen(2))
            self.assertIn('—/1 busy', self.screen(2))

    def test_switch_needs_a_new_event_in_this_lock(self):
        tracker = host_probe.ProfileSwitch()
        old = dict(switching=True, lock_id=('11','127'), since='2026-12-06 00:15:19', target='old')
        now = time.mktime((2026,12,19,23,55,12,0,0,-1))
        self.assertIsNone(tracker.update(old, now)['target'])
        current = dict(old, since='2026-12-19 23:55:14', target='new')
        self.assertEqual(tracker.update(current, now+5)['target'], 'new')
        self.assertTrue(tracker.update(current, now+30)['switching'])
        self.assertFalse(tracker.update(dict(current, lock_id=('11','128')), now+31)['switching'])
        self.assertIsNone(tracker.update(dict(old, since='invalid'), now+32)['target'])

    def test_switch_log_gap_cannot_turn_an_old_event_into_a_new_one(self):
        tracker = host_probe.ProfileSwitch()
        held = dict(switching=True, lock_id=('11', '127'), since='2026-12-19 23:55:12', target='old')
        now = time.mktime((2026, 12, 19, 23, 55, 12, 0, 0, -1))
        for index, state in enumerate([held, dict(held, since=None, target=None), held]):
            self.assertFalse(tracker.update(state, now + index * .5)['switching'])

    def test_hybrid_without_logs_never_infers_readiness_from_a_listener(self):
        probe = host_probe.HybridProbe(self.ports, read_logs=False)
        with patch.object(host_probe, 'hybrid_sample', return_value=dict(frozen=True)), \
             patch.object(probe, 'gateway_sample') as gateway:
            data = probe.sample({}, {})
        gateway.assert_not_called()
        self.assertTrue(data['frozen'])
        self.assertEqual(data['state'], 'LOGS DISABLED')
        self.assertNotIn('active', data)


class PassiveHybridTests(unittest.TestCase):
    ports = dict(primary=18198, specialist=18199, gateway=18204)
    base = 1797720000000

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.logs = self.root / 'results'
        (self.logs / 'swift').mkdir(parents=True)
        (self.root / 'gateway.json').write_text(json.dumps(dict(port=18204, swift=18198, glimmer=18199,
                                                               slots=2, minRam=25150, minGtt=22400)))
        (self.logs / 'swift/ready.json').write_text('{"caps":[393216,393216]}')
        self.gateway = self.logs / 'gateway.jsonl'
        self.gateway.write_text(json.dumps(dict(event='listening', ms=self.base)) + '\n')
        self.run_log = host_probe.HybridRun(self.root, self.ports, 4096)
        self.run_log.read()

    def put(self, ms, event, key=3, **kw):
        if event == 'queued':
            kw.setdefault('kind', 'glimmer')
        self.run_log.event(dict(ms=self.base + ms, event=event, id=key, **kw))

    def packet(self, ms, frozen=False):
        return self.run_log.snapshot(self.base + ms, frozen)

    def test_duo_queue_freeze_reap_recovery_and_two_returns(self):
        self.put(68730, 'queued')
        self.put(68730, 'selected', queuedMs=0)
        self.put(69426, 'frozen')
        self.put(69736, 'spawn')
        self.put(69741, 'queued', 4, kind='swift')
        self.put(69910, 'queued', 5, kind='swift')
        data = self.packet(70000, True)
        self.assertEqual([p['elapsed'] for p in data['pending']], [259, 90])
        self.assertEqual(data['caps'], [393216, 393216])
        self.assertEqual(data['active'][0]['phase'], 'spawn')
        self.put(91402, 'ready')
        self.put(91403, 'glimmer')
        log = self.logs / 'glimmer-3.log'
        log.write_text('slot launch_slot_: id 0 | task 1 | processing task, is_child = 0\n')
        self.run_log.read()
        self.assertEqual(self.packet(92000, True)['active'][0]['engine_phase'], 'inference')
        with log.open('a') as f:
            for phase, count, ms, rate in [('prompt eval', 398, 2197.49, 181.12), ('eval', 90, 1863.16, 47.77),
                                           ('total', 488, 4060.65, 0)]:
                f.write(f'print_timing: id 0 | task 1 | {phase} time = {ms} ms / {count} tokens '
                        f'(  1 ms per token, {rate} tokens per second)\n')
        self.put(95472, 'unloading')
        self.assertFalse(self.packet(95500, True)['active'][0]['reaped'])
        self.put(95914, 'reaped')
        self.assertTrue(self.packet(96000, True)['active'][0]['reaped'])
        self.put(96003, 'thawed')
        self.put(96003, 'recovering')
        self.assertEqual(self.packet(96200)['state'], 'RECOVERING')
        self.put(96533, 'recovered')
        self.put(96533, 'end', status=200, totalMs=27803)
        for key, wait in [(4, 26792), (5, 26623)]:
            self.put(96533, 'selected', key, queuedMs=wait)
            self.put(96533, 'swift', key)
        packet = self.packet(96700)
        self.assertEqual([p['queuedMs'] for p in packet['active']], [26792, 26623])
        self.assertFalse(packet['pending'])
        self.put(97006, 'end', 4, status=200, totalMs=27265)
        self.put(97666, 'end', 5, status=200, totalMs=27756)
        (self.logs / 'swift/server.log').write_text(
            self.swift('r281', 1129, 174125, 39, 200.1) + self.swift('r280', 469.2, 7100, 20, 154.1))
        self.run_log.read()
        packet = self.packet(98000)
        a, b, g = packet['rows']
        self.assertEqual([a['id'], b['id'], g['id']], [5, 4, 3])
        self.assertEqual([a['engine']['cached_tokens'], b['engine']['cached_tokens']], [174125, 7100])
        self.assertEqual([a['engine']['ttft_ms'], b['engine']['ttft_ms']], [200.1, 154.1])
        self.assertTrue(a['inferred'] and b['inferred'])
        self.assertEqual((g['load'], g['pause'], g['forward'], g['unload'], g['resume']),
                         (21666, 26577, 4069, 442, 530))
        self.assertEqual((g['engine']['prompt_tokens'], g['engine']['generated_tokens'], g['engine']['decode_tps']),
                         (398, 90, 47.77))
        self.assertNotIn('rows', self.packet(99000))
        view = infra.HybridHistory()
        view.sample(packet, 1)
        for width in (80, 100, 120, 160):
            for jobs in (False, True):
                frame = deck.Frame()
                if jobs:
                    deck.hybrid_journal(frame, view.view(2, True), 0, width)
                else:
                    deck.hybrid_panel(frame, view.view(2, True), width)
                lines = frame.lines(width, 28)
                self.assertTrue(all(deck.visible(line) == width for line in lines))
                text = '\n'.join(lines)
                for value in ("174'125", "7'100", '26.623s', '26.792s', '21.666s', '26.577s', 'reaped'):
                    self.assertIn(value, text)
                self.assertNotIn('busy', text)

    @staticmethod
    def swift(request, duration, cached, fresh, ttft, mode='live'):
        return (f'2026-12-19 22:41:37 [INFO] [http] request={request} event=completed method=POST '
                f'path=/v1/chat/completions status=200 duration_ms={duration} ttft_ms={ttft} '
                f'cache=memory cache_reuse={mode} cached_tokens={cached} prefill_tokens={fresh} '
                f'prompt_tokens={cached+fresh} generated_tokens=22 body=never_export\n')

    def test_explicit_cache_mode_and_ambiguous_completions(self):
        for mode, cached, expected in [('ram', 2048, 'ram'), ('disk', 200, 'disk'), ('live', 200, 'live'),
                                       ('none', 0, 'prefill'), ('none', 5, None), ('?', 10, None)]:
            row = host_probe.swift_completion(self.swift('r4', 12, cached, 40, 90, mode).encode())
            self.assertEqual(row['reuse'], expected)
            self.assertNotIn('never_export', str(row))
        for key in (4, 5):
            self.put(97000, 'queued', key, kind='swift')
            self.put(97000, 'selected', key, queuedMs=0)
            self.put(97000, 'swift', key)
            self.put(97500, 'end', key, status=200)
        (self.logs / 'swift/server.log').write_text(self.swift('r1', 499, 2048, 40, 100))
        self.run_log.read()
        data = self.packet(98000)
        self.assertTrue(all('engine' not in row for row in data['rows']))
        self.assertEqual(data['unmatched'][0]['request'], 'r1')

    def test_admission_failure_cancel_and_partial_gateway_lines(self):
        for key in (62, 69, 73, 100):
            self.put(10, 'queued', key)
            self.put(20, 'selected', key, queuedMs=10)
            self.put(20, 'draining', key)
            if key == 62:
                self.put(30, 'shortfall', key, ram=24586, freeGtt=23811, polls=124)
            if key in (69, 73):
                self.put(30, 'freezing', key)
                if key == 73:
                    self.put(40, 'frozen', key)
                    self.put(50, 'spawn', key)
                    self.put(100, 'reaped', key)
                self.put(110, 'thawed', key)
                self.put(120, 'recovered', key)
            self.put(120, 'rejected', key, reason='client_disconnected' if key == 73 else 'insufficient_memory')
            self.put(120, 'end', key, status=499 if key == 73 else 503)
        self.put(140, 'queued', 101)
        self.put(240, 'rejected', 101, reason='queue_timeout')
        with self.gateway.open('a') as f:
            f.write('{"event":"queued","kind":"swift","id":102,')
        self.run_log.read()
        data = self.packet(250)
        self.assertFalse(data['pending'])
        rows = {r['id']: r for r in data['rows']}
        self.assertEqual(rows[62]['ram_missing'], 564)
        self.assertNotIn('pause', rows[69])
        self.assertNotIn('load', rows[73])
        self.assertEqual(rows[73]['pause'], 70)
        self.assertEqual(rows[100]['stage'], 'draining')
        self.assertNotIn('ram_missing', rows[100])
        self.assertEqual(rows[101]['wait_until_rejected'], 100)
        self.assertNotIn('status', rows[101])
        with self.gateway.open('a') as f:
            f.write('"ms":1797720000270}\n')
        self.run_log.read()
        self.assertEqual(self.packet(300)['pending'][0]['id'], 102)

    def test_memory_window_reset_and_rotated_file(self):
        self.put(0, 'queued')
        self.put(2200, 'end', status=200)
        log = self.logs / 'node.jsonl'
        samples = [dict(ms=self.base + i*1000, mono_ns=i*10**9, MemAvailable=25000-i*1000,
                        pswpin=i*256, pswpout=i*512, psi_some_us=10000*i, psi_full_us=5000*i) for i in range(4)]
        log.write_text(''.join(json.dumps(s)+'\n' for s in samples))
        self.run_log.read()
        data = self.packet(3000)
        row = data['rows'][0]
        self.assertEqual(row['low'], 23000)
        self.assertEqual((row['memory']['swap_in_mib'], row['memory']['swap_out_mib']), (2, 4))
        self.assertEqual((row['memory']['some_pct'], row['memory']['full_pct']), (1, .5))
        self.assertFalse(self.packet(8000)['memory'])
        self.assertNotIn('swap_out_mib', host_probe.memory_change(samples[1], dict(samples[2], pswpout=0), 4096))
        log.write_text(json.dumps(samples[-1])+'\n')
        self.run_log.read()
        self.run_log.read()
        self.assertEqual(self.run_log.finished()[0][0]['low'], 23000)
        self.assertFalse(self.packet(3100)['change'])


    def test_reconnect_replay_incarnation_and_stale(self):
        self.put(12, 'queued')
        self.put(150, 'end', status=499)
        packet = self.packet(200)
        history = infra.HybridHistory()
        history.sample(packet, 1)
        history.reset()
        history.sample(packet, 5)
        self.assertIsNone(history.view(10, True)['live'])
        self.assertEqual(len(history.view(10, False)['rows']), 1)
        history.sample(dict(packet, run=self.base+300), 10)
        self.assertEqual(len(history.view(10, True)['rows']), 2)

    def test_last_completion_between_ticks_and_archive_not_live(self):
        probe = host_probe.HybridProbe(self.ports)
        probe.reader = self.run_log
        self.put(0, 'queued')
        self.put(1, 'selected', queuedMs=1)
        self.put(100, 'frozen')
        self.put(200, 'thawed')
        self.put(500, 'recovered')
        with self.gateway.open('a') as f:
            f.write(json.dumps(dict(ms=self.base+501, event='end', status=200, id=3))+'\n')
        history = infra.HybridHistory()
        history.sample(self.packet(150, True), 1)
        history.sample(probe.sample({}, {}), 2)
        view = history.view(2, True)
        self.assertEqual(view['rows'][0]['pause'], 100)
        self.assertEqual(view['live']['state'], 'NO LISTENER')
        self.assertNotIn('active', view['live'])
        self.assertEqual(view['rows'][0]['resume'], 300)
        self.assertNotIn('low', view['rows'][0])

    def test_memory_pressure_without_gateway_and_consistent_bar(self):
        (self.root / 'pressure').mkdir()
        (self.root / 'meminfo').write_text('MemAvailable:   8192 kB\nSwapFree: 4096 kB\n')
        (self.root / 'vmstat').write_text('pswpin 0\npswpout 0\n')
        (self.root / 'pressure/memory').write_text('some avg10=0 total=0\nfull avg10=0 total=0\n')
        proc = host_probe.MemoryPressure(self.root, 4096)
        with patch.object(time, 'time', side_effect=[1,2]), patch.object(time, 'monotonic_ns', side_effect=[0,10**9]):
            proc.sample()
            (self.root / 'vmstat').write_text('pswpin 0\npswpout 256\n')
            (self.root / 'pressure/memory').write_text('some avg10=1 total=10000\nfull avg10=1 total=2000\n')
            point, change = proc.sample()
        self.assertEqual((point['MemAvailable'], point['SwapFree']), (8,4))
        self.assertEqual((change['swap_out_mib'], change['some_pct'], change['full_pct']), (1,1,.2))
        host = dict(name='A', hardware=dict(ram_available=3), hybrid=dict(passive=True,live=dict(memory=point)))
        infra.HostTrends().annotate([host], 2)
        self.assertEqual(host['hardware']['ram_available'], host['trend']['available'][-1]*2**20)

    def test_archive_is_history_only_and_mismatched_run_is_rejected(self):
        probe = host_probe.HybridProbe(self.ports)
        with self.gateway.open('a') as f:
            for name, extra in [('queued', dict(kind='swift')), ('end', dict(status=200))]:
                f.write(json.dumps(dict(ms=self.base, event=name, id=4, **extra))+'\n')
        data = probe.archive(self.root)
        self.assertEqual(data['rows'][0]['id'], 4)
        self.assertNotIn('active', data)
        self.assertIsNone(host_probe.HybridProbe(dict(self.ports, gateway=18244)).archive(self.root))
        h = infra.RemoteHost(dict(name='X', ssh='x', endpoints=[], hybrid=self.ports), None, None)
        h.ingest('!history', data, 4)
        snap = h.view(4)['hybrid']
        self.assertIsNone(snap['live'])
        self.assertEqual(len(snap['rows']), 1)

    def test_passive_mode_never_creates_workers_or_client_checks(self):
        path = self.root / 'inventory.json'
        ep = dict(name='primary', port=18198, adapter='gufo', client_url='http://127.0.0.1:18204/v1/chat/completions')
        path.write_text(json.dumps(dict(local='BOX', hosts=[
            dict(name='A', ssh='a', hybrid=self.ports, endpoints=[ep]), dict(name='B', ssh='b', endpoints=[ep])])))
        opts = deck.parse_options(['--infrastructure', str(path), '--hybrid-only', '--llamacpp-url',
                                   'http://127.0.0.1:18204'], saved_inventory=True)
        monitor = deck.Monitor(opts)
        self.assertFalse(monitor.sources)
        self.assertFalse(monitor.local_probe)
        host, = monitor.hosts
        self.assertFalse(host.clients)
        self.assertFalse(host.probe_options()['endpoints'])
        self.assertFalse(host.probe_options()['discover'])
        listing = 'LISTEN 0 512 127.0.0.1:18198 0.0.0.0:* users:(("gufo",pid=77,fd=9))'
        with patch.object(host_probe, 'hardware', return_value=({}, None)), \
             patch.object(host_probe, 'listening', return_value=listing), patch.object(host_probe, 'print'), \
             patch.object(threading, 'Thread') as thread, patch.object(time, 'sleep', side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                host_probe.stream([ep], discover=True, hybrid=self.ports)
            self.assertEqual([call.kwargs['target'].__name__ for call in thread.call_args_list], ['second_loop'])


class MemoryFlowTests(unittest.TestCase):
    """DRAM bandwidth and limit residency of an AMD APU (probe), and their two rows in the overview."""

    def feed(self, reader, start, seconds, read, activity, write=0, step=0.1, **limits):
        """Readings every `step` s; `read` is the true MB/s at the end, reached linearly from the last true value."""
        count = round(seconds / step)
        first = getattr(self, 'true_read', read)
        for index in range(1, count + 1):
            self.true_read = first + (read - first) * index / count
            counters = {name: round(self.counters.get(name, 0) + rate * step * index)
                        for name, rate in limits.items()}
            reader.add(start + index * step, apu_table(activity, round(self.true_read), write, **counters))
        for name, rate in limits.items():
            self.counters[name] = round(self.counters.get(name, 0) + rate * seconds)
        return start + seconds

    def setUp(self):
        self.counters = {}

    def test_gpu_metrics_table_is_read_only_in_format_3_0(self):
        fields = host_probe.parse_gpu_metrics(apu_table(97, 31245, 3654, socket_mw=85011, gfx_mhz=2620, sppt=70000))
        self.assertEqual((fields['activity'], fields['read'], fields['write']), (97, 31245, 3654))
        self.assertEqual((fields['socket_mw'], fields['gfx_mhz'], fields['limits']['sppt']), (85011, 2620, 70000))
        self.assertEqual(set(fields['limits']), set(host_probe.APU_LIMITS))
        self.assertEqual((fields['fclk_mhz'], fields['uclk_mhz']), (0, 0))         # a table that does not fill them
        clocks = host_probe.parse_gpu_metrics(apu_table(97, 31245, fclk_mhz=1685, uclk_mhz=1000))
        self.assertEqual((clocks['fclk_mhz'], clocks['uclk_mhz'], clocks['gfx_mhz']), (1685, 1000, 600))
        self.assertIsNone(host_probe.parse_gpu_metrics(apu_table(form=2, content=4)))     # older APUs: other layout
        self.assertIsNone(host_probe.parse_gpu_metrics(apu_table(form=1, content=3)))     # discrete GPUs
        self.assertIsNone(host_probe.parse_gpu_metrics(apu_table()[:100]))
        self.assertIsNone(host_probe.parse_gpu_metrics(b''))
        unreported = host_probe.parse_gpu_metrics(struct.pack('<HBB', 264, 3, 0) + b'\xff' * 260)
        self.assertEqual((unreported['activity'], unreported['read'], unreported['limits']['spl']), (None, None, None))
        self.assertEqual((unreported['fclk_mhz'], unreported['uclk_mhz']), (None, None))
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp, 'old'), Path(tmp, 'new')
            for dev, form in ((old, 2), (new, 3)):
                dev.mkdir()
                (dev / 'gpu_metrics').write_bytes(apu_table(form=form))
            self.assertIsNone(host_probe.apu_metrics([old, Path(tmp, 'absent')]))
            self.assertEqual(host_probe.apu_metrics([old, new]).path, new / 'gpu_metrics')

    def test_wrapping_bandwidth_is_followed_from_an_idle_second(self):
        reader = host_probe.ApuMetrics(None)
        now = self.feed(reader, 0.0, 1.2, 1500, activity=0)             # an idle second: the zero point
        self.assertEqual(reader.take()['read'], 1500)
        now = self.feed(reader, now, 2.0, 170000, activity=97, write=4500)   # two wraps on the way up
        sample = reader.take()
        self.assertEqual((sample['read'], sample['write'], sample['state']), (170000, 4500, 'ok'))
        self.assertEqual(sample['readings'], 20)
        now = self.feed(reader, now, 1.0, 52000, activity=60)           # and back down through both
        self.assertEqual(reader.take()['read'], 52000)
        self.feed(reader, now, 2.0, 900, activity=0)
        self.assertEqual((reader.take()['read'], reader.healed), (900, 0))   # the next idle second agrees

    def test_bandwidth_is_unknown_until_the_gpu_has_idled(self):
        reader = host_probe.ApuMetrics(None)
        now = self.feed(reader, 0.0, 3.0, 143000, activity=96)          # the probe starts while the engine decodes
        sample = reader.take()
        self.assertEqual((sample['read'], sample['write'], sample['state']), (None, None, 'zero point'))
        now = self.feed(reader, now, 0.8, 2000, activity=1)             # idle, but not yet for a whole second
        self.assertEqual(reader.take()['state'], 'zero point')
        self.feed(reader, now, 0.4, 2000, activity=1)
        self.assertEqual((reader.take()['read'], reader.take()['state']), (2000, 'ok'))

    def test_a_late_reading_leaves_the_bandwidth_unknown_until_the_next_idle_second(self):
        reader = host_probe.ApuMetrics(None)
        now = self.feed(reader, 0.0, 1.2, 1500, activity=0)
        now = self.feed(reader, now, 2.0, 170000, activity=97, sppt=1000)
        self.assertEqual(reader.take()['read'], 170000)
        self.counters['sppt'] += 300                                    # the limit held on in the meantime
        now = self.feed(reader, now + 0.3, 0.6, 170000, activity=97, sppt=1000)   # 0.4 s without a reading
        late = reader.take()
        self.assertEqual((late['read'], late['write'], late['state']), (None, None, 'gap'))
        self.assertEqual(late['gap'], 0.4)                              # how long the chain went without a reading
        self.assertEqual(late['limits']['sppt'], 100.0)                 # cumulative counters lose nothing
        now = self.feed(reader, now, 2.0, 150000, activity=97, sppt=1000)
        self.assertEqual((reader.take()['read'], reader.take()['state']), (None, 'gap'))   # not guessed, not resumed
        now = self.feed(reader, now + 1.9, 0.5, 150000, activity=97)    # a longer gap while the chain is broken
        self.assertEqual((reader.take()['state'], reader.take()['gap']), ('gap', 0.4))     # the one that broke it
        now = self.feed(reader, now, 1.5, 1200, activity=0)
        healed = reader.take()
        self.assertEqual((healed['read'], healed['state'], healed['gap']), (1200, 'ok', None))
        now = self.feed(reader, now, 1.0, 150000, activity=97)
        now = self.feed(reader, now + 2.4, 0.3, 150000, activity=97)    # the next break names its own length
        self.assertEqual((reader.take()['state'], reader.take()['gap']), ('gap', 2.5))
        reader.add(now + 9.0, None)                                     # the table became unreadable
        self.assertEqual(reader.take(), dict(read=None, write=None, state='no reading', gap=None, limits=None,
                                             watts=None, gfx_mhz=None, fclk_mhz=None, uclk_mhz=None, readings=0))

    def test_a_reading_that_fails_breaks_the_chain_without_a_length(self):
        reader = host_probe.ApuMetrics(None)
        now = self.feed(reader, 0.0, 1.2, 1500, activity=0)
        now = self.feed(reader, now, 1.0, 170000, activity=97)
        reader.add(now + 0.1, b'')                                      # on time, but not a table
        now = self.feed(reader, now + 0.1, 1.0, 170000, activity=97)
        sample = reader.take()
        self.assertEqual((sample['read'], sample['state'], sample['gap']), (None, 'gap', None))

    def test_a_reader_that_cannot_run_for_a_moment_reports_the_length_of_the_gap(self):
        # The late reading made, not injected: the probe's reader thread runs on its real clock against a table that
        # stands for a decode at 150 GB/s, and another thread keeps the interpreter for about half a second (a
        # single call that does not give it up). The reader's next reading is late by that much.
        class Table:
            @staticmethod
            def read_bytes():
                return apu_table(97, 150000, 4500, uclk_mhz=1000, fclk_mhz=1685)
        reader, stop = host_probe.ApuMetrics(Table()), threading.Event()
        reader.true = dict(read=150000, write=4500)                     # as after an idle second: the chain is known
        thread = threading.Thread(target=reader.run, args=(stop,), daemon=True)
        thread.start()
        try:
            time.sleep(0.45)
            self.assertEqual(reader.take()['state'], 'ok')
            # Python 3.12 on Windows can complete calibration within one
            # monotonic clock tick. Bound the workload even for a zero delta.
            count, started = 2_000_000, time.perf_counter()
            sum(range(count))
            count = int(count * 0.5 / max(time.perf_counter() - started, .005))
            started = time.monotonic()
            sum(range(count))                                           # holds the interpreter: no reading meanwhile
            held = time.monotonic() - started
            time.sleep(0.35)
        finally:
            stop.set()
            thread.join(2)
        sample = reader.take()
        if held <= host_probe.GPU_METRICS_GAP + 0.1:
            self.skipTest(f'the interpreter was held for {held:.2f} s only')
        self.assertEqual((sample['read'], sample['state']), (None, 'gap'))
        self.assertTrue(held - 0.02 <= sample['gap'] <= held + 0.25, (held, sample['gap']))

    def test_limit_share_is_the_counters_advance_over_the_time_measured(self):
        reader = host_probe.ApuMetrics(None)
        now = self.feed(reader, 0.0, 1.0, 1000, activity=0, sppt=0, fppt=0)
        self.assertIsNone(reader.take()['limits'])                      # one reading is no advance
        now = self.feed(reader, now, 1.0, 1000, activity=90, sppt=1000, fppt=220)
        sample = reader.take()
        self.assertEqual((sample['limits']['sppt'], sample['limits']['fppt'], sample['limits']['spl']), (100.0, 22.0, 0.0))
        self.assertEqual((sample['watts'], sample['gfx_mhz']), (5.0, 600))
        now = self.feed(reader, now, 2.0, 1000, activity=90, sppt=500)  # two seconds between two questions
        self.assertEqual(reader.take()['limits']['sppt'], 50.0)
        self.counters['sppt'] = 10                                      # the counter started again
        now = self.feed(reader, now, 1.0, 1000, activity=90, sppt=0)
        self.assertIsNone(reader.take()['limits']['sppt'])
        self.feed(reader, now, 1.0, 1000, activity=90, sppt=5000)       # faster than time: not milliseconds
        self.assertIsNone(reader.take()['limits']['sppt'])

    def replay(self, drop=()):
        """The recorded readings through the reader, asked once per recorded second: (second, sample) pairs."""
        data = json.loads((Path(__file__).parent / 'tests' / 'fixtures' / 'apu-gpu-metrics-10hz.json').read_text())
        fields = data['fields']
        reader, samples, second = host_probe.ApuMetrics(None), [], 0
        for index, values in enumerate(data['rows']):
            row = dict(zip(fields, values))
            if index in drop:
                continue
            if int(row['t']) > second:
                samples.append((second, reader.take()))
                second = int(row['t'])
            reader.add(row['t'], apu_table(row['activity'], row['read'], row['write'], row['socket_mw'], row['gfx_mhz'],
                                           **{name: row[name] for name in fields[6:]}))
        return reader, samples

    def test_recorded_inference_load_is_followed_without_a_wrong_wrap(self):
        reader, samples = self.replay()
        known = [(second, sample) for second, sample in samples if sample['read'] is not None]
        first = known[0][0]
        self.assertTrue(30 <= first <= 34, first)                       # started under load: unknown until the idle
        self.assertTrue(all(s['state'] == 'zero point' for second, s in samples if second < first))
        self.assertEqual(len(known), len(samples) - first)              # ten readings per second: never lost again
        peak = max(sample['read'] for _, sample in known)
        self.assertTrue(160000 <= peak <= 180000, peak)                 # a request's first seconds, above 100 W
        self.assertEqual(reader.healed, 0)                              # the idle second at the end found no error
        self.assertTrue(samples[-1][1]['read'] < 5000)
        boost = [sample for second, sample in samples if 37 <= second <= 40]       # a request after an idle
        self.assertTrue(all(sample['limits']['sppt'] < 1 and sample['watts'] > 90 for sample in boost))
        held = [sample for second, sample in samples if 43 <= second <= 49]         # then the slow limit holds
        self.assertTrue(all(sample['limits']['sppt'] >= 99 and 85 <= sample['watts'] < 93 for sample in held))
        self.assertTrue(all(share is not None and 0 <= share <= 100 for second, sample in samples if second
                            for share in sample['limits'].values()))

    def test_recorded_load_with_lost_readings_stays_unknown_until_it_idles(self):
        reader, samples = self.replay(drop=range(600, 604))             # 0.4 s without a reading at second 60
        states = {second: sample['state'] for second, sample in samples}
        self.assertEqual((states[58], states[60], states[100], states[126]), ('ok', 'gap', 'gap', 'gap'))
        self.assertTrue(all(sample['read'] is None for second, sample in samples if 60 <= second <= 126))
        self.assertEqual(samples[-1][1]['state'], 'ok')                 # idle from second 127 on
        self.assertTrue(all(sample['limits'] is not None for second, sample in samples if second >= 1))

    def host(self, apu='ok', slots=({'activity': 'decode', 'observed': True, 'decode_rate': 105.0},), processes=1,
             gap=None, clocks=None, **more):
        """A Linux host's view as RemoteHost builds it, with the probe's APU reading of this second. `clocks` is
        (memory, fabric) in MHz for a table that reports them."""
        reading = dict(read=143000, write=4500, state='ok', watts=85.0, gfx_mhz=2620, readings=10,
                       limits=dict(prochot=0.0, spl=0.0, fppt=3.0, sppt=100.0, thm_core=0.0, thm_gfx=0.0, thm_soc=0.0))
        if apu != 'ok':
            reading.update(read=None, write=None, state=apu, gap=gap)
        if clocks:
            reading.update(uclk_mhz=clocks[0], fclk_mhz=clocks[1])
        gpu = dict(name='AMD Radeon 8060S Graphics', util=96, temp=61, watts=80.0, gtt_used=20 * 2**30,
                   gtt_total=56 * 2**30, vram_used=2 * 2**30, vram_total=2 * 2**30)
        hardware = dict(ram_total=60 * 2**30, ram_available=20 * 2**30, cpu=4.0, gpus=[gpu],
                        gpu_processes=[dict(pid=100 + i, name='engine', activity='active') for i in range(processes)])
        host = dict(name='GPUBOX', platform='Linux', state='', age=0.5, unified_memory=True, hardware=hardware,
                    second=dict(cpu=4.0, gpu_util=[96], apu=reading), second_age=0.3, apu_seen=True,
                    dram_ceiling=242, endpoints=[dict(slots=[dict(slot) for slot in slots])])
        host.update(more)
        return host

    def run_seconds(self, trends, seconds, start=0, **host):
        for second in range(start, start + seconds):
            view = self.host(**host)
            trends.annotate([view], second)
        return view

    def rows(self, host, width=130):
        host = dict(host, endpoints=[])
        plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(dict(now=9.0, wall_offset=0.0, hosts=[host]),
                                                                       width, 40, {}))).splitlines()
        return {line[2:13].strip(): (index, line) for index, line in enumerate(plain) if line[2:13].strip()}

    def test_bytes_per_token_needs_five_seconds_of_nothing_but_decode(self):
        trends = infra.HostTrends()
        self.assertEqual(self.run_seconds(trends, 4)['flow']['per_token'],
                         dict(value=None, decoding=None, why=None, window=infra.PER_TOKEN_WINDOW))
        per_token = self.run_seconds(trends, 1, 4)['flow']['per_token']
        self.assertAlmostEqual(per_token['value'], 143 / 105, places=3)
        self.assertEqual((per_token['decoding'], per_token['why']), ((1, 1), None))
        two = [{'activity': 'decode', 'observed': True, 'decode_rate': 70.0}] * 2
        mixed = self.run_seconds(trends, 1, 5, slots=two)['flow']['per_token']
        self.assertEqual(mixed['decoding'], (1, 2))                     # the window spans one and two requests
        both = self.run_seconds(trends, 4, 6, slots=two)['flow']['per_token']
        self.assertAlmostEqual(both['value'], 143 / 140, places=3)      # per token of both requests together
        self.assertEqual(both['decoding'], (2, 2))
        prefill = [two[0], {'activity': 'prefill', 'observed': True, 'prefill_rate': None}]
        self.assertEqual(self.run_seconds(trends, 1, 10, slots=prefill)['flow']['per_token'],
                         dict(value=None, decoding=(1, 2), why='prefill', window=infra.PER_TOKEN_WINDOW))    # its reads are not decode's
        self.assertEqual(self.run_seconds(trends, 4, 11)['flow']['per_token']['why'], 'prefill')   # still in the window
        self.assertIsNotNone(self.run_seconds(trends, 1, 15)['flow']['per_token']['value'])
        assigned = [two[0], {'activity': 'assigned', 'observed': True}]
        self.assertEqual(self.run_seconds(trends, 1, 16, slots=assigned)['flow']['per_token']['why'], 'other request')
        trends = infra.HostTrends()
        self.assertEqual(self.run_seconds(trends, 5, processes=2)['flow']['per_token']['why'], 'other GPU work')
        trends = infra.HostTrends()
        self.run_seconds(trends, 4)
        self.assertEqual(self.run_seconds(trends, 1, 4, apu='gap')['flow']['per_token']['why'], 'bandwidth unknown')
        trends = infra.HostTrends()
        idle = [{'activity': 'idle', 'observed': False}]
        self.assertEqual(self.run_seconds(trends, 6, slots=idle)['flow']['per_token'],
                         dict(value=None, decoding=None, why=None, window=infra.PER_TOKEN_WINDOW))  # nothing decodes
        trends = infra.HostTrends()
        starting = [{'activity': 'decode', 'observed': True, 'decode_rate': None}]
        self.assertEqual(self.run_seconds(trends, 6, slots=starting)['flow']['per_token'],
                         dict(value=None, decoding=(1, 1), why=None, window=infra.PER_TOKEN_WINDOW))  # no rate yet

    def test_memory_and_limit_rows_stand_under_decode_on_the_same_seconds(self):
        trends = infra.HostTrends()
        rows = self.rows(self.run_seconds(trends, 8))
        labels = ('GPU', 'decode', 'prefill', 'DRAM', 'limit', 'CPU', 'RAM', 'GTT')
        self.assertEqual([label for label in rows if label in labels], list(labels))
        self.assertEqual([rows[label][0] - rows['GPU'][0] for label in labels[:6]], [0, 1, 2, 3, 4, 5])
        dram, limit = rows['DRAM'][1], rows['limit'][1]
        self.assertEqual(dram.split()[1:3], ['143', 'GB/s'])
        self.assertTrue(dram.rstrip().endswith(' 59% of 242   write  4.5    1.36 GB/tok (5 s)'))
        self.assertEqual(limit.split()[1], '100%')
        self.assertIn('SoC power (sPPT)   GFX 2.62 GHz', limit)
        self.assertIn('SoC 85.0 W', rows['GPU'][1])                     # the second's reading, not the 3-s sample
        graph = slice(26, 42)
        for label in ('GPU', 'decode', 'DRAM', 'limit', 'CPU'):
            line = rows[label][1]
            self.assertTrue(line[23] != ' ' and line[24:26] == '  ', label)        # values end in one column
            self.assertEqual(len(line[graph].strip()), 8, label)                    # eight seconds, the same cells
        self.assertEqual(dram[graph].strip(), '▅' * 8)                 # 143 of 242: the scale is the ceiling
        view = dict(self.run_seconds(trends, 1, 8), endpoints=[])
        for width in (80, 110, 140):                                    # details are cut, never wrapped
            lines = deck.infrastructure_frame(dict(now=9.0, wall_offset=0.0, hosts=[view]), width, 40, {})
            self.assertEqual({deck.visible(line) for line in lines}, {width})
        two = self.rows(self.run_seconds(trends, 5, 9, slots=[{'activity': 'decode', 'observed': True,
                                                                'decode_rate': 70.0}] * 2))
        self.assertIn('1.02 GB/tok (5 s, 2 decoding)', two['DRAM'][1])
        without = self.rows(self.run_seconds(trends, 1, 14, dram_ceiling=None))
        self.assertIn('peak 143   write  4.5', without['DRAM'][1])      # no ceiling configured: against the peak seen

    def test_the_per_token_figure_names_its_five_seconds_and_fits_100_columns(self):
        # The `now` values are the last second's, the figure covers five: it says so, in a window of 100 columns too.
        trends = infra.HostTrends()

        def dram(view):
            return self.rows(view, width=100)['DRAM'][1].rstrip()
        self.assertTrue(dram(self.run_seconds(trends, 5)).endswith('   1.36 GB/tok (5 s)'))
        two = [{'activity': 'decode', 'observed': True, 'decode_rate': 70.0}] * 2
        mixed = dram(self.run_seconds(trends, 1, 5, slots=two))
        self.assertTrue(mixed.endswith(' GB/tok (5 s, 1–2 decoding)'))          # the longest form, not cut
        self.assertLessEqual(len(mixed), 100)
        self.assertTrue(dram(self.run_seconds(trends, 4, 6, slots=two)).endswith('   1.02 GB/tok (5 s, 2 decoding)'))
        # Without a figure the reason stands alone: there is nothing the five seconds would describe.
        prefill = [two[0], {'activity': 'prefill', 'observed': True, 'prefill_rate': None}]
        self.assertTrue(dram(self.run_seconds(trends, 1, 10, slots=prefill)).endswith('       — GB/tok (prefill)'))
        self.assertEqual(deck.per_token_text(dict(value=1.5, decoding=(1, 1), why=None)).strip(), '1.50 GB/tok')

    def test_frames_between_two_seconds_draw_the_limit_of_the_second_shown(self):
        # The window draws several frames per second. Within a second the reading can fall to 0 % or go stale while
        # the row still shows the last second's share; it must keep that second's name and not fail.
        on = dict(prochot=0.0, spl=0.0, fppt=0.0, sppt=9.0, thm_core=0.0, thm_gfx=0.0, thm_soc=0.0)
        for later in (dict(limits=dict(on, sppt=0.0)), dict(second_age=infra.READING_FRESH + 1),
                      dict(limits=dict(on, sppt=None))):
            trends = infra.HostTrends()
            view = self.host()
            view['second']['apu']['limits'] = on
            trends.annotate([view], 10.0)
            view = self.host(**{k: v for k, v in later.items() if k != 'limits'})
            if 'limits' in later:
                view['second']['apu']['limits'] = later['limits']
            trends.annotate([view], 10.4)                               # the same trend second, a later frame
            row = self.rows(view)['limit'][1]
            self.assertEqual(row.split()[1], '9%', later)
            self.assertIn('SoC power (sPPT)', row)
            trends.annotate([view], 11.0)                               # the next second takes the new reading
            self.assertNotIn('SoC power (sPPT)', self.rows(view)['limit'][1])

    def test_unknown_bandwidth_reads_as_unknown_and_moves_no_row(self):
        trends = infra.HostTrends()
        known = self.rows(self.run_seconds(trends, 6))
        for second, (state, text) in enumerate((('zero point', 'unknown: needs 1 s of GPU idle as zero point'),
                                                ('gap', 'unknown: a reading failed, needs 1 s of GPU idle'),
                                                ('inconsistent', 'unknown: readings do not fit, needs 1 s of GPU idle')), 6):
            rows = self.rows(self.run_seconds(trends, 1, second, apu=state))
            self.assertEqual(rows['DRAM'][1].split()[1], '—', state)
            self.assertIn(text, rows['DRAM'][1])
            self.assertNotIn('GB/s', rows['DRAM'][1])
            self.assertEqual(rows['limit'][1].split()[1], '100%')       # the limit does not depend on the zero point
            self.assertEqual({k: v[0] for k, v in rows.items()}, {k: v[0] for k, v in known.items()})
        self.assertEqual(rows['DRAM'][1][26:42].count('·'), 3)          # three unknown seconds in the graph
        # No reading from the host (its probe is behind): both rows stay and say so.
        stale = self.rows(self.run_seconds(trends, 1, 9, second=None, second_age=None))
        for label in ('DRAM', 'limit'):
            self.assertEqual(stale[label][1].split()[1], '—')
            self.assertTrue(stale[label][1].rstrip().endswith('   no reading'), label)
        self.assertEqual({k: v[0] for k, v in stale.items()}, {k: v[0] for k, v in known.items()})
        old = self.rows(self.run_seconds(trends, 1, 10, second_age=infra.READING_FRESH + 1))
        self.assertEqual(old['DRAM'][1].split()[1], '—')                # an old reading is not shown as now

    def test_a_late_reading_says_how_long_the_host_went_without_one(self):
        trends = infra.HostTrends()
        known = self.rows(self.run_seconds(trends, 6))
        cases = ((0.42, 'unknown: no reading for 0.42 s, needs 1 s of GPU idle'),
                 (0.26, 'unknown: no reading for 0.26 s, needs 1 s of GPU idle'),
                 (12.34, 'unknown: no reading for 12.3 s, needs 1 s of GPU idle'),
                 (312.0, 'unknown: no reading for 312 s, needs 1 s of GPU idle'),
                 (None, 'unknown: a reading failed, needs 1 s of GPU idle'))        # not late: no length
        for second, (gap, text) in enumerate(cases, 6):
            view = self.run_seconds(trends, 1, second, apu='gap', gap=gap)
            rows = self.rows(view)
            self.assertEqual({k: v[0] for k, v in rows.items()}, {k: v[0] for k, v in known.items()})   # no row moved
            for width in (100, 120, 140):                               # not cut at the widths in use
                dram = self.rows(view, width)['DRAM'][1].rstrip()
                self.assertTrue(dram.endswith('   ' + text), (width, dram))
                self.assertEqual(dram.split()[1], '—')
                self.assertLessEqual(len(dram), width)
        self.assertEqual(deck.flow_unknown_text('zero point', 0.4), 'unknown: needs 1 s of GPU idle as zero point')
        self.assertEqual(deck.flow_unknown_text('ok'), 'unknown')       # a frame before the next second's value

    def test_memory_and_fabric_clock_stand_beside_the_gpu_clock(self):
        trends = infra.HostTrends()
        known = self.rows(self.run_seconds(trends, 6))
        self.assertTrue(known['limit'][1].rstrip().endswith('SoC power (sPPT)   GFX 2.62 GHz'))    # never reported
        for width in (100, 120, 140):
            view = self.run_seconds(trends, 1, 6, clocks=(1000, 1685))
            limit = self.rows(view, width)['limit'][1].rstrip()
            self.assertTrue(limit.endswith('SoC power (sPPT)   GFX 2.62  MCLK 1.00  FCLK 1.69 GHz'), limit)
            self.assertLessEqual(len(limit), width)
        # The row is no wider than the DRAM row above it in its longest form, so it needs no wider window.
        two = [{'activity': 'decode', 'observed': True, 'decode_rate': 70.0}] * 2
        wide = infra.HostTrends()
        self.run_seconds(wide, 5, clocks=(1000, 1685))
        mixed = self.rows(self.run_seconds(wide, 1, 5, slots=two, clocks=(1000, 1685)), 100)
        self.assertTrue(mixed['DRAM'][1].rstrip().endswith(' GB/tok (5 s, 1–2 decoding)'))
        self.assertLessEqual(len(mixed['limit'][1].rstrip()), len(mixed['DRAM'][1].rstrip()))
        rows = self.rows(self.run_seconds(trends, 1, 7, clocks=(1000, 1685)))
        self.assertEqual({k: v[0] for k, v in rows.items()}, {k: v[0] for k, v in known.items()})  # no row moved
        # Once reported, both keep their place: a missing value reads —, 0 MHz is no clock.
        missing = self.rows(self.run_seconds(trends, 1, 8))['limit'][1].rstrip()
        self.assertTrue(missing.endswith('SoC power (sPPT)   GFX 2.62  MCLK —  FCLK — GHz'), missing)
        zero = self.rows(self.run_seconds(trends, 1, 9, clocks=(0, 1910)))['limit'][1].rstrip()
        self.assertTrue(zero.endswith('SoC power (sPPT)   GFX 2.62  MCLK —  FCLK 1.91 GHz'), zero)
        # A table that fills only one of them shows that one.
        only = infra.HostTrends()
        fabric = self.rows(self.run_seconds(only, 2, clocks=(0, 1700)))['limit'][1].rstrip()
        self.assertTrue(fabric.endswith('SoC power (sPPT)   GFX 2.62  FCLK 1.70 GHz'), fabric)
        view = dict(self.run_seconds(trends, 1, 10, clocks=(1000, 1685)), endpoints=[])
        for width in (80, 100, 110, 140):                               # details are cut, never wrapped
            lines = deck.infrastructure_frame(dict(now=9.0, wall_offset=0.0, hosts=[view]), width, 40, {})
            self.assertEqual({deck.visible(line) for line in lines}, {width})

    def test_an_nvml_host_gets_neither_row(self):
        # NVML's memory share is in the sample (see `Nvml.sample`); the overview shows no row for it.
        gpu = dict(name='NVIDIA test GPU', util=92, mem_busy=38, temperature=70, power=74.0, power_limit=75.0,
                   clock_sm=2400, vram_used=7 * 2**30, vram_total=8 * 2**30)
        host = dict(name='LAPTOP', platform='Windows', state='', age=0.5, unified_memory=False, endpoints=[],
                    hardware=dict(ram_total=32 * 2**30, ram_available=8 * 2**30, gpus=[gpu]))
        trends = infra.HostTrends()
        for second in range(6):
            trends.annotate([host], second)
        rows = self.rows(host)
        labels = ('GPU', 'decode', 'prefill', 'CPU', 'RAM', 'VRAM')
        self.assertEqual([label for label in rows if label in labels + ('DRAM', 'VRAM busy', 'limit')], list(labels))
        self.assertNotIn('GB/', '\n'.join(line for _, line in rows.values()))
        self.assertNotIn('flow', host)
        self.assertEqual((host['trend']['mem'], host['trend']['limit']), ([None] * 6, [None] * 6))

    def test_an_nvml_gpu_shows_its_enforced_power_limit_beside_the_draw(self):
        # The limit the driver enforces right now moves under load. It stands in the GPU row, without a row of its own.
        trends = infra.HostTrends()

        def gpu_row(second, **reading):
            gpu = dict(dict(name='NVIDIA test GPU', util=71, temperature=70, power=64.5), **reading)
            host = dict(name='LAPTOP', platform='Windows', state='', age=0.5, unified_memory=False, endpoints=[],
                        hardware=dict(ram_total=32 * 2**30, ram_available=8 * 2**30, gpus=[gpu]))
            trends.annotate([host], second)
            return self.rows(host, width=100)['GPU'][1].rstrip()
        self.assertTrue(gpu_row(0).endswith('   64.5 W   test'))                 # no limit reported: the draw alone
        self.assertTrue(gpu_row(1, power_limit=None).endswith('   64.5 W   test'))
        self.assertTrue(gpu_row(2, power_limit=0).endswith('   64.5 W   test'))  # 0 W is not a limit
        self.assertTrue(gpu_row(3, power_limit=65.8).endswith('   64.5 / 65.8 W   test'))
        self.assertTrue(gpu_row(4, power=8.4, power_limit=75.0).endswith('   8.4 / 75.0 W   test'))
        self.assertTrue(gpu_row(5, power=66.9, power_limit=64.5).endswith('   66.9 / 64.5 W   test'))   # as read
        # Once the GPU has reported a limit, a missing value reads — and the text keeps its form.
        self.assertTrue(gpu_row(6, power_limit=None).endswith('   64.5 / — W   test'))
        self.assertTrue(gpu_row(7, power=None, power_limit=75.0).endswith('   — / 75.0 W   test'))
        neither = gpu_row(8, power=None, power_limit=None)
        self.assertTrue(neither.endswith('   test') and ' W ' not in neither)    # neither value: the name alone
        self.assertTrue(gpu_row(9, power_limit=65.8).endswith('   64.5 / 65.8 W   test'))
        # An APU's SoC power comes from the probe; no limit stands beside it.
        apu = self.rows(self.run_seconds(infra.HostTrends(), 2))['GPU'][1]
        self.assertIn('SoC 85.0 W   Radeon 8060S', apu)
        self.assertNotIn(' / ', apu)

    def test_power_text_covers_every_combination(self):
        text = deck.power_text
        self.assertEqual(text(64.5, 65.8, False), '64.5 / 65.8 W')
        self.assertEqual(text(64.5, None, False), '64.5 W')
        self.assertEqual(text(64.5, None, True), '64.5 / — W')
        self.assertEqual(text(None, 75.0, False), '— / 75.0 W')
        self.assertEqual(text(None, None, True), '')
        self.assertEqual(text(85.0, None, False, 'SoC '), 'SoC 85.0 W')
        self.assertEqual(text(120.4, 150.0, True), '120.4 / 150.0 W')

    def test_hosts_without_an_apu_reading_get_no_such_rows(self):
        host = self.host(apu_seen=False, second=dict(cpu=4.0, gpu_util=[96]))
        infra.HostTrends().annotate([host], 0)
        self.assertNotIn('flow', host)
        self.assertEqual([label for label in self.rows(host) if label in ('DRAM', 'VRAM busy', 'limit')], [])

    def test_inventory_takes_a_measured_dram_ceiling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'hosts.json')
            for value, valid in ((241.7, True), (242, True), ('242', False), (0, False), (True, False)):
                path.write_text(json.dumps(dict(hosts=[dict(name='GPUBOX', ssh='gpubox', dram_ceiling=value)])))
                if valid:
                    self.assertEqual(infra.inventory(path)['hosts'][0]['dram_ceiling'], value)
                else:
                    with self.assertRaises(ValueError):
                        infra.inventory(path)


class DramOutageLogTests(unittest.TestCase):
    """The optional file of a host's DRAM outages (`dram_log`): two lines per outage, from the readings the overview
    already has. Nothing is written without the key."""

    T = 1797620000.0                    # a wall time; the stamps are local time with its offset from UTC

    @staticmethod
    def reading(state, read=None, gap=None):
        return dict(read=read, write=None if read is None else 4500, state=state, gap=gap, watts=87.0, gfx_mhz=2900,
                    fclk_mhz=1898, uclk_mhz=1000, limits=None, readings=10)

    @staticmethod
    def lines(path):
        return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]

    def feed(self, log, readings, start=0, util=97):
        """One reading per second through the log, written the way RemoteHost writes them."""
        for index, reading in enumerate(readings):
            log.write(log.note(reading, util, self.T + start + index))

    def test_an_outage_is_two_lines_with_the_values_of_its_first_second(self):
        stamp = infra.DramOutages.stamp
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'dram.jsonl')
            log = infra.DramOutages('GPUBOX', str(path))
            self.feed(log, [self.reading('zero point')] * 3 + [self.reading('ok', 151234)] * 2)
            self.assertFalse(path.exists())                             # unknown from the start is no outage
            self.feed(log, [self.reading('gap', gap=0.42)] * 300, start=5, util=98)
            lost = self.lines(path)
            self.assertEqual(lost, [dict(event='lost', host='GPUBOX', at=stamp(self.T + 5), why='late reading',
                                         gap_s=0.42, last_read_gbs=151.2, last_read_age_s=1.0, gpu_util=98)])
            self.feed(log, [self.reading('ok', 1800)] * 3, start=305, util=0)   # once per outage, not per second
            self.assertEqual(self.lines(path), lost + [dict(event='resumed', host='GPUBOX', at=stamp(self.T + 305),
                                                           lost_at=stamp(self.T + 5), after_s=300.0)])
            self.assertRegex(lost[0]['at'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$')
            self.feed(log, [self.reading('gap', gap=1.3)], start=308, util=55)  # the next one starts from the new value
            again = self.lines(path)[-1]
            self.assertEqual((again['event'], again['gap_s'], again['last_read_gbs'], again['last_read_age_s'],
                              again['gpu_util']), ('lost', 1.3, 1.8, 1.0, 55))
            self.assertEqual((len(self.lines(path)), log.failed), (3, 0))

    def test_the_line_says_why_the_reading_was_lost(self):
        for reading, why in ((self.reading('gap', gap=0.3), 'late reading'), (self.reading('gap'), 'failed reading'),
                             (self.reading('inconsistent'), 'readings do not fit'),
                             (self.reading('no reading'), 'no reading')):
            with tempfile.TemporaryDirectory() as tmp:
                log = infra.DramOutages('GPUBOX', str(Path(tmp, 'dram.jsonl')))
                self.feed(log, [self.reading('ok', 90000), reading])
                line = self.lines(log.path)[0]
                self.assertEqual((line['why'], line['gap_s']), (why, reading['gap']), why)

    def test_an_outage_ends_with_its_probe(self):
        stamp = infra.DramOutages.stamp
        with tempfile.TemporaryDirectory() as tmp:
            log = infra.DramOutages('GPUBOX', str(Path(tmp, 'dram.jsonl')))
            self.feed(log, [self.reading('ok', 150000), self.reading('gap', gap=0.4)])
            # A new probe (after a reconnect) starts without a zero point: the old outage is over, not resumed.
            self.feed(log, [self.reading('zero point')] * 2, start=40)
            self.assertEqual(self.lines(log.path)[1], dict(event='ended', host='GPUBOX', at=stamp(self.T + 40),
                                                           lost_at=stamp(self.T + 1), after_s=39.0,
                                                           how='probe started anew'))
            self.feed(log, [self.reading('gap', gap=0.4)], start=42)    # the new probe has known nothing yet
            self.assertEqual(len(self.lines(log.path)), 2)
            self.feed(log, [self.reading('ok', 2000), self.reading('gap', gap=0.4)], start=43)
            log.write(log.close('ended', self.T + 50, how='probe ended'))       # the SSH connection ended
            ended = self.lines(log.path)[-1]
            self.assertEqual((ended['event'], ended['how'], ended['after_s']), ('ended', 'probe ended', 6.0))
            self.assertEqual(log.close('ended', self.T + 51, how='probe ended'), [])    # nothing open, nothing said

    def test_without_a_file_nothing_is_kept_and_a_bad_file_disturbs_nothing(self):
        log = infra.DramOutages('GPUBOX')
        self.assertEqual(log.note(self.reading('ok', 150000), 97, self.T), [])
        self.assertEqual(log.note(self.reading('gap', gap=0.4), 97, self.T + 1), [])
        with tempfile.TemporaryDirectory() as tmp:
            log = infra.DramOutages('GPUBOX', tmp)                      # a folder cannot be appended to
            self.feed(log, [self.reading('ok', 150000), self.reading('gap', gap=0.4)])
            self.assertEqual(log.failed, 1)
            self.assertEqual(os.listdir(tmp), [])

    def test_a_host_keeps_its_outages_where_the_inventory_says(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'hosts.json')

            def hosts(**more):
                path.write_text(json.dumps(dict(hosts=[dict(dict(name='GPUBOX', ssh='gpubox'), **more)])))
                return infra.inventory(path)['hosts']
            self.assertNotIn('dram_log', hosts()[0])
            Path(tmp, 'logs').mkdir()
            for value in (7, '', '  ', 'missing/dram.jsonl', 'logs', str(Path(tmp, 'absent', 'dram.jsonl'))):
                with self.assertRaises(ValueError, msg=value):
                    hosts(dram_log=value)
            self.assertEqual(hosts(dram_log=str(Path(tmp, 'logs', 'a.jsonl')))[0]['dram_log'],
                             str(Path(tmp, 'logs', 'a.jsonl')))
            config = hosts(dram_log='logs/dram.jsonl')[0]               # relative: beside the inventory
            target = Path(tmp).resolve() / 'logs' / 'dram.jsonl'
            self.assertEqual(Path(config['dram_log']), target)
            host = infra.RemoteHost(config, deck.LlamaCppSource, deck.parse_prometheus)
            for second, reading in enumerate([self.reading('ok', 151234)] * 2 + [self.reading('gap', gap=0.42)] * 3
                                             + [self.reading('ok', 1800)]):
                host.ingest('!second', dict(cpu=4.0, gpu_util=[96], apu=reading), float(second))
            first, second = self.lines(target)
            self.assertEqual((first['event'], first['host'], first['gap_s'], first['last_read_gbs'], first['gpu_util']),
                             ('lost', 'GPUBOX', 0.42, 151.2, 96))
            self.assertEqual((second['event'], second['lost_at']), ('resumed', first['at']))
            # A host without the key, and a host without an APU reading, write nothing.
            plain = infra.RemoteHost(hosts()[0], deck.LlamaCppSource, deck.parse_prometheus)
            plain.ingest('!second', dict(cpu=4.0, gpu_util=[96], apu=self.reading('ok', 151234)), 0.0)
            plain.ingest('!second', dict(cpu=4.0, gpu_util=[96], apu=self.reading('gap', gap=0.4)), 1.0)
            host.ingest('!second', dict(cpu=4.0, gpu_util=[96]), 9.0)
            self.assertEqual(sorted(p.name for p in Path(tmp).rglob('*') if p.is_file()), ['dram.jsonl', 'hosts.json'])
            self.assertEqual(len(self.lines(target)), 2)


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

    def test_crucible_listener_is_discovered_with_its_own_adapter(self):
        listing = self.ss_line('127.0.0.1:29090', '0.0.0.0:*', 'crucible', 4150)
        targets = host_probe.inference_listeners(listing, {18194})
        key, = targets
        self.assertEqual(targets[key]['adapter'], 'crucible')
        self.assertEqual(targets[key]['port'], 29090)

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

    def test_switch_only_marks_the_group_that_contains_the_target(self):
        self.host.endpoints['Embeddings'].config.update(group='other', profiles={'embed': 'embed.service'})
        self.units(1, switching=True, target='bulk')
        self.assertEqual([v['switching'] for v in self.host.view(1)['endpoints']], ['bulk', None, None])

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

    def test_optional_cpu_helper_is_compact_and_has_no_model_rate(self):
        self.host.endpoints['Vision'] = self.host.make_endpoint(dict(
            name='Vision', adapter='llama.cpp', port=29091, cpu_helper=True, group='vision',
            profiles={'vision': 'vision.service'}))
        self.host.ingest('!profiles', dict(units={'vision.service': 'inactive'}), 1)
        self.host.ingest('Inference', self.sample(6, 393216), 1)
        self.host.ingest('Vision', dict(model_status=None), 1)
        self.assertFalse(any(':29091' in line for line in self.screen(2)))
        self.host.ingest('!profiles', dict(units={'vision.service': 'active'}), 3)
        self.host.ingest('Vision', dict(self.sample(1, 4096), models=['small-vl']), 3)
        lines = self.screen(4)
        pos = next(i for i, line in enumerate(lines) if line.startswith('  Vision CPU   llama.cpp :29091'))
        self.assertIn('0/1 busy   small-vl', lines[pos])
        self.assertFalse(any('slot ' in line for line in lines[pos + 1:]))
        self.assertEqual(led_fields(lines), 6)
        view = self.host.view(4)
        helper = next(ep for ep in view['endpoints'] if ep['name'] == 'Vision')
        helper['slots'] = [dict(observed=True, phase='decode', decode_rate=11.0)]
        self.assertEqual(infra.slot_rates(dict(endpoints=[helper])), (None, None))
        self.assertEqual(infra.slot_rates(view), (0.0, 0.0))
        self.assertEqual(infra.slot_activity(view), dict(decode=0, prefill=0, other=1))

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


class ProbeIsolationTests(unittest.TestCase):
    LISTING = (
        'LISTEN 0 80 127.0.0.1:43001 0.0.0.0:* users:(("gufo",pid=11,fd=3))\n'
        'LISTEN 0 80 127.0.0.1:43002 0.0.0.0:* users:(("llama-server",pid=12,fd=3))\n'
        'LISTEN 0 80 127.0.0.1:43003 0.0.0.0:* users:(("ollama",pid=13,fd=3))\n')

    def scan(self, **options):
        # Run one scan synchronously. No worker or system utility is actually started.
        with patch.object(host_probe, 'hardware', return_value=({}, None)), \
                patch.object(host_probe, 'listening', return_value=self.LISTING), \
                patch.object(host_probe.GPUProcessSampler, 'sample', return_value=[]), \
                patch.object(host_probe, 'print') as output, patch.object(host_probe.threading, 'Thread') as threads, \
                patch.object(host_probe.time, 'sleep', side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                host_probe.stream(**options)
        report, = [data for topic, data in (json.loads(call.args[0]) for call in output.call_args_list)
                   if topic == '!discovery']
        return report, [c.kwargs for c in threads.call_args_list if c.kwargs['target'].__name__ == 'endpoints_loop']

    def test_local_and_remote_probe_keep_the_same_controller_owner(self):
        self.LISTING = 'LISTEN 0 80 127.0.0.1:45671 0.0.0.0:* users:(("python3",pid=101,fd=3))'
        rules = {'45671': dict(executable='/opt/runtime/python', key_file='/var/run/example/monitor.key')}
        with patch.object(host_probe, 'controller_child', return_value=(102, 'strata-poly')), \
                patch.object(host_probe, 'engine_hint', return_value='DFLASH2'):
            for local in ([], None):
                report, workers = self.scan(endpoints=[], local_ports=local, discovery_keys=rules)
                self.assertFalse(report.get('direct'))
                self.assertNotIn('key_file', json.dumps(report))
                worker, = workers
                cfg = worker['args'][1]
                self.assertEqual((cfg['listener_pid'], cfg['worker'], cfg['port']), (101, 102, 45671))
            report, workers = self.scan(endpoints=[], local_ports=[45671], discovery_keys=rules)
            self.assertFalse(workers)
            self.assertFalse(report['direct'])

    def test_one_poll_owner_per_listener_and_explicit_gufo_port(self):
        report, workers = self.scan(endpoints=[], local_ports=[], include_ollama=False)
        self.assertEqual([k[0] for k in report['direct']], [43002])
        self.assertEqual(report['reserved'], [43001, 43003])
        self.assertEqual(dict(report['bindings']), {43001: 11, 43002: 12})
        self.assertEqual([w['args'][1]['port'] for w in workers], [43001])
        _, workers = self.scan(endpoints=[], local_ports=[43001], include_ollama=False)
        self.assertFalse(workers)
        _, workers = self.scan(endpoints=[], include_ollama=False)
        self.assertEqual([w['args'][1]['port'] for w in workers], [43001, 43002])

    def test_unavailable_or_disabled_gufo_follower_keeps_publishing(self):
        for error in (FileNotFoundError, PermissionError, None):
            with self.subTest(error=error):
                _, (worker,) = self.scan(endpoints=[], local_ports=[], journal_logs=error is not None)
                stop = worker['args'][2]
                with patch.object(host_probe, 'poll_endpoint', side_effect=lambda c: dict(health='ok', slots=[])), \
                        patch.object(host_probe.GufoJournal, 'container', return_value='c'*64), \
                        patch.object(host_probe.subprocess, 'Popen', side_effect=error) as spawn, \
                        patch.object(stop, 'wait', side_effect=[False, StopIteration]), \
                        patch.object(host_probe, 'print') as output:
                    with self.assertRaises(StopIteration):
                        worker['target'](*worker['args'])
                self.assertEqual(spawn.call_count, 2 if error else 0)
                samples = [json.loads(c.args[0])[1] for c in output.call_args_list]
                self.assertEqual([s['health'] for s in samples], ['ok', 'ok'])
                self.assertTrue(all('journal' not in s for s in samples))

    def test_no_sensors_means_no_reads(self):
        with patch.object(host_probe, 'memory', return_value={}), \
                patch.object(host_probe, 'cpu_load', return_value=(10, None)), \
                patch.object(host_probe, 'cpu_thermal') as cpu, patch.object(host_probe, 'amdgpu_devices') as gpu:
            data, _ = host_probe.hardware(None, include_gpu=False, include_cpu_sensors=False)
            self.assertEqual(data['cpu'], 10)
            cpu.assert_not_called()
            gpu.assert_not_called()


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

    def test_local_and_ssh_probes_obey_the_same_disabling_options(self):
        with self.checkout(self.SAVED), patch.object(deck, 'LINUX', True):
            opts = deck.parse_options(['--no-gpu', '--no-ollama', '--no-cpu-sensors', '--no-server-log',
                                       '--no-discover'], saved_inventory=True)
        monitor = deck.Monitor(opts)
        self.assertEqual(len(monitor.hosts), 2)
        for host in monitor.hosts:
            config = host.probe_options()
            for key in ('include_gpu', 'include_cpu_sensors', 'include_ollama', 'journal_logs',
                        'hybrid_logs', 'discover_engine_logs', 'discover'):
                self.assertFalse(config[key], key)

    def test_local_explicit_paths_and_unassigned_hosts_survive_without_discovery(self):
        with self.checkout(self.SAVED), patch.object(deck, 'LINUX', True):
            opts = deck.parse_options(['--no-discover', '--no-ollama', '--llamacpp-url', 'http://localhost:44001/a',
                                       '--llamacpp-url', 'http://localhost:44001/b',
                                       '--llamacpp-url', 'http://example.invalid:44001/c'], saved_inventory=True)
        monitor = deck.Monitor(opts)
        for source in monitor.sources:
            source.ingest(1, dict(slots=(200, [dict(id=0, is_processing=False)], None)))
        local, remote, other = monitor.snapshot(1)['hosts']
        self.assertEqual([ep['name'] for ep in local['endpoints']], ['localhost:44001/a', 'localhost:44001/b'])
        self.assertEqual(remote['name'], 'GPUBOX')
        self.assertEqual([ep['name'] for ep in other['endpoints']], ['example.invalid:44001/c'])

    def test_local_discovery_matches_an_explicit_url_and_retires_missing_owners(self):
        with self.checkout(), patch.object(deck, 'LINUX', True):
            opts = deck.parse_options(['--llamacpp-url', 'http://localhost:43002/a', '--no-ollama'], saved_inventory=True)
        monitor = deck.Monitor(opts)
        host = monitor.hosts[0]
        report, _ = ProbeIsolationTests().scan(**host.probe_options())
        with patch.object(monitor, 'start_sources') as start:
            host.ingest('!discovery', report, 1)
            start.assert_called_once_with([])
            self.assertEqual([s.port for s in monitor.sources], [43002])
            report['direct'].append([43004, '127.0.0.1', 'llama-server', 14])
            host.ingest('!discovery', report, 2)
            self.assertEqual([s.port for s in monitor.sources], [43002, 43004])
            host.ingest('!discovery', {'available': False}, 3)
            self.assertEqual(len(monitor.sources), 2)
            host.ingest('!discovery', dict(report, direct=[]), 4)
            self.assertEqual([s.port for s in monitor.sources], [43002])

    def test_discovery_can_find_ollama_on_a_builtin_llama_port_without_two_pollers(self):
        with self.checkout(), patch.object(deck, 'LINUX', True):
            opts = deck.parse_options([], saved_inventory=True)
        monitor = deck.Monitor(opts)
        host = monitor.hosts[0]
        with patch.object(monitor, 'start_sources'):
            host.ingest('!discovery', dict(available=True, listeners=[], reserved=[],
                        direct=[[8080, '127.0.0.1', 'ollama', 52]]), 1)
            servers = monitor.snapshot(1)['servers']
            self.assertEqual([s['kind'] for s in servers if s['port'] == 8080], ['Ollama'])
            host.ingest('!discovery', dict(available=True, listeners=[], reserved=[], direct=[]), 2)
            servers = monitor.snapshot(2)['servers']
            self.assertEqual([s['kind'] for s in servers if s['port'] == 8080], ['llama.cpp'])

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


class DecodeStartTests(unittest.TestCase):
    """The first seconds of a decode. A slot LED draws the slot's live rate with every frame; the `decode` row shows
    the newest one-second sample, as every row of the grid does. A slot that decodes without a rate yet makes that
    sample unknown: the row then reads — and not 0.0, which would say that nothing is decoding."""

    @staticmethod
    def host(*slots):
        gpu = dict(name='AMD Radeon 8060S Graphics', util=97, temp=77, watts=95.0, gtt_used=52 * 2**30,
                   gtt_total=56 * 2**30, vram_used=2**28, vram_total=2 * 2**30)
        return dict(name='GPUBOX', platform='Linux', state='', age=0.5, unified_memory=True,
                    hardware=dict(ram_total=59 * 2**30, ram_available=4 * 2**30, cpu=4.0, gpus=[gpu]),
                    endpoints=[dict(name='Inference', port=18196,
                                    slots=[dict(dict(id=index, observed=True), **slot)
                                           for index, slot in enumerate(slots)])])

    @staticmethod
    def now(host, label):
        """The `now` column of one grid row: value and unit."""
        plain = deck.ANSI.sub('', '\n'.join(deck.infrastructure_frame(
            dict(now=9.0, wall_offset=0.0, hosts=[dict(host, endpoints=[])]), 120, 40, {}))).splitlines()
        return next(line for line in plain if line[2:13].strip() == label).split()[1:3]

    @staticmethod
    def led(host):
        return [deck.ANSI.sub('', line) for line in deck.host_led_rows(host, 120, False)]

    def test_a_phase_without_a_rate_is_unknown_not_zero(self):
        prefill, decode = dict(activity='prefill', prefill_rate=1360.0), dict(activity='decode', decode_rate=34.3)
        starting, reading = dict(activity='decode', decode_rate=None), dict(activity='prefill', prefill_rate=None)
        self.assertEqual(infra.slot_rates(self.host(prefill)), (0.0, 1360.0))       # nothing decodes: a true zero
        self.assertEqual(infra.slot_rates(self.host(decode)), (34.3, 0.0))
        self.assertEqual(infra.slot_rates(self.host(starting)), (None, 0.0))
        self.assertEqual(infra.slot_rates(self.host(reading)), (0.0, None))
        # With a second slot the known rate alone would be too low a sum, so the sum is unknown as well.
        self.assertEqual(infra.slot_rates(self.host(decode, starting)), (None, 0.0))
        self.assertEqual(infra.slot_rates(self.host(decode, reading)), (34.3, None))
        self.assertEqual(infra.slot_rates(self.host(decode, dict(activity='idle', observed=False))), (34.3, 0.0))
        # Any other phase of a busy slot is counted as before.
        self.assertEqual(infra.slot_rates(self.host(dict(activity='assigned'))), (0.0, 0.0))

    def test_the_decode_row_reads_unknown_while_the_led_already_shows_a_rate(self):
        # Observed 2026-12-18: a 57,782-token prefill ended, the slot LED read 33.9 and the row below `0.0 tok/s`.
        trends = infra.HostTrends()
        view = self.host(dict(activity='prefill', prefill_rate=1360.0))
        trends.annotate([view], 10.0)
        self.assertEqual((self.now(view, 'decode'), self.now(view, 'prefill')), (['0.0', 'tok/s'], ['1360', 'tok/s']))
        view = self.host(dict(activity='decode', decode_rate=None))     # the first poll that sees the decode
        trends.annotate([view], 11.0)
        self.assertEqual((self.now(view, 'decode'), self.now(view, 'prefill')), (['—', 'tok/s'], ['0.0', 'tok/s']))
        unlit = self.led(view)
        view = self.host(dict(activity='decode', decode_rate=33.9))     # the next poll gives the slot a rate
        trends.annotate([view], 11.4)                                   # a frame within the same trend second
        lit = self.led(view)
        digits = [deck.ANSI.sub('', line) for line in deck.led_number(33.9, deck.GREEN, False)]
        self.assertTrue(all(digit in line for digit, line in zip(digits, lit)), lit)   # the LED: the frame's rate
        self.assertFalse(all(digit in line for digit, line in zip(digits, unlit)))
        self.assertEqual(self.now(view, 'decode'), ['—', 'tok/s'])      # the row: second 11, when no rate was known
        self.assertEqual(view['trend']['decode'], [0.0, None])
        trends.annotate([view], 12.0)                                   # the next second takes the rate
        self.assertEqual(self.now(view, 'decode'), ['33.9', 'tok/s'])
        self.assertEqual(view['trend']['decode'], [0.0, None, 33.9])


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
        # A failed read preserves the layout, but even a previously idle slot is now unknown.
        self.assertEqual(remote_rates(self.screen(9)), [['decode', '—', 'tok/s'], ['prefill', '—', 'tok/s']])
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
        self.host.ingest('Inference', dict(self.sample(4, 262144), engine='gufo', owner_pid=200, journal=[]), 10)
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
