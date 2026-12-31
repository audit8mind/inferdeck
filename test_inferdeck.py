"""Tests for InferDeck. Standard library only:  python -m unittest -v test_inferdeck

Fake llama.cpp and Ollama servers run on free localhost ports, and a recorded read-only capture of a
real llama.cpp b12588 server (tests/fixtures) is replayed through the trackers. No inference request,
GPU or network is needed. The Windows API tests are skipped on other systems.
"""
import contextlib
import http.server
import io
import json
import os
import random
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import inferdeck as top

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, 'tests', 'fixtures')


class FakeServer:
    """llama.cpp-shaped (/health, /props, /slots, /metrics) and Ollama-shaped (/api/ps) endpoints."""

    def __init__(self, port=0):
        self.slots = [dict(id=0, n_ctx=4096, is_processing=False)]
        self.metrics = dict(tokens_predicted_total=0, tokens_predicted_seconds_total=0.0,
                            prompt_tokens_total=0, prompt_seconds_total=0.0, requests_processing=0)
        self.serve_metrics = True
        self.slots_delay = 0.0
        self.ninfer = None               # dict(version, stats): answer like NInfer (header on every reply, GET /stats)
        self.strata = None               # a /metrics JSON document: answer like PolyStrata (no build_info, service strata)
        self.hits = []
        self.connections = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def setup(self):
                super().setup()
                owner.connections.append(self.connection)

            def log_message(self, *args):
                pass

            def do_GET(self):
                owner.hits.append(self.path)
                if self.path == '/health':
                    if owner.strata is not None:
                        return self.reply(200, '{"status":"ok","service":"strata","loaded":true}')
                    return self.reply(200, '{"status":"ok"}')
                if self.path == '/props':
                    props = dict(model_alias='fake-model', model_ftype='Q4_K_M - 4.5 bpw',
                                 total_slots=1, default_generation_settings=dict(n_ctx=4096))
                    if owner.strata is None:
                        props['build_info'] = 'b12651-c7059d6'           # llama-server always names its build
                    return self.reply(200, json.dumps(props))
                if self.path == '/metrics' and owner.strata is not None:
                    return self.reply(200, json.dumps(owner.strata))
                if self.path == '/slots':
                    if owner.slots_delay:
                        time.sleep(owner.slots_delay)
                    return self.reply(200, json.dumps(owner.slots))
                if self.path == '/metrics':
                    if not owner.serve_metrics:
                        return self.reply(501, 'metrics disabled')
                    text = ''.join(f'# TYPE llamacpp:{k} counter\nllamacpp:{k} {v}\n' for k, v in owner.metrics.items())
                    return self.reply(200, text, 'text/plain')
                if self.path == '/stats' and owner.ninfer:
                    return self.reply(200, json.dumps(owner.ninfer['stats']))
                if self.path == '/api/ps':
                    return self.reply(200, json.dumps(dict(models=[dict(name='qwen3:8b', size=6*2**30, size_vram=5*2**30,
                        expires_at='2099-01-01T00:00:00Z', details=dict(parameter_size='8.2B', quantization_level='Q4_K_M'))])))
                self.reply(404, 'not found')

            def reply(self, code, body, kind='application/json'):
                data = body.encode()
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                if owner.ninfer:
                    self.send_header('X-NInfer-Version', owner.ninfer['version'])
                self.end_headers()
                self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.handle_error = lambda request, address: None      # a client closed: not a test failure
        self.port = self.httpd.server_address[1]
        self.url = f'http://127.0.0.1:{self.port}'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        """Stop like a dying server process: the listener and every kept-alive connection go away."""
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            for connection in self.connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                connection.close()
            self.httpd = None


def free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def busy(task=1, cached=0, processed=0, occupancy=None, decoded=0, remain=100, n_ctx=4096):
    occupancy = cached+processed+decoded if occupancy is None else occupancy
    return dict(id=0, n_ctx=n_ctx, is_processing=True, id_task=task, n_prompt_tokens=occupancy,
                n_prompt_tokens_processed=processed, n_prompt_tokens_cache=cached, params=dict(n_predict=decoded+remain),
                next_token=[dict(n_decoded=decoded, n_remain=remain)])


def released(task, occupancy, n_ctx=4096):
    """An idle slot as b12588 reports it after a request: counters zero, occupancy kept."""
    return dict(id=0, n_ctx=n_ctx, is_processing=False, id_task=task, n_prompt_tokens=occupancy,
                n_prompt_tokens_processed=0, n_prompt_tokens_cache=0, next_token=[dict(n_decoded=0, n_remain=-1)])


def feed(source, now, slots, metrics=None, props=True):
    raw = dict(slots=(200, slots, None), slots_received=now)
    if metrics is not None:
        raw['metrics'] = (200, metrics, None)
    if props and source.props is None:
        raw['props'] = (200, dict(model_alias='m', default_generation_settings=dict(n_ctx=4096)), None)
    source.ingest(now, raw)
    return source.view(now)


def load_capture():
    with open(os.path.join(FIXTURES, 'b12588-slots.jsonl'), encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def replay(source, records, stop=None, check=None):
    for record in records:
        if stop is not None and record['t'] > stop:
            break
        view = feed(source, record['t'], [record['slot']], record.get('metrics'))
        if check:
            check(record, view)
    return source.view(records[-1]['t'] if stop is None else stop)


def plain(lines):
    return '\n'.join(top.ANSI.sub('', line) for line in lines)


# ---------------------------------------------------------------- parsing and rates

class Parsing(unittest.TestCase):
    def test_prometheus_text_is_parsed_and_labelled_series_are_summed(self):
        text = ('# HELP x\n# TYPE llamacpp:tokens_predicted_total counter\nllamacpp:tokens_predicted_total 160\n'
                'llamacpp:kv_cache_usage_ratio 0.25\nreq{slot="0"} 2\nreq{slot="1"} 3\nbroken line\n')
        self.assertEqual(top.parse_prometheus(text),
                         {'llamacpp:tokens_predicted_total': 160.0, 'llamacpp:kv_cache_usage_ratio': 0.25, 'req': 5.0})

    def test_missing_or_malformed_slot_fields_stay_unknown_not_zero(self):
        values = top.slot_values(dict(id=0, is_processing=True, id_task='x', next_token=[None]))
        self.assertIsNone(values['decoded'])
        self.assertIsNone(values['task'])
        self.assertIsNone(values['processed'])
        self.assertEqual(top.SlotTracker.phase_of(values), 'busy')
        self.assertIsNone(top.slot_values(None))
        self.assertEqual(top.SlotTracker.phase_of(top.slot_values(dict(id=0))), 'unknown')
        self.assertEqual(top.SlotTracker.phase_of(top.slot_values(dict(id=0, is_processing='yes'))), 'unknown')
        self.assertIsNone(top.as_int(True))
        self.assertIsNone(top.as_int(float('nan')))

    def test_log_file_is_found_on_the_server_command_line(self):
        argv = ['llama-server.exe', '--port', '8194', '--log-file', 'C:/runs/x/server.log']
        self.assertEqual(top.log_file_from_argv(argv), os.path.normpath('C:/runs/x/server.log'))
        self.assertEqual(top.log_file_from_argv(['x', '--log-file=a.log']), 'a.log')
        self.assertIsNone(top.log_file_from_argv(['x', '--log-file']))
        self.assertIsNone(top.log_file_from_argv(None))


class Rates(unittest.TestCase):
    def test_prompt_batches_give_a_steady_rate_instead_of_0_and_512_spikes(self):
        rng = random.Random(1)
        rate = top.StepRate(window=5.0, min_steps=2)
        batch, step, readings = 3.3, 256, []
        t = 0.0
        rate.add(0.0, 0)
        while t < 40:
            t += 0.5
            observed = step*int((t-rng.random()*0.05)/batch)           # counter visible at poll time
            rate.add(t, observed)
            value = rate.rate(t)
            if t > 7.0:
                readings.append(value)
        truth = step/batch
        self.assertTrue(all(0.85*truth < r < 1.15*truth for r in readings), (min(readings), max(readings), truth))

    def test_decode_rate_is_smooth_but_follows_a_real_change(self):
        rate = top.StepRate(window=4.0)
        t, tokens = 0.0, 0.0
        readings = []
        while t < 30:
            t += 0.5
            tokens += 0.5*(15.0 if t < 15 else 7.5)
            rate.add(t, int(tokens))
            readings.append((t, rate.rate(t)))
        steady = [r for t, r in readings if 6 < t < 15]
        slowed = [r for t, r in readings if t > 21]
        self.assertTrue(all(abs(r-15.0) < 0.6 for r in steady), steady)
        self.assertTrue(all(abs(r-7.5) < 0.6 for r in slowed), slowed)

    def test_a_stall_pulls_the_rate_down_and_a_counter_reset_is_not_negative(self):
        rate = top.StepRate(window=4.0)
        for t in range(0, 10):
            rate.add(float(t), t*10)
        self.assertAlmostEqual(rate.rate(9.0), 10.0)
        self.assertLess(rate.rate(20.0), 4.0)                      # nothing for 11 s
        rate.add(21.0, 5)                                           # counter went back
        self.assertIsNone(rate.rate(21.0))
        rate.add(22.0, 15)
        self.assertAlmostEqual(rate.rate(22.0), 10.0)


# ---------------------------------------------------------------- llama.cpp semantics (synthetic and recorded)

class SlotSemantics(unittest.TestCase):
    def setUp(self):
        self.source = top.LlamaCppSource('http://127.0.0.1:1')

    def slot(self, view):
        return view['slots'][0]

    def test_context_is_the_slot_occupancy_and_output_is_not_counted_twice(self):
        feed(self.source, 0.0, [busy(task=5, cached=900, processed=0, occupancy=1156)])
        feed(self.source, 2.0, [busy(task=5, cached=900, processed=300, occupancy=1200, decoded=0)])
        view = self.slot(feed(self.source, 4.0, [busy(task=5, cached=900, processed=300, decoded=50, remain=950)]))
        self.assertEqual(view['phase'], 'decode')
        self.assertEqual(view['occupancy'], 1250)                  # n_prompt_tokens already contains the 50 outputs
        self.assertEqual(view['input'], 1200)
        self.assertEqual(view['input']+view['decoded'], view['occupancy'])
        lines = plain(top.render(snapshot_with(self.source, 4.0), 120, 30))
        self.assertIn("1'250 / 4'096 30.5%", lines)                # earlier behaviour read (1250+50)/4096 = 31.7 %

    def test_prefill_without_cache_is_prefill_not_decode(self):
        view = self.slot(feed(self.source, 0.0, [busy(task=6, cached=0, processed=512, occupancy=512)]))
        self.assertEqual(view['phase'], 'prefill')                 # earlier behaviour: processed == n_prompt -> 'decode'

    def test_decode_eta_needs_a_live_slot_and_recent_token_progress(self):
        feed(self.source, 0.0, [busy(decoded=5, remain=95)])
        slot = self.slot(feed(self.source, 0.5, [busy(decoded=10, remain=90)]))
        self.assertEqual(slot['decode_eta'], 9.0)
        self.assertIsNone(self.slot(self.source.view(4.0))['decode_eta'])

        slot = self.slot(feed(self.source, 4.0, [busy(decoded=10, remain=90)]))
        self.assertGreater(slot['decode_rate'], 0)
        self.assertIsNone(slot['decode_eta'])                       # successful poll, stalled counter
        slot = self.slot(feed(self.source, 4.5, [busy(decoded=15, remain=85)]))
        self.assertGreater(slot['decode_eta'], 0)
        self.source.ingest(4.6, dict(slots=(None, None, 'timeout'), health=(200, None, None)))
        self.assertIsNone(self.slot(self.source.view(4.6))['decode_eta'])

    def test_slot_timeout_and_expiry_clear_live_values_until_next_reply(self):
        feed(self.source, 1, [busy(decoded=5)])
        feed(self.source, 2, [busy(decoded=15)])
        self.source.ingest(3, dict(slots=(None, None, 'timeout'), health=(200, None, None)))
        for now in (3, 20):
            view = self.source.view(now)
            slot = self.slot(view)
            self.assertIsNone(slot['observed'])
            self.assertFalse(slot['running'])
            self.assertIsNone(slot['decode_rate'])
            self.assertEqual(slot['phase'], 'no data')
            self.assertTrue(self.slot(feed(self.source, now + .5, [busy(decoded=25)]))['running'])

    def test_decode_eta_needs_a_finite_limit_and_positive_remaining_count(self):
        feed(self.source, 0.0, [busy(decoded=5, remain=95)])
        for limit, remaining in ((-1, 90), (0, 90), (None, 90), (100, 0), (100, -1), (100, None), (100, 101)):
            with self.subTest(limit=limit, remaining=remaining):
                sample = busy(decoded=10, remain=90)
                sample['params']['n_predict'] = limit
                sample['next_token'][0]['n_remain'] = remaining
                slot = self.slot(feed(self.source, 0.5, [sample]))
                self.assertEqual(slot['decode_rate'], 10.0)
                self.assertIsNone(slot['decode_eta'])

    def test_decode_eta_does_not_survive_phase_changes_or_resets(self):
        feed(self.source, 0.0, [busy(decoded=5, remain=95)])
        self.assertIsNotNone(self.slot(feed(self.source, 0.5, [busy(decoded=10, remain=90)]))['decode_eta'])
        self.assertIsNone(self.slot(feed(self.source, 1.0, [busy(decoded=5, remain=95)]))['decode_eta'])
        self.assertIsNotNone(self.slot(feed(self.source, 1.5, [busy(decoded=10, remain=90)]))['decode_eta'])
        self.assertIsNone(self.slot(feed(self.source, 2.0, [busy()]))['decode_eta'])
        self.assertIsNone(self.slot(feed(self.source, 2.5, [busy(decoded=15, remain=85)]))['decode_eta'])
        self.assertIsNotNone(self.slot(feed(self.source, 3.0, [busy(decoded=20, remain=80)]))['decode_eta'])
        self.assertIsNone(self.slot(feed(self.source, 3.5, [released(1, occupancy=20)]))['decode_eta'])
        self.assertIsNone(self.slot(feed(self.source, 4.0, [busy(task=2, decoded=5, remain=95)]))['decode_eta'])
        self.assertIsNotNone(self.slot(feed(self.source, 4.5, [busy(task=2, decoded=10, remain=90)]))['decode_eta'])
        self.source.on_process_change(5.0, 123, 456)
        self.assertIsNone(self.slot(feed(self.source, 5.5, [busy(task=2, decoded=20, remain=80)]))['decode_eta'])

    def test_the_input_length_is_unknown_during_prefill_without_a_log(self):
        view = self.slot(feed(self.source, 0.0, [busy(task=7, cached=1000, processed=256, occupancy=1512)]))
        self.assertIsNone(view['input'])
        self.assertEqual(view['input_partial'], 1512)
        text = plain(top.render(snapshot_with(self.source, 0.0), 120, 30))
        self.assertIn("≥ 1'512 tok so far = 1'000 cached + 256 new + 256 in batch", text)
        self.assertIn('total unknown until prefill ends', text)

    def test_a_finished_request_keeps_its_counts_although_the_idle_slot_reports_zeros(self):
        feed(self.source, 0.0, [busy(task=8, cached=1000, processed=0, occupancy=1256)])
        feed(self.source, 3.0, [busy(task=8, cached=1000, processed=300, decoded=1)])
        feed(self.source, 6.0, [busy(task=8, cached=1000, processed=300, decoded=46)])
        view = feed(self.source, 6.5, [released(8, occupancy=1349)])
        row = view['history'][0]
        self.assertEqual((row['task'], row['input'], row['cached'], row['new'], row['ctx_end']), (8, 1300, 1000, 300, 1349))
        self.assertEqual(row['output'], 49)                        # occupancy - input, more than the last seen 46
        self.assertEqual(row['status'], 'done')
        self.assertAlmostEqual(row['prefill_s'], 3.0)
        self.assertFalse(row['prefill_exact'])
        last = view['slots'][0]['last']
        self.assertEqual(last['input'], 1300)
        self.assertEqual(view['slots'][0]['phase'], 'idle')

    def test_metrics_deltas_make_one_request_exact(self):
        counters = lambda p, ps, g, gs: {'llamacpp:prompt_tokens_total': p, 'llamacpp:prompt_seconds_total': ps,
                                         'llamacpp:tokens_predicted_total': g, 'llamacpp:tokens_predicted_seconds_total': gs}
        feed(self.source, 0.0, [busy(task=9, cached=1000, processed=0, occupancy=1256)], counters(0, 0, 0, 0))
        feed(self.source, 3.0, [busy(task=9, cached=1000, processed=300, decoded=2)], counters(300, 2.5, 0, 0))
        feed(self.source, 6.0, [busy(task=9, cached=1000, processed=300, decoded=45)])
        view = feed(self.source, 6.5, [released(9, occupancy=1349)], counters(300, 2.5, 50, 4.0))
        row = view['history'][0]
        self.assertEqual(row['source'], 'metrics')
        self.assertEqual((row['output'], row['decode_s'], row['decode_rate']), (50, 4.0, 12.5))
        self.assertEqual((row['prefill_s'], row['prefill_rate']), (2.5, 120.0))
        self.assertTrue(row['prefill_exact'] and row['decode_exact'] and row['output_exact'])

    def test_missing_slot_fields_never_read_as_idle(self):
        view = feed(self.source, 0.0, [dict(id=0, id_task=3)])
        self.assertEqual(view['slots'][0]['phase'], 'unknown')
        text = plain(top.render(snapshot_with(self.source, 0.0), 120, 30))
        self.assertIn('UNKNOWN', text)
        self.assertNotIn('IDLE', text)
        view = feed(self.source, 1.0, [dict(id=0, is_processing=True, id_task=3)])
        self.assertEqual(view['slots'][0]['phase'], 'busy')
        source = top.LlamaCppSource('http://127.0.0.1:2')
        feed(source, 0.0, [], {'llamacpp:requests_processing': 1.0})
        text = plain(top.render(snapshot_with(source, 0.0), 120, 30))
        self.assertIn('BUSY 1 request(s) per /metrics', text)

    def test_a_request_that_ran_between_two_polls_is_listed_as_unseen(self):
        feed(self.source, 0.0, [released(10, occupancy=500)])
        view = feed(self.source, 0.5, [released(11, occupancy=700)])
        self.assertEqual(view['history'][0]['task'], 11)
        self.assertEqual(view['history'][0]['status'], 'unseen')
        self.assertEqual(len(view['history']), 1)                 # the task seen at start-up is not invented

    def test_task_change_without_idle_and_server_restart(self):
        events = []
        source = top.LlamaCppSource('http://127.0.0.1:3', events=lambda now, level, text: events.append(text))
        feed(source, 0.0, [busy(task=20, cached=10, processed=5, decoded=3)])
        view = feed(source, 0.5, [busy(task=21, cached=10, processed=0)])
        self.assertEqual((view['history'][0]['status'], view['history'][0]['end_seen']), ('done', False))
        view = feed(source, 1.0, [busy(task=2, cached=0, processed=0)])          # task ids went back
        self.assertTrue(any('restarted' in text for text in events))
        self.assertEqual(view['history'][0]['status'], 'lost')
        self.assertEqual(view['slots'][0]['task'], 2)


class RecordedServer(unittest.TestCase):
    """Replay of a read-only capture of llama.cpp b12588 (tasks 23264 and 23665)."""

    def test_replay_reconstructs_requests_exactly_from_slots_and_metrics(self):
        source = top.LlamaCppSource('http://127.0.0.1:8194')
        seen = dict(prefill_rates=[], decode_views=0)

        def check(record, view):
            slot = view['slots'][0]
            if slot['task'] == 23665 and slot['phase'] == 'prefill':
                self.assertIsNone(slot['input'])                              # never invented
                self.assertGreaterEqual(slot['input_partial'], record['slot']['n_prompt_tokens_cache'])
                if slot['prefill_rate'] is not None:
                    seen['prefill_rates'].append(slot['prefill_rate'])
            if slot['task'] == 23665 and slot['phase'] == 'decode':
                seen['decode_views'] += 1
                self.assertEqual(slot['input'], 51279)
                self.assertEqual(slot['occupancy'], record['slot']['n_prompt_tokens'])
                # the KV cache holds the input and the output except, at times, the token just sampled
                self.assertIn(slot['occupancy']-(slot['input']+slot['decoded']), (0, -1))

        view = replay(source, load_capture(), check=check)
        rows = {row['task']: row for row in view['history']}
        row = rows[23665]
        self.assertEqual((row['input'], row['cached'], row['new'], row['output'], row['ctx_end']), (51279, 50381, 898, 829, 52107))
        self.assertAlmostEqual(row['prefill_s'], 12.202, places=2)       # /metrics: same as the log's 12204 ms
        self.assertAlmostEqual(row['decode_rate'], 14.56, places=1)      # log: 14.55 tok/s
        self.assertTrue(row['prefill_exact'] and row['decode_exact'])
        row = rows[23264]
        self.assertEqual((row['input'], row['new'], row['output']), (50220, 486, 162))
        self.assertGreater(seen['decode_views'], 100)
        self.assertTrue(seen['prefill_rates'])
        self.assertTrue(all(45 < r < 110 for r in seen['prefill_rates']), seen['prefill_rates'])   # true ~74 tok/s

    def test_with_the_server_log_the_input_length_is_known_during_prefill(self):
        source = top.LlamaCppSource('http://127.0.0.1:8194')
        source.log = top.LlamaLog(os.path.join(FIXTURES, 'b12588-server.log'))
        data, history = source.log.read()
        source.log.parse(data, 0.0, live=False)
        record = source.log.tasks[23665]
        self.assertEqual((record['input'], record['cached'], record['prompt_new'], record['eval_tokens'], record['ctx_end']),
                         (51279, 50381, 898, 829, 52107))
        progress = []

        def check(rec, view):
            slot = view['slots'][0]
            if slot['task'] == 23665 and slot['phase'] == 'prefill':
                self.assertEqual((slot['input'], slot['new_total'], slot['input_basis']), (51279, 898, 'log'))
                progress.append(slot['processed'])

        view = replay(source, load_capture(), check=check)
        self.assertEqual(progress[0], 0)
        self.assertEqual(progress, sorted(progress))
        self.assertIn(256, progress)
        self.assertLessEqual(progress[-1], 898)
        row = next(row for row in view['history'] if row['task'] == 23665)
        self.assertEqual(row['source'], 'log')
        self.assertAlmostEqual(row['prefill_s'], 12.20428)
        self.assertEqual(row['output'], 829)


# ---------------------------------------------------------------- server log reader

class ServerLog(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.directory.name, 'server.log')
        with open(os.path.join(FIXTURES, 'b12588-server.log'), 'rb') as handle:
            self.lines = handle.read().splitlines(keepends=True)

    def tearDown(self):
        self.directory.cleanup()

    def read_all(self, log, now=0.0):
        while True:
            chunk = log.read()
            if chunk is None:
                return
            log.parse(chunk[0], now, live=not chunk[1])

    def test_appended_bytes_are_read_incrementally_including_a_split_line(self):
        with open(self.path, 'wb') as handle:
            handle.write(b''.join(self.lines[:12])+self.lines[12][:40])
        log = top.LlamaLog(self.path)
        self.read_all(log)
        self.assertTrue(log.tasks[23264]['done'])
        self.assertNotIn(23665, log.tasks)                         # its first line is still incomplete
        with open(self.path, 'ab') as handle:
            handle.write(self.lines[12][40:]+b''.join(self.lines[13:]))
        self.read_all(log, now=2000.0)
        self.assertEqual(log.tasks[23665]['input'], 51279)
        self.assertTrue(log.tasks[23665]['done'])
        self.assertAlmostEqual(log.base, 2000.0-(26*60+0.578229), places=3)
        with open(self.path, 'wb') as handle:                     # replaced by a new, shorter file
            handle.write(b''.join(self.lines[:3]))
        self.read_all(log)
        self.assertEqual(log.pos, os.path.getsize(self.path))

    def test_attaching_to_a_large_log_reads_only_its_tail(self):
        filler = b'0.00.000.000 D que  start_loop: waiting for new tasks and nothing else happens here\n'
        with open(self.path, 'wb') as handle:
            handle.write(filler*int(80*top.MIB/len(filler)))
            handle.write(b''.join(self.lines))
            handle.write(filler*int(2*top.MIB/len(filler)))
        log = top.LlamaLog(self.path)
        self.read_all(log)
        self.assertEqual(log.tasks[23665]['eval_tokens'], 829)
        self.assertLessEqual(log.bytes_read, top.LlamaLog.BACKFILL_MAX)
        self.assertLess(os.path.getsize(self.path)-log.bytes_read, os.path.getsize(self.path))

    def test_coloured_lines_and_lines_without_timestamps_are_understood(self):
        text = ('\x1b[32mI slot  operator (): id  0 | task 7 | new prompt, n_ctx_slot = 4096, n_keep = 0, task.n_tokens = 120\x1b[0m\n'
                'slot  operator (): id  0 | task 7 | cached n_tokens = 100, memory_seq_rm [100, end)\n'
                '0.01.000.000 D slot  operator (): id  0 | task 7 | new prompt, n_ctx_slot = 1, n_keep = 0, task.n_tokens = 1\n')
        log = top.LlamaLog(self.path)
        log.parse(text.encode(), 0.0, live=True)
        self.assertEqual((log.tasks[7]['input'], log.tasks[7]['cached']), (120, 100))


# ---------------------------------------------------------------- HTTP sources against fake servers

class DirectEndpointTests(unittest.TestCase):
    def test_reject_non_http_before_starting_collectors(self):
        for flag in ('--llamacpp-url', '--ollama-url'):
            for url in ('https://example.invalid', 'https://example.invalid:8443/proxy',
                        'ftp://example.invalid', 'http://localhost:bad', 'http:///missing'):
                with self.subTest(flag=flag, url=url), patch.object(top, 'Monitor') as start:
                    err = io.StringIO()
                    with self.assertRaises(SystemExit) as failure, contextlib.redirect_stderr(err):
                        top.main([flag, url, '--once'])
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn(flag, err.getvalue())
                    start.assert_not_called()
                    with self.assertRaises(ValueError):
                        top.HttpClient(url)

    def test_capture_rejects_https_before_creating_an_output_file(self):
        from probes import capture_slots
        with tempfile.TemporaryDirectory() as folder:
            target = os.path.join(folder, 'capture.jsonl')
            with patch.object(sys, 'argv', ['capture_slots', 'https://example.invalid:8080', target, '1']), \
                    patch.object(http.client, 'HTTPConnection') as connect, contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as failure:
                capture_slots.main()
            self.assertEqual(failure.exception.code, 2)
            self.assertFalse(os.path.exists(target))
            connect.assert_not_called()

    def test_a_web_server_replacing_a_live_engine_has_no_live_slots(self):
        s = top.LlamaCppSource('http://localhost:41801')
        feed(s, 1, [busy()])
        with patch.object(s.client, 'get', return_value=(404, b'not found', None)) as request:
            s.ingest(2, s.fetch(2))
            self.assertIn('/props', [call.args[0] for call in request.call_args_list])
        self.assertEqual(s.state, 'unrecognized API')
        self.assertFalse(s.view(2)['slots'])
        self.assertEqual(feed(s, 3, [released(2, 100)])['state'], 'online')

    def test_duplicate_base_urls_collapse_but_distinct_proxy_paths_do_not(self):
        options = top.parse_options(['--no-ollama', '--llamacpp-url', 'http://localhost:80/a/',
                                     '--llamacpp-url', 'http://localhost/a', '--llamacpp-url', 'http://localhost/b'])
        self.assertEqual([s.label for s in top.Monitor(options).sources], ['localhost:80/a', 'localhost:80/b'])

    def test_explicit_url_wins_over_a_different_adapter_default(self):
        options = top.parse_options(['--ollama-url', 'http://localhost:8080', '--no-discover'])
        on_port = [s for s in top.Monitor(options).sources if s.port == 8080]
        self.assertEqual([s.kind for s in on_port], ['Ollama'])

    def test_a_generic_web_server_is_never_online_on_a_default_or_explicit_port(self):
        for code, body in ((404, b'not found'), (200, b'<html>home</html>'), (200, b'{"status":"ok"}')):
            monitor = top.Monitor(top.parse_options(['--no-discover', '--no-ollama']))
            source, = monitor.sources
            with patch.object(source.client, 'get', return_value=(code, body, None)):
                source.ingest(1, source.fetch(1))
            self.assertEqual(source.state, 'unrecognized API')
            self.assertFalse(monitor.snapshot(1)['hosts'][0]['endpoints'])
            self.assertFalse(source.ever_online)
            self.assertNotIn('online', plain(top.render(snapshot_with(source, 1), 120, 30)))

    def test_disabled_slots_need_positive_engine_evidence_and_can_recover(self):
        s = top.LlamaCppSource('http://localhost:42001')
        no_slots = dict(slots=(404, None, None), health=(200, {'status': 'ok'}, None),
                        metrics=(200, {'process_cpu_seconds_total': 2}, None), props=(404, None, None))
        s.ingest(1, no_slots)
        self.assertEqual(s.state, 'unrecognized API')
        for key, value in [('props', {'build_info': 'b12345'}), ('metrics', {'llamacpp:requests_processing': 0})]:
            s.ingest(2, dict(no_slots, **{key: (200, value, None)}))
            self.assertEqual(s.state, 'online')
            self.assertIn('--slots', s.slots_status)
            s.ingest(3, no_slots)
            self.assertEqual(s.state, 'unrecognized API')
        self.assertEqual(feed(s, 4, [busy()])['state'], 'online')
        s.ingest(5, dict(slots=(503, None, None)))
        self.assertEqual(s.state, 'loading')
        s.ingest(6, dict(slots=(403, None, None)))
        self.assertEqual(s.state, 'access denied')


class Sources(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        self.clients = []

    def tearDown(self):
        for client in self.clients:
            client.close()
        self.server.close()

    def poll(self, source, now):
        self.clients.append(source.client)
        raw = source.fetch(now)
        source.ingest(now, raw)
        return source.view(now)

    def test_llamacpp_source_reports_model_slots_and_live_rate(self):
        source = top.LlamaCppSource(self.server.url)
        first = self.poll(source, 1.0)
        self.assertEqual(first['state'], 'online')
        self.assertEqual((first['model'], first['quant'], first['n_ctx']), ('fake-model', 'Q4_K_M', 4096))
        self.assertEqual((first['slots_status'], first['metrics_status']), ('ok', 'ok'))
        self.server.slots = [busy(task=3, cached=0, processed=50, decoded=0)]
        self.poll(source, 2.0)
        self.server.slots = [busy(task=3, cached=0, processed=50, decoded=1)]
        self.poll(source, 2.5)
        self.server.slots = [busy(task=3, cached=0, processed=50, decoded=41)]
        view = self.poll(source, 4.5)
        self.assertAlmostEqual(view['slots'][0]['decode_rate'], 20.0, delta=0.1)
        self.assertEqual(view['slots'][0]['decoded'], 41)

    def test_requests_use_one_kept_alive_connection_and_metrics_less_often(self):
        source = top.LlamaCppSource(self.server.url)
        for index in range(8):
            self.poll(source, index*0.5)
        self.assertEqual(self.server.hits.count('/slots'), 8)
        self.assertEqual(self.server.hits.count('/metrics'), 2)          # every 2 s
        self.assertEqual(self.server.hits.count('/props'), 1)
        self.assertNotIn('/health', self.server.hits)
        self.assertIsNotNone(source.client.connection)

    def test_missing_metrics_endpoint_is_named_and_slots_still_work(self):
        self.server.serve_metrics = False
        view = self.poll(top.LlamaCppSource(self.server.url), 1.0)
        self.assertIn('--metrics', view['metrics_status'])
        self.assertEqual(view['slots_status'], 'ok')

    def test_a_slow_slots_reply_is_waited_for_not_reported_offline(self):
        self.server.slots_delay = 1.2
        view = self.poll(top.LlamaCppSource(self.server.url), 1.0)
        self.assertEqual((view['state'], view['slots_status']), ('online', 'ok'))

    def test_ollama_source_lists_resident_models(self):
        source = top.OllamaSource(self.server.url)
        self.clients.append(source.client)
        source.ingest(1.0, source.fetch(1.0))
        model, = source.view(1.0)['models']
        self.assertEqual((model['name'], model['size_vram'], model['quant']), ('qwen3:8b', 5*2**30, 'Q4_K_M'))
        self.assertGreater(model['expires_in'], 0)

    def test_offline_to_online_and_back_on_the_same_port(self):
        events = []
        port = free_port()
        source = top.LlamaCppSource(f'http://127.0.0.1:{port}', events=lambda now, level, text: events.append(text))
        self.assertEqual(self.poll(source, 0.0)['state'], 'offline')
        server = FakeServer(port)
        try:
            server.slots = [busy(task=4, cached=10, processed=5, decoded=2)]
            self.assertEqual(self.poll(source, 1.0)['state'], 'online')
        finally:
            server.close()
        view = self.poll(source, 2.0)
        self.assertEqual(view['state'], 'offline')
        self.assertEqual(view['history'][0]['status'], 'lost')         # the running request did not finish visibly
        server = FakeServer(port)
        try:
            self.assertEqual(self.poll(source, 3.0)['state'], 'online')
        finally:
            server.close()
        self.assertEqual(len(events), 3, events)
        self.assertEqual(events[0], f'llama.cpp 127.0.0.1:{port} online')
        self.assertTrue(events[1].startswith(f'llama.cpp 127.0.0.1:{port} offline'))
        self.assertEqual(events[2], f'llama.cpp 127.0.0.1:{port} back online')

    def test_the_monitor_runs_sources_and_shuts_down_cleanly(self):
        other = FakeServer()
        try:
            other.slots = [busy(task=12, cached=100, processed=20, decoded=5)]
            options = top.parse_options(['--no-gpu', '--no-discover', '--interval', '250', '--llamacpp-url', self.server.url,
                                         '--llamacpp-url', other.url, '--llamacpp-url', f'http://127.0.0.1:{free_port()}',
                                         '--ollama-url', self.server.url])
            monitor = top.Monitor(options)
            monitor.start()
            self.assertEqual(len(monitor.threads), 1+4)                  # machine thread + one per source
            deadline = time.monotonic()+8
            while time.monotonic() < deadline:
                snap = monitor.snapshot()
                if sum(s['state'] != 'unknown' for s in snap['servers']) == 4 and (not top.WINDOWS or len(snap['processes']) >= 3):
                    break
                time.sleep(0.1)
            began = time.monotonic()
            monitor.shutdown(timeout=3.0)
            self.assertLess(time.monotonic()-began, 3.5)
            self.assertFalse(any(t.is_alive() for t in monitor.threads if t.name != monitor.sources[2].label))
            text = plain(top.render(snap, 140, 40))
            self.assertIn('fake-model', text)
            self.assertIn('qwen3:8b', text)
            self.assertIn('offline:', text)
            self.assertIn('DECODE', text)
            if top.WINDOWS:   # the fake servers' ports belong to this test process
                self.assertIn(f'pid {os.getpid()}', text)
        finally:
            other.close()


# ---------------------------------------------------------------- monitor logic

class MonitorLogic(unittest.TestCase):
    def setUp(self):
        self.monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:1']))

    def gpu(self, temperature, throttle=(), target=None, highest=None):
        return [dict(index=0, name='NVIDIA GeForce NVIDIA GPU', vram_total=8*top.GIB, vram_used=6*top.GIB, util=50,
                     temperature=temperature, power=40.0, power_limit=85.0, clock_sm=2000, slowdown=102,
                     temp_target=target, temp_max=highest, throttle=list(throttle))]

    def run_temperatures(self, start, series):
        for offset, temp in enumerate(series):
            self.monitor.apply_gpus(float(start+offset), self.gpu(temp))
        return start+len(series)

    def test_a_short_temperature_spike_is_not_an_episode_but_peaks_are_kept(self):
        self.run_temperatures(0, [70, 82, 86, 84, 70, 70, 81, 83, 70])      # load changes of a few seconds
        self.assertEqual(list(self.monitor.events), [])
        snap = self.monitor.snapshot(9.0)
        self.assertEqual(snap['gpus'][0]['temp_peak'], (86, 2.0))
        self.assertEqual(snap['gpus'][0]['above_warn'], 5.0)
        self.assertEqual(snap['gpus'][0]['temp_state'], 0)

    def test_temperature_episodes_share_one_event_row(self):
        now = self.run_temperatures(0, [81]*7)                               # sustained: an episode
        self.assertEqual([(level, text) for _, level, text in self.monitor.events], [('warn', 'GPU 0 at or above 80°C')])
        now = self.run_temperatures(now, [86, 84])                           # reaches the alarm level: same row
        self.assertEqual([(level, text) for _, level, text in self.monitor.events], [('alarm', 'GPU 0 at or above 85°C')])
        footer = plain(top.render(self.monitor.snapshot(float(now)), 120, 30)).split('\n')[-1]
        self.assertIn('! GPU 0 84°C (peak 86°C', footer)
        now = self.run_temperatures(now, [79, 82, 79])                       # a dip does not end it
        self.assertEqual(self.monitor.snapshot(float(now))['gpus'][0]['temp_state'], 2)
        now = self.run_temperatures(now, [70]*17)
        self.assertEqual(len(self.monitor.events), 1)
        self.assertEqual(self.monitor.events[0][1], 'info')
        self.assertRegex(self.monitor.events[0][2], r'^GPU 0 was ≥ 80°C 1\d s in total, peak 86°C$')
        now = self.run_temperatures(now, [82]*8+[70]*17)                     # a second episode updates the same row
        self.assertEqual(len(self.monitor.events), 1)
        self.assertRegex(self.monitor.events[0][2], r'^GPU 0 was ≥ 80°C 2 times, \d+ s in total, peak 86°C$')

    def test_temperature_limits_come_from_the_gpu_unless_set_by_option(self):
        device = self.gpu(60, target=87, highest=89)[0]
        self.assertEqual(self.monitor.limits(device), (87, 89, True))
        self.assertEqual(self.monitor.limits(self.gpu(60)[0]), (80, 85, False))          # the GPU reports none
        chosen = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--temp-warn', '75']))
        self.assertEqual(chosen.limits(device), (75, 89, False))
        self.monitor.apply_gpus(0.0, [device])
        text = plain(top.render(self.monitor.snapshot(1.0), 120, 30))
        self.assertIn('GPU limits 87/89', text)

    def test_cpu_temperature_and_power_are_taken_only_when_unambiguous(self):
        one = top.cpu_sensors({'\\_TZ.TZ01': 3552.0}, {'CPU Power': 34000.0, 'Apu Power': 47000.0, 'GPU Power': 2500.0})
        self.assertAlmostEqual(one['cpu_temp'], 82.05, places=2)
        self.assertEqual((one['cpu_power'], one['zone']), (34.0, '\\_TZ.TZ01'))
        two = {'\\_TZ.TZ00': 3100.0, '\\_TZ.TZ01': 3552.0}
        self.assertIsNone(top.cpu_sensors(two, {})['cpu_temp'])                           # which zone is the CPU is not known
        self.assertAlmostEqual(top.cpu_sensors(two, {}, 'tz01')['cpu_temp'], 82.05, places=2)
        self.assertEqual(top.cpu_sensors({}, {'RAPL_Package0_PKG': 21000.0, 'RAPL_Package0_PP0': 15000.0})['cpu_power'], 21.0)
        self.assertEqual(top.cpu_sensors({}, {}), dict(cpu_temp=None, cpu_power=None, zone=None, zones=[]))

    def test_cpu_sensors_reach_the_snapshot_with_peaks_and_an_episode(self):
        for second in range(8):
            self.monitor.apply_sensors(float(second), dict(cpu_temp=91.4+second, cpu_power=30.0+second, zone='z', zones=['z']))
        cpu = self.monitor.snapshot(8.0)['cpu']
        self.assertEqual((round(cpu['temp'], 1), cpu['temp_peak'], cpu['power_peak']), (98.4, (98, 7.0), 37.0))
        self.assertEqual(cpu['temp_state'], 2)
        self.assertEqual(self.monitor.events[0][2], 'CPU at or above 97°C')
        footer = plain(top.render(self.monitor.snapshot(8.0), 120, 30)).split('\n')[-1]
        self.assertIn('! CPU 98°C', footer)

    def test_pcie_throughput_is_a_moving_average(self):
        for second, gigabytes in enumerate([20.0, 2.0, 4.0, 6.0, 8.0, 10.0]):          # single 20 ms windows scatter
            self.monitor.apply_pcie(float(second), {0: (gigabytes*1e9, gigabytes*1e8)})
        self.monitor.apply_gpus(6.0, self.gpu(60))
        gpu = self.monitor.snapshot(6.0)['gpus'][0]
        self.assertEqual(gpu['pcie'], (6.0e9, 6.0e8))                                    # the last five samples
        self.assertIn('PCIe  RX 6.0 / TX 0.6 GB/s  at the GPU · 5 s mean', plain(top.render(self.monitor.snapshot(6.0), 120, 30)))

    def test_shared_gpu_memory_is_a_number_without_a_warning(self):
        self.monitor.apply_gpus(0.0, self.gpu(60))
        self.monitor.apply_ports(0.0, {1: 100}, lambda pid: dict(pid=pid, name='ninfer-serve.exe'))
        self.monitor.apply_wddm(1.0, dict(adapters={'luid': dict(dedicated=7*top.GIB, shared=10*top.GIB)},
                                          processes={100: dict(dedicated=6*top.GIB, shared=10*top.GIB)}))
        feed(self.monitor.sources[0], 1.0, [released(1, 100)])
        lines = top.render(self.monitor.snapshot(2.0), 120, 30)
        text = plain(lines)
        self.assertIn('shared 10.0 GiB', text)
        self.assertNotIn('shared GPU memory', text)
        self.assertFalse(any(top.YELLOW in line for line in lines if 'shared' in line))

    def test_servers_are_found_by_their_process_on_any_port(self):
        names = {10: 'ninfer-serve.exe', 11: 'LLAMA-SERVER.EXE', 12: 'python.exe', 13: None}
        added = self.monitor.discover(0.0, {8195: 10, 9000: 11, 8000: 12, 445: 13, 1: 10}, names)
        self.assertEqual([source.port for source in added], [8195, 9000])            # port 1 is configured already
        self.assertEqual([source.port for source in self.monitor.sources], [1, 8195, 9000])
        self.assertEqual([text for _, _, text in self.monitor.events],
                         ['found LLAMA-SERVER.EXE listening on :9000', 'found ninfer-serve.exe listening on :8195'])
        self.assertEqual(self.monitor.discover(5.0, {8195: 10, 9000: 11}, names), [])     # nothing new

    def test_a_discovered_server_is_dropped_when_its_process_is_gone(self):
        configured = self.monitor.sources[0]
        found = self.monitor.discover(0.0, {8195: 10}, {10: 'ninfer-serve.exe'})[0]
        self.monitor.discover(5.0, {}, {})                           # never polled yet: kept until it is known to be offline
        self.assertIn(found, self.monitor.sources)
        found.ingest(6.0, dict(slots=(None, None, 'connection refused')))
        configured.ingest(6.0, dict(slots=(None, None, 'connection refused')))
        self.monitor.discover(10.0, {8195: 10}, {10: 'ninfer-serve.exe'})                 # offline but restarting: kept
        self.assertIn(found, self.monitor.sources)
        self.monitor.discover(15.0, {8195: 99}, {99: 'python.exe'})                       # another program took the port
        self.assertEqual(self.monitor.sources, [configured])                              # a configured server always stays
        self.assertTrue(found.retired)

    def test_default_ports_that_never_answered_leave_the_footer_while_a_server_is_watched(self):
        monitor = top.Monitor(top.parse_options(['--no-gpu']))                # the built-in list: 8080, Ollama
        refused = dict(slots=(None, None, 'connection refused'))
        for source in monitor.sources[:1]:
            source.ingest(0.0, refused)
        monitor.sources[1].ingest(0.0, dict(ps=(None, None, 'connection refused')))
        footer = plain(top.render(monitor.snapshot(1.0), 120, 30)).split('\n')[-1]
        self.assertIn('offline: :8080, Ollama :11434', footer)    # nothing is watched: say what was tried
        found = monitor.discover(1.0, {8195: 10}, {10: 'ninfer-serve.exe'})[0]
        feed(found, 2.0, [released(1, 100)])
        feed(monitor.sources[0], 2.0, [released(1, 100)])                      # :8080 answers once ...
        monitor.snapshot(2.5)
        monitor.sources[0].ingest(3.0, refused)                                # ... and goes away
        footer = plain(top.render(monitor.snapshot(4.0), 120, 30)).split('\n')[-1]
        self.assertIn('offline: :8080', footer)                                # a server that was there is worth a line
        self.assertNotIn(':8194', footer)
        self.assertNotIn('Ollama', footer)
        explicit = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:7']))
        explicit.sources[0].ingest(0.0, refused)
        feed(explicit.discover(1.0, {8195: 10}, {10: 'ninfer-serve.exe'})[0], 2.0, [released(1, 100)])
        self.assertIn('offline: :7', plain(top.render(explicit.snapshot(3.0), 120, 30)).split('\n')[-1])    # asked for by URL

    def test_an_event_with_a_key_replaces_its_earlier_row(self):
        self.monitor.event(1.0, 'warn', 'first', key='k')
        self.monitor.event(2.0, 'info', 'other')
        self.monitor.event(3.0, 'info', 'second', key='k')
        self.assertEqual([text for _, _, text in self.monitor.events], ['second', 'other'])

    def test_thermal_throttling_is_an_event_but_power_capping_is_not(self):
        self.monitor.apply_gpus(0.0, self.gpu(70, ['power cap']))
        self.assertEqual(len(self.monitor.events), 0)
        self.monitor.apply_gpus(1.0, self.gpu(84, ['thermal (sw)']))
        self.monitor.apply_gpus(2.0, self.gpu(84, ['thermal (sw)']))
        self.assertEqual(sum('clocks reduced' in text for _, _, text in self.monitor.events), 1)

    def test_a_new_process_on_a_server_port_is_a_restart(self):
        source = self.monitor.sources[0]
        feed(source, 0.0, [busy(task=50, cached=10, processed=5, decoded=1)])
        self.monitor.apply_ports(0.0, {1: 100}, lambda pid: dict(pid=pid, name='llama-server.exe',
                                                                argv=['llama-server', '--log-file', 'C:/x/server.log']))
        self.assertEqual(os.path.normcase(source.log.path), os.path.normcase(os.path.normpath('C:/x/server.log')))
        self.monitor.apply_ports(5.0, {1: 200}, lambda pid: dict(pid=pid, name='llama-server.exe'))
        self.assertEqual(source.history[0]['status'], 'lost')
        self.assertIsNone(source.log)
        self.assertTrue(any('pid 100 -> 200' in text for _, _, text in self.monitor.events))

    def test_pi_configuration_is_read_and_kept_apart_from_the_server_context(self):
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'settings.json'), 'w') as handle:
                json.dump(dict(defaultProvider='p', defaultModel='m', compaction=dict(enabled=True, reserveTokens=2048)), handle)
            with open(os.path.join(directory, 'models.json'), 'w') as handle:
                json.dump(dict(providers=dict(p=dict(models=[dict(id='m', contextWindow=16384, maxTokens=1536)]))), handle)
            value = top.PiConfig(directory).read()
            self.assertEqual((value['window'], value['threshold']), (16384, 14336))
            with open(os.path.join(directory, 'settings.json'), 'w') as handle:
                json.dump(dict(defaultProvider='p', defaultModel='m', compaction=dict(enabled=False, reserveTokens=2048)), handle)
            os.utime(os.path.join(directory, 'settings.json'), (time.time()+5, time.time()+5))
            self.assertIsNone(top.PiConfig(directory).read()['threshold'])

    def test_pi_compaction_reserve_uses_the_default_and_model_override(self):
        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, 'models.json'), 'w') as handle:
                json.dump(dict(providers=dict(p=dict(models=[dict(id='m', contextWindow=98304)]))), handle)
            for compaction, expected in (
                ({'enabled': True}, 81920),
                ({'reserveTokens': 8192}, 90112),
                ({'reserveTokens': 8192, 'modelOverrides': {'p/m': {'reserveTokens': 0}}}, 98304),
                ({'reserveTokens': -1}, None),
            ):
                with self.subTest(compaction=compaction):
                    with open(os.path.join(directory, 'settings.json'), 'w') as handle:
                        json.dump(dict(defaultProvider='p', defaultModel='m', compaction=compaction), handle)
                    self.assertEqual(top.PiConfig(directory).read()['threshold'], expected)


# ---------------------------------------------------------------- rendering

def snapshot_with(source, now):
    monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', source.url]))
    monitor.sources = [source]
    return monitor.snapshot(now)


def demo_frame(width, height, at=21.0):
    options = top.parse_options(['--demo', '--width', str(width), '--height', str(height)])
    monitor = top.DemoMonitor(options)
    monitor.advance(at)
    return monitor.snapshot(at)


class Rendering(unittest.TestCase):
    def test_detail_model_alias_cannot_split_a_terminal_row(self):
        source = top.LlamaCppSource('http://127.0.0.1:9101', 1)
        props = dict(model_alias='sample\r\nsecond\tline', default_generation_settings=dict(n_ctx=4096))
        source.ingest(1, dict(slots=(200, [released(1, 20)], None), slots_received=1, props=(200, props, None)))
        snap = snapshot_with(source, 2)
        for width in (80, 120):
            lines = top.render(snap, width, 35)
            self.assertIn('samplesecondline', ''.join(lines))
            self.assertFalse(any(c in line for c in '\r\n\t' for line in lines))

    def test_embedding_detail_has_one_line_without_slot_or_history_panel(self):
        source = top.LlamaCppSource('http://127.0.0.1:9101', 1)
        feed(source, 1, [released(1, 20)])
        snap = snapshot_with(source, 2)
        server, = snap['servers']
        server.update(embedding=True, history=[dict(end=1, status='embed', server_elapsed=.012, input=20)])
        text = plain(top.render(snap, 120, 40))
        lines = [line for line in text.splitlines() if 'Embeddings' in line]
        self.assertEqual(len(lines), 1)
        self.assertIn('0/1 busy', lines[0])
        self.assertIn('12 ms   20 tokens', lines[0])
        self.assertNotIn('IDLE', text)
        self.assertNotIn('recent requests', text)

    def test_reuse_rounding_reserves_exact_extremes(self):
        for cached, expected in [(0, '0.0%'), (1, '<0.1%'), (50000, '50.0%'), (99980, '99.98%'),
                                 (99999, '>99.9%'), (100000, '100.0%')]:
            self.assertEqual(top.reuse_percent(cached, 100000), expected)
            self.assertLessEqual(len(expected), 6)
        self.assertIsNone(top.reuse_percent(None, 10))
        self.assertIsNone(top.reuse_percent(0, 0))
        slot = dict(running=True, input=100000, input_basis='engine', cached=99980,
                    new_total=20, processed=1, decoded=0, prefill_rate=None)
        for width in (80, 120):
            self.assertIn('99.98%', top.input_line(slot, 'prefill', width))

    def test_pi_compaction_label_fits_and_distinguishes_disabled_and_unknown(self):
        snap = demo_frame(120, 30, 40.0)
        for enabled, threshold, expected in (
            (True, 81920, "Pi window 98'304, compacts > 81'920"),
            (True, 0, "Pi window 98'304, compacts > 0"),
            (True, None, "Pi window 98'304, threshold unknown"),
            (False, None, "Pi window 98'304, compaction off"),
        ):
            with self.subTest(enabled=enabled, threshold=threshold):
                snap['pi'] = dict(window=98304, compaction=enabled, threshold=threshold)
                context = next(line for line in plain(top.render(snap, 120, 30)).splitlines()
                               if line.startswith(' context '))
                self.assertIn(expected, context)

    def test_candidate_header_keeps_the_shortcuts_at_80_columns(self):
        title = top.ANSI.sub('', top.render(demo_frame(80, 24), 80, 24)[0])
        self.assertIn(top.VERSION, title)
        self.assertIn('i infrastructure', title)
        self.assertIn('? help', title)
        self.assertIn('q quit', title)

    def test_every_line_has_exactly_the_terminal_width_and_the_frame_the_height(self):
        for at in (8.0, 21.0, 40.0, 75.0):
            for width, height in ((100, 25), (120, 30), (160, 40), (80, 24), (60, 15), (40, 10), (20, 5), (1, 1)):
                lines = top.render(demo_frame(width, height, at), width, height)
                self.assertEqual(len(lines), height, (width, height))
                for line in lines:
                    self.assertEqual(top.visible(line), width, (width, height, top.ANSI.sub('', line)))
                    self.assertNotIn('\n', line)
                    self.assertNotIn('\r', line)

    def test_the_120x30_frame_shows_the_hierarchy_and_no_stretched_graphs(self):
        text = plain(top.render(demo_frame(120, 30, 40.0), 120, 30))
        lines = text.split('\n')
        self.assertIn('example-model', lines[1])
        self.assertIn('DECODE', lines[2])
        self.assertTrue(lines[3][1+top.LED_WIDTH:].lstrip().startswith('decode'))    # LED digits on the left
        self.assertTrue(lines[4][1+top.LED_WIDTH:].lstrip().startswith('prefill'))
        self.assertIn('DECODE tok/s · live', lines[5])
        self.assertIn('input', lines[6])
        self.assertIn('context', lines[7])
        self.assertIn('recent requests', text)
        self.assertIn('offline:', lines[-1])
        for line in lines:
            runs = [len(run) for run in top.re.findall(r'[▁▂▃▄▅▆▇█ ]{2,}', line) if run.strip()]
            self.assertTrue(all(run <= 40 for run in runs), line)

    def test_the_decode_line_shows_time_to_the_output_limit_if_it_fits(self):
        for width, height in ((40, 10), (80, 24), (100, 25), (120, 30), (160, 40)):
            with self.subTest(width=width, height=height):
                text = plain(top.render(demo_frame(width, height, 40.0), width, height))
                if width >= 120:
                    self.assertIn("(2'913 left) · ~3:11 to limit", text)
                elif width == 100:
                    self.assertIn("(2'913 left)", text)
                    self.assertNotIn('to limit', text)
                else:
                    self.assertNotIn('to limit', text)

    def test_small_terminals_keep_the_compact_rate_rows(self):
        for width, height in ((99, 30), (120, 23)):
            lines = plain(top.render(demo_frame(width, height, 40.0), width, height)).split('\n')
            self.assertTrue(lines[3].lstrip().startswith('decode'), (width, height, lines[3]))
            self.assertTrue(lines[4].lstrip().startswith('prefill'), (width, height, lines[4]))

    def test_a_short_terminal_keeps_the_most_important_lines(self):
        lines = plain(top.render(demo_frame(120, 9, 40.0), 120, 9)).split('\n')
        self.assertEqual(len(lines), 9)
        self.assertIn('InferDeck', lines[0])
        self.assertTrue(any('DECODE' in line for line in lines))
        self.assertTrue(any('decode ' in line and 'tok/s' in line for line in lines))
        self.assertIn('offline', lines[-1])

    def test_screen_writes_only_changed_lines_with_absolute_positions(self):
        class Out:
            def __init__(self):
                self.parts = []

            def write(self, text):
                self.parts.append(text)

            def flush(self):
                pass

        out = Out()
        screen = top.Screen(out)
        screen.draw(['a'*10, 'b'*10, 'c'*10], (10, 3))
        self.assertTrue(out.parts[0].startswith('\x1b[0m\x1b[2J'))
        self.assertEqual(screen.draw(['a'*10, 'B'*10, 'c'*10], (10, 3)), 1)
        self.assertEqual(out.parts[-1], '\x1b[2;1H'+'B'*10)
        self.assertEqual(screen.draw(['a'*10, 'B'*10, 'c'*10], (10, 3)), 0)
        self.assertTrue(all('\n' not in part for part in out.parts))
        screen.draw(['a'*12]*2, (12, 2))                                    # resize: full redraw
        self.assertTrue(out.parts[-1].startswith('\x1b[0m\x1b[2J'))

    def test_fit_pads_and_cuts_without_breaking_colour_codes(self):
        line = top.fit(top.RED+'abcdef'+top.RESET+'ghij', 8)
        self.assertEqual(top.visible(line), 8)
        self.assertEqual(top.ANSI.sub('', line), 'abcdefgh')
        self.assertTrue(line.endswith(top.RESET))
        self.assertEqual(top.ANSI.sub('', top.fit('ab', 5)), 'ab   ')

    def test_an_empty_snapshot_renders(self):
        monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:1']))
        monitor.sources = []
        text = plain(top.render(monitor.snapshot(0.0), 80, 10))
        self.assertIn('no NVIDIA GPU telemetry', text)
        self.assertIn('no server configured', text)

    def test_once_prints_a_plain_frame(self):
        import contextlib
        import io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            top.main(['--demo', '--once', '--width', '100', '--height', '25', '--demo-at', '30'])
        lines = buffer.getvalue().rstrip('\n').split('\n')
        self.assertEqual(len(lines), 25)
        self.assertTrue(all(len(line) <= 100 for line in lines))
        self.assertNotIn('\x1b', buffer.getvalue())


class LedDigits(unittest.TestCase):
    """0.3.1 retro headline: fixed-width LED digits that show the same smoothed rate as the rows."""

    @staticmethod
    def rows(value, ghost=False):
        return [top.ANSI.sub('', row) for row in top.led_number(value, top.GREEN, ghost=ghost)]

    def test_the_field_has_three_rows_of_fixed_width_for_every_value(self):
        for value in (None, 0.0, 0.04, 15.2, 99.9, 999.94, 999.96, 1234.0, 12345.0):
            for ghost in (True, False):
                rows = top.led_number(value, top.GREEN, ghost=ghost)
                self.assertEqual(len(rows), 3)
                self.assertEqual([top.visible(r) for r in rows], [top.LED_WIDTH]*3, (value, ghost))

    def test_plain_digits_are_readable(self):
        self.assertEqual(self.rows(15.2), ['      █ █▀▀  ▀▀█',
                                           '      █ ▀▀█  █▀▀',
                                           '      ▀ ▀▀▀▄ ▀▀▀'])         # the point sits below the baseline
        self.assertEqual(self.rows(1234.0), ['   █ ▀▀█ ▀▀█ █ █',
                                             '   █ █▀▀ ▀▀█ ▀▀█',
                                             '   ▀ ▀▀▀ ▀▀▀   ▀'])
        self.assertEqual(self.rows(None), [' '*16]*3)

    def test_ghost_segments_only_exist_in_colour_output(self):
        lit = ''.join(top.led_number(15.2, top.GREEN, ghost=True))
        self.assertIn(top.LED_GHOST, lit)
        plain_rows = ''.join(top.led_number(15.2, top.GREEN, ghost=False))
        self.assertNotIn('38;5;235', plain_rows)
        self.assertNotIn('48;5;235', plain_rows)
        unlit = ''.join(top.led_number(None, top.GREEN, ghost=True))
        self.assertTrue(top.ANSI.sub('', unlit).strip())               # an unlit display still shows its ghost 8s
        self.assertNotIn(top.GREEN, unlit)                             # ... and no lit segment

    def test_the_terminal_frame_draws_ghosts_and_plain_output_does_not(self):
        colour = '\n'.join(top.render(demo_frame(120, 30, 40.0), 120, 30))
        self.assertIn(top.LED_GHOST, colour)
        plain_frame = '\n'.join(top.render(demo_frame(120, 30, 40.0), 120, 30, dict(plain=True)))
        self.assertNotIn(top.LED_GHOST, plain_frame)
        self.assertNotIn(top.LED_GHOST_BG, plain_frame)

    def test_the_digits_show_the_rate_of_the_row_beside_them(self):
        lines = plain(top.render(demo_frame(120, 30, 40.0), 120, 30, dict(plain=True))).split('\n')
        value = float(top.re.search(r'decode\s+([\d.]+) tok/s', lines[3]).group(1))
        shown = [line[1:1+top.LED_WIDTH] for line in lines[3:6]]
        self.assertEqual(shown, self.rows(value))

    def test_once_prints_plain_readable_digits(self):
        import contextlib
        import io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            top.main(['--demo', '--once', '--width', '120', '--height', '30', '--demo-at', '40'])
        lines = buffer.getvalue().split('\n')
        value = float(top.re.search(r'decode\s+([\d.]+) tok/s', lines[3]).group(1))
        self.assertEqual([line[1:1+top.LED_WIDTH].ljust(top.LED_WIDTH) for line in lines[3:6]],
                         [row.ljust(top.LED_WIDTH) for row in self.rows(value)])


# ---------------------------------------------------------------- Windows APIs

@unittest.skipUnless(top.WINDOWS, 'Windows API')
class WindowsApis(unittest.TestCase):
    def test_memory_and_commit_are_plausible(self):
        memory = top.WindowsSystem().memory()
        self.assertGreater(memory['ram_total'], memory['ram_available'] > 0)
        self.assertGreater(memory['commit_limit'], 0)
        self.assertLessEqual(memory['commit_total'], memory['commit_peak'])

    def test_cpu_usage_needs_two_samples_and_stays_in_range(self):
        system = top.WindowsSystem()
        self.assertIsNone(system.cpu())
        time.sleep(0.2)
        usage = system.cpu()
        self.assertTrue(usage is None or 0 <= usage <= 100)

    def test_listening_port_maps_to_this_process_with_details(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            system = top.WindowsSystem()
            port = listener.getsockname()[1]
            self.assertEqual(system.listening_pids().get(port), os.getpid())
            info = system.process(os.getpid(), details=True)
            self.assertTrue(info['name'].lower().startswith('python'))
            self.assertGreater(info['working_set'], 0)
            self.assertGreater(info['private'], 0)
            self.assertTrue(any('python' in arg.lower() for arg in info['argv']))
            self.assertLess(abs(info['created']-time.time()), 3600*24*30)
            self.assertGreater(system.own()['private'], 0)

    def test_ipv6_only_listening_port_maps_to_this_process(self):
        # MIB_TCP6ROW_OWNER_PID keeps dwLocalPort at offset 20 (after the 16-byte address and the scope id).
        try:
            listener = socket.socket(socket.AF_INET6)
            listener.bind(('::1', 0))
        except OSError as error:
            self.skipTest(f'no IPv6 loopback: {error}')
        with listener:
            listener.listen()
            port = listener.getsockname()[1]
            self.assertEqual(top.WindowsSystem().listening_pids().get(port), os.getpid())

    def test_gpu_memory_counters_return_numbers_when_available(self):
        try:
            counters = top.GpuMemoryCounters()
        except OSError:
            self.skipTest('GPU memory counters not available')
        sample = counters.sample()
        self.assertIn('processes', sample)
        for values in sample['adapters'].values():
            self.assertGreaterEqual(values['dedicated'], 0)


# ---------------------------------------------------------------- other engines and newer llama.cpp builds

def load_jsonl(name):
    with open(os.path.join(FIXTURES, name), encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


NINFER_PROPS = dict(model_alias='inkling2-mini', build_info='ninfer 2026-11-25.3+5fe3107 (nvcc 13.4.92)', total_slots=1,
                    default_generation_settings=dict(n_ctx=98304))


def feed_ninfer(source, record, version='2026-11-25.3+5fe3107'):
    raw = dict(slots=(200, [record['slot']], None), slots_received=record['t'], ninfer_version=version)
    if source.engine == 'NInfer':                 # as in fetch(): /stats is read once the engine is known
        raw['stats'] = record['stats']
    if 'metrics' in record:
        raw['metrics'] = (200, record['metrics'], None)
    if source.props is None:
        raw['props'] = (200, NINFER_PROPS, None)
    source.ingest(record['t'], raw)
    return source.view(record['t'])


class RecordedNInfer(unittest.TestCase):
    """A read-only capture of NInfer 2026-11-25.3 (GET /slots and /stats at 1 Hz) and its own request figures."""

    @classmethod
    def setUpClass(cls):
        cls.records = load_jsonl('ninfer-20261125.jsonl')
        with open(os.path.join(FIXTURES, 'ninfer-20261125-truth.json'), encoding='utf-8') as handle:
            cls.truth = {row['request']: row for row in json.load(handle)}

    def replay(self):
        events = []
        source = top.LlamaCppSource('http://127.0.0.1:8195', 1.0, None, lambda now, level, text: events.append(text))
        views = [(record, feed_ninfer(source, record)) for record in self.records]
        return source, views, events

    def test_the_engine_is_named_from_what_it_says_about_itself(self):
        source, views, events = self.replay()
        self.assertEqual((views[-1][1]['engine'], views[-1][1]['engine_version']), ('NInfer', '2026-11-25.3+5fe3107'))
        self.assertEqual(events, ['NInfer 127.0.0.1:8195 online'])
        snap = snapshot_with(source, self.records[-1]['t'])
        self.assertIn('NInfer 127.0.0.1:8195', plain(top.render(snap, 120, 30)))

    def test_every_processing_sample_is_a_running_request_with_a_phase(self):
        _, views, _ = self.replay()
        processing = [view['slots'][0] for record, view in views[1:] if record['slot']['is_processing']]
        self.assertGreater(len(processing), 100)
        self.assertTrue(all(slot['running'] for slot in processing))
        self.assertEqual({slot['phase'] for slot in processing}, {'prefill', 'decode'})
        self.assertTrue(all(slot['input'] is not None and slot['input_basis'] == 'engine' for slot in processing))

    def test_a_cold_prefill_shows_real_progress_and_rate(self):
        _, views, _ = self.replay()
        truth = self.truth[42]                                              # 33 120 tokens, nothing cached
        during = [view['slots'][0] for record, view in views if truth['start']+1 < record['t'] < truth['start']+30]
        self.assertTrue(all(slot['phase'] == 'prefill' for slot in during))
        self.assertTrue(all((slot['input'], slot['cached'], slot['new_total']) == (33120, 0, 33120) for slot in during))
        done = [slot['processed'] for slot in during]
        self.assertEqual(done, sorted(done))
        self.assertGreater(done[-1], 25000)
        rates = [slot['prefill_rate'] for slot in during[10:] if slot['prefill_rate'] is not None]
        self.assertGreater(len(rates), 10)
        self.assertLess(abs(sum(rates)/len(rates)-truth['prefill_rate'])/truth['prefill_rate'], 0.2)
        text = plain([top.input_line(during[-1], 'prefill', 120)])
        self.assertIn("input   33'120 tok = 0 cached (0.0%) + 33'120 new", text)
        self.assertIn("/33'120", text)

    def test_live_decode_rate_matches_the_servers_own_figure(self):
        _, views, _ = self.replay()
        for request in (40, 41):                                            # 1 000 output tokens each
            truth = self.truth[request]
            rates = [view['slots'][0]['decode_rate'] for record, view in views
                     if truth['start']+5 < record['t'] < truth['end']-2 and view['slots'][0]['decode_rate'] is not None]
            self.assertGreater(len(rates), 20)
            self.assertLess(abs(sum(rates)/len(rates)-truth['decode_rate'])/truth['decode_rate'], 0.08, request)

    def test_history_has_input_and_cache_of_every_request(self):
        source, _, _ = self.replay()
        seen = {(row['input'], row['cached']) for row in source.history}
        for truth in self.truth.values():
            self.assertIn((truth['prompt'], truth['cache']), seen, truth['request'])
        self.assertTrue(all(row['source'] == 'slots' and not row['prefill_exact'] for row in source.history))

    def test_counter_slices_are_not_presented_as_last_request_rates(self):
        source, views, _ = self.replay()
        self.assertEqual(views[-1][1]['metrics_last'], dict(gen=None, prompt=None))
        self.assertEqual(len(source.metric_events), 0)


class OtherEngines(unittest.TestCase):
    def source(self):
        return top.LlamaCppSource('http://127.0.0.1:8193', 0.5, None, lambda *args: None)

    def bare(self, processing, tokens):
        """A /slots entry as engines without llama.cpp's counters send it (Strata: four fields)."""
        return dict(id=0, n_ctx=204800, is_processing=processing, n_prompt_tokens=tokens)

    def test_requests_are_found_without_task_ids_and_missing_progress_is_said_so(self):
        source = self.source()
        props = dict(build_info='Strata 0.1.58', default_generation_settings=dict(n_ctx=204800))
        source.ingest(0.0, dict(slots=(200, [self.bare(False, 0)], None), slots_received=0.0, props=(200, props, None)))
        for now in (0.5, 1.0, 1.5):
            source.ingest(now, dict(slots=(200, [self.bare(True, 5000)], None), slots_received=now))
        view = source.view(1.5)
        slot = view['slots'][0]
        self.assertEqual((view['engine'], view['engine_version']), ('Strata', '0.1.58'))
        self.assertEqual((slot['running'], slot['phase'], slot['input'], slot['processed'], slot['decoded']),
                         (True, 'busy', 5000, None, None))
        self.assertTrue(slot['start_seen'])
        text = plain(top.render(snapshot_with(source, 1.5), 120, 30))
        self.assertIn('phase and progress not reported by this server', text)
        self.assertNotIn('cached prefix kept for reuse', text)
        source.ingest(2.0, dict(slots=(200, [self.bare(False, 5200)], None), slots_received=2.0))
        self.assertEqual((source.history[0]['task'], source.history[0]['status']), (1, 'done'))

    def test_ninfer_is_recognised_and_polled_over_http(self):
        def stats(prefill, decode, **scheduler):
            return dict(counters=dict(computed_prefill_tokens=prefill, committed_decode_tokens=decode),
                        scheduler=dict(dict(running=0, prefilling=0, decode_ready=0), **scheduler))

        def slot(processing, tokens, cached):
            return [dict(id=0, n_ctx=98304, is_processing=processing, n_prompt_tokens=tokens, n_prompt_tokens_cache=cached)]

        server = FakeServer()
        server.ninfer = dict(version='2026-11-25.3+test', stats=stats(0, 0))
        server.slots = slot(False, 0, 0)
        events = []
        source = top.LlamaCppSource(server.url, 0.5, None, lambda now, level, text: events.append(text))
        try:
            source.ingest(0.0, source.fetch(0.0))                    # the header names the engine on the first reply
            self.assertEqual((source.engine, source.engine_version), ('NInfer', '2026-11-25.3+test'))
            self.assertEqual(events, [f'NInfer 127.0.0.1:{server.port} online'])
            self.assertNotIn('/stats', server.hits)
            source.ingest(0.5, source.fetch(0.5))
            self.assertIn('/stats', server.hits)
            server.slots, server.ninfer['stats'] = slot(True, 1000, 200), stats(300, 0, running=1, prefilling=1)
            source.ingest(1.0, source.fetch(1.0))
            view = source.view(1.0)['slots'][0]
            self.assertEqual((view['phase'], view['input'], view['cached'], view['new_total'], view['processed'], view['start_seen']),
                             ('prefill', 1000, 200, 800, 300, True))
            server.ninfer['stats'] = stats(800, 5, running=1, decode_ready=1)
            source.ingest(1.5, source.fetch(1.5))
            view = source.view(1.5)['slots'][0]
            self.assertEqual((view['phase'], view['processed'], view['decoded'], view['occupancy']), ('decode', 800, 5, 1005))
        finally:
            source.client.close()
            server.close()

    def test_two_requests_back_to_back_are_told_apart_by_the_prompt(self):
        adapter = top.SlotAdapter()
        tasks = []
        for tokens, cached in ((2474, 2462), (2474, 2462), (2611, 2561), (2611, 2561)):
            values = top.slot_values(dict(id=0, n_ctx=98304, is_processing=True, n_prompt_tokens=tokens, n_prompt_tokens_cache=cached))
            tasks.append(adapter.apply([values])[0]['task'])
        self.assertEqual(tasks, [1, 1, 2, 2])

    def test_llama_cpp_slots_pass_through_unchanged(self):
        values = top.slot_values(busy(task=7, cached=10, processed=5, decoded=1))
        self.assertEqual(top.SlotAdapter().apply([dict(values)]), [values])

    def test_waiting_requests_are_shown(self):
        source = self.source()
        metrics = {'llamacpp:requests_deferred': 2.0, 'llamacpp:requests_processing': 1.0}
        view = feed(source, 0.0, [busy(task=1, cached=0, processed=10, decoded=3)], metrics)
        self.assertEqual(view['waiting'], 2)
        self.assertIn('2 waiting', plain(top.render(snapshot_with(source, 0.0), 120, 30)))


def strata_live(state='idle', prompt_tokens=None, reused=None, read=None, generated=None, elapsed=None, queued=0):
    """The `live` block of PolyStrata's GET /metrics (serve/server.py metrics(), v0.2.20-poly.5)."""
    busy = state in ('reading', 'generating')
    return dict(state=state, queued=queued, phase=None, prompt_tokens=prompt_tokens if busy else None,
                prompt_read=read if state == 'reading' else None,
                prompt_total=prompt_tokens if state == 'reading' else None, generated=generated if busy else None,
                elapsed_s=elapsed if busy else None, reused=reused if busy else None)


def strata_metrics(live, requests=(), at=1795700000.0):
    return dict(engine=dict(version='0.1.66', expert_slots=1077, expert_cache_mib=3444, drafting='off'),
                live=live, requests=list(requests), time=at)


class PolyPressure(unittest.TestCase):
    line = b'strata-poly: host RAM pressure (avail=2904 MiB < soft_floor=3072 MiB): released 8533 MiB of engine host buffers\r\n'

    def test_tail_ignores_old_partial_and_unrelated_data_and_handles_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'strata.log')
            reader = top.PolyPressureLog(path)
            self.assertIsNone(reader.read())
            with open(path, 'wb') as f:
                f.write(self.line)
            self.assertIsNone(reader.read())
            with open(path, 'ab') as f:
                f.write(b'other: ' + self.line + self.line[:29])
            self.assertIsNone(reader.read())
            with open(path, 'ab') as f:
                f.write(self.line[29:] + self.line)
            self.assertEqual(reader.read(), (2, 8533))
            self.assertIsNone(reader.read())
            with open(path, 'wb') as f:
                f.write(self.line.replace(b'8533', b'9'))
            self.assertEqual(reader.read(), (3, 9))

    def test_only_the_poly_listener_uses_the_adjacent_log_and_repeats_replace_one_info_event(self):
        import infrastructure
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'strata.log')
            def describe(pid):
                if pid == 100:
                    return dict(pid=pid, name='python.exe', argv=['server.py', '--config', os.path.join(directory, 'config.json')])
                return dict(pid=pid, name='strata-poly.exe')
            for disabled in (False, True):
                args = ['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:18215']
                monitor = top.Monitor(top.parse_options(args+(['--no-server-log'] if disabled else [])))
                source = monitor.sources[0]
                monitor.apply_ports(1, {18215: 100}, describe, {100: (101, 'strata-poly.exe')})
                reader = source.pressure_log
                if disabled:
                    self.assertIsNone(reader)
                    continue
                self.assertEqual(reader.path, path)
                with open(path, 'wb') as f:
                    f.write(self.line)
                self.assertIsNone(reader.read())
                for i in (1, 2):
                    with open(path, 'ab') as f:
                        f.write(self.line)
                    source.ingest(i, dict(slots=(200, [], None), health_info=dict(service='strata'),
                                          pressure=(reader, reader.read())))
                reports = [(level, text) for at, level, text in monitor.events if 'RAM report' in text]
                self.assertEqual(reports, [('info', 'Poly :18215 RAM report 8533 MiB (#2)')])
                server = monitor.snapshot(2)['servers'][0]
                self.assertEqual(infrastructure.direct_endpoint(server, monitor.processes)['ram_reports'], 2)
                monitor.apply_ports(4, {18215: 100}, describe, {100: (102, 'strata-poly.exe')})
                self.assertIsNone(source.ram_reports)

    def test_no_arbitrary_or_relative_config(self):
        for args in ([], ['--config'], ['--config', 'config.json'], ['--config', 'server.conf']):
            self.assertIsNone(top.poly_run_log(args))


class Basalt(unittest.TestCase):
    """Reduced Basalt 0.9.0 telemetry. No model, network or local configuration is required."""
    def setUp(self):
        self.source = top.LlamaCppSource('http://127.0.0.1:18216', 0.5, None, lambda *args: None)
        self.record = dict(time=100.25, slot=0, id='r_0001', prompt_tokens=750, reused=600, output_tokens=99,
                           prompt_ms=500, decode_tok_s=49.5, ttft_s=0.62, duration_s=2.5, finish='stop')

    def slot(self, **changes):
        row = dict(id=0, n_ctx=131072, is_processing=True, state='decoding', generated=60, ctx_used=810,
                   started=100.25, prompt_tokens=750, prefill_done=750, reused=600, tok_s=44.2, ttft_s=0.62)
        return dict(row, **changes)

    def poll(self, now, slots, records=(), source=None):
        source = source or self.source
        raw = dict(slots=(200, slots, None), metrics=(200, None, None), request_rows=records,
                   props=(200, dict(build_info='basalt 0.9.0', model_alias='test', total_slots=len(slots)), None))
        source.ingest(now, raw)
        return source.view(now)

    def test_windows_discovery_uses_the_child_only_for_a_python_listener(self):
        table = {10: (1, 'python.exe'), 11: (10, 'basalt.exe'), 20: (1, 'pythonw.exe'),
                 21: (20, 'basalt-helper.exe'), 30: (1, 'other.exe'), 31: (30, 'basalt.exe')}
        owners = top.strata_engines({10, 20, 30}, table)
        self.assertEqual(owners, {10: (11, 'basalt.exe')})
        monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:1']))
        source, = monitor.discover(0, {18216: 10, 8080: 20}, {10: 'python.exe', 20: 'pythonw.exe'}, owners)
        monitor.apply_ports(1, {18216: 10}, lambda pid: dict(pid=pid, name=table[pid][1]), owners)
        self.assertEqual(monitor.processes[18216]['pid'], 11)
        self.poll(2, [self.slot()], source=source)
        frame = plain(top.render(monitor.snapshot(2), 120, 30))
        self.assertIn('Basalt 127.0.0.1:18216', frame)
        self.assertIn('44.2', frame)

    def test_early_and_cached_prefill_then_decode(self):
        slot = self.slot(state='prefill', generated=0, prefill_done=None, reused=None, tok_s=0, ttft_s=None)
        first = self.poll(1, [slot])['slots'][0]
        self.assertEqual((first['phase'], first['processed'], first['cached']), ('prefill', None, None))
        self.assertIsNone(first['prefill_rate'])
        mid = self.poll(2, [dict(slot, prefill_done=700, reused=600)])['slots'][0]
        self.assertEqual((mid['processed'], mid['new_total']), (100, 150))
        view = self.poll(3, [self.slot()])
        self.assertEqual((view['engine'], view['engine_version']), ('Basalt', '0.9.0'))
        live = view['slots'][0]
        self.assertEqual(live['task'], first['task'])
        self.assertEqual((live['input'], live['cached'], live['decoded'], live['occupancy']), (750, 600, 60, 810))
        self.assertEqual((live['phase'], live['decode_rate'], live['ttft'], live['ttft_exact']), ('decode', 44.2, 0.62, True))

    def test_racing_polls_and_reused_request_ids(self):
        self.poll(1, [self.slot()], [self.record])
        self.assertFalse(self.source.history)
        next_slot = self.slot(started=110.25)
        view = self.poll(2, [next_slot], [self.record])
        self.assertEqual(len(view['history']), 1)
        row = view['history'][0]
        self.assertEqual((row['new'], row['prefill_rate'], row['decode_rate'], row['engine_first_token_s']),
                         (150, 300, 49.5, 0.62))
        self.assertNotEqual(row['task'], view['slots'][0]['task'])
        idle = dict(id=0, is_processing=False, state='idle', ctx_used=849)
        records = [dict(self.record, time=110.25, finish='cancel', output_tokens=7), self.record]
        for now in (3, 4):
            view = self.poll(now, [idle], records)
            self.assertEqual([(r['status'], r['output']) for r in view['history']], [('cancelled', 7), ('done', 99)])
            self.assertEqual(view['slots'][0]['phase'], 'idle')
        self.source.on_process_change(5, 10, 20)
        view = self.poll(6, [idle], [dict(self.record, time=140.25)])
        self.assertEqual(len({r['task'] for r in view['history']}), 3)

    def test_slots_are_independent_and_missing_cache_is_unknown(self):
        view = self.poll(1, [self.slot(id=0), self.slot(id=1, tok_s=None)],
                         [dict(self.record, time=90.25, reused=None)])
        self.assertEqual([s['decode_rate'] for s in view['slots']], [44.2, None])
        self.assertIsNone(view['history'][0]['new'])
        self.assertIsNone(view['history'][0]['prefill_rate'])

    def test_last_request_telemetry_is_distinct_from_expert_residency(self):
        idle = [dict(id=0, is_processing=False)]
        empty = self.poll(0, idle)
        self.assertIn('expert hits —', top.basalt_line(empty['basalt'], 120))
        record = dict(self.record, hit_rate=0.542, pcie_share=0, ssd_share=None, drafts_accepted=32, drafts_offered=45)
        view = self.poll(1, idle, [record])
        text = top.basalt_line(view['basalt'], 120)
        for item in ('54.2%', 'PCIe 0.0%', 'SSD —', 'drafts 32/45 accepted'):
            self.assertIn(item, text)
        self.source.on_process_change(2, 10, 20)
        self.assertEqual(self.poll(3, idle)['basalt'], {})

    def test_health_identification_and_metrics_failure_leave_slots_live(self):
        raw = dict(health_info=dict(service='basalt'), slots=(200, [self.slot()], None),
                   metrics=(503, None, 'unavailable'))
        self.source.ingest(1, raw)
        view = self.source.view(1)
        self.assertEqual(view['engine'], 'Basalt')
        self.assertEqual(view['slots'][0]['decode_rate'], 44.2)
        self.assertFalse(view['history'])

    def test_fetch_keeps_only_request_figures_and_uses_the_metrics_interval(self):
        calls = []
        def get(path, timeout):
            calls.append(path)
            data = {'/slots': [self.slot()], '/props': dict(build_info='basalt 0.9.0'),
                    '/metrics': dict(requests=[dict(self.record, note='private')], conversation=['private'])}
            return 200, json.dumps(data[path]).encode(), None
        self.source.client.get = get
        raw = self.source.fetch(1)
        self.assertNotIn('private', str(raw))
        self.source.ingest(1, raw)
        self.source.fetch(1.5)
        self.assertEqual(calls.count('/metrics'), 1)
        self.assertEqual(calls.count('/slots'), 2)


class PolyStrata(unittest.TestCase):
    """PolyStrata v0.2.20-poly.5: four-field /slots, the running request and the finished ones in JSON /metrics."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(FIXTURES, 'polystrata-20261126.json'), encoding='utf-8-sig') as handle:
            cls.capture = json.load(handle)

    def source(self):
        events = []
        source = top.LlamaCppSource('http://127.0.0.1:8196', 0.5, None, lambda now, level, text: events.append(text))
        source.test_events = events
        return source

    def ingest(self, source, now, live=None, requests=(), metrics=None, processing=None):
        state = (live or {}).get('state')
        slot = dict(id=0, n_ctx=139264, is_processing=state in ('reading', 'generating') if processing is None else processing,
                    n_prompt_tokens=(live or {}).get('prompt_tokens') or 0)
        raw = dict(slots=(200, [slot], None), slots_received=now,
                   strata=metrics if metrics is not None else strata_metrics(live, requests))
        if source.props is None:
            raw['props'] = (200, dict(model_alias='inkling2-mini', total_slots=1,
                                      default_generation_settings=dict(n_ctx=139264)), None)
            raw['health_info'] = dict(status='ok', service='strata', loaded=True)
        source.ingest(now, raw)
        return source.view(now)

    def test_the_engine_and_its_finished_requests_come_from_the_capture(self):
        source = self.source()
        view = self.ingest(source, 0.0, metrics=self.capture['metrics'])
        self.assertEqual((view['engine'], view['engine_version']), ('Strata', '0.1.66'))
        self.assertEqual(source.test_events, ['Strata 127.0.0.1:8196 online'])
        rows = view['history']
        self.assertEqual([(r['input'], r['cached'], r['new'], r['output']) for r in rows],
                         [(7673, 6043, 1630, 136), (6044, 5674, 370, 60), (5603, 0, 5603, 72)])
        newest = rows[0]
        self.assertEqual((newest['source'], newest['status'], newest['prefill_exact'], newest['decode_exact']), ('metrics', 'done', True, True))
        self.assertAlmostEqual(newest['prefill_rate'], 1630/2.4625, places=3)
        self.assertEqual(newest['decode_rate'], 50.4)
        self.assertEqual(view['strata']['hit_rate'], 0.888)
        self.assertEqual(view['slots'][0]['last']['input'], 7673)          # shown although InferDeck saw none of them
        again = self.ingest(source, 1.0, metrics=self.capture['metrics'])
        self.assertEqual(len(again['history']), 3)                         # the same records are not added twice

    def test_a_running_request_has_phase_progress_and_rates_and_one_exact_history_row(self):
        source = self.source()
        self.ingest(source, 0.0, strata_live())
        reading = dict(state='reading', prompt_tokens=10000, reused=4000)
        self.ingest(source, 1.0, strata_live(read=4000, elapsed=0.1, **reading))
        slot = self.ingest(source, 2.0, strata_live(read=7000, elapsed=1.1, **reading))['slots'][0]
        self.assertEqual((slot['phase'], slot['running'], slot['input'], slot['cached'], slot['new_total'], slot['processed']),
                         ('prefill', True, 10000, 4000, 6000, 3000))
        self.assertTrue(slot['start_seen'])
        slot = self.ingest(source, 3.0, strata_live(read=9500, elapsed=2.1, **reading))['slots'][0]
        self.assertEqual(slot['processed'], 5500)
        self.assertAlmostEqual(slot['prefill_rate'], 5500/2.0, delta=1.0)          # 0 at t=1 to 5 500 at t=3
        generating = dict(state='generating', prompt_tokens=10000, reused=4000)
        self.ingest(source, 4.0, strata_live(generated=20, elapsed=3.1, **generating))
        slot = self.ingest(source, 5.0, strata_live(generated=70, elapsed=4.1, **generating))['slots'][0]
        self.assertEqual((slot['phase'], slot['processed'], slot['decoded'], slot['occupancy']), ('decode', 6000, 70, 10070))
        self.assertAlmostEqual(slot['decode_rate'], 50.0, delta=0.5)
        record = dict(id='a1', time=1795699995.0, duration_s=4.6, finish='stop', prompt_tokens=10000, prompt_total=10000,
                      prompt_read=6000, reused=4000, output_tokens=80, prompt_ms=3000.0, decode_ms=1600.0, decode_tok_s=50.0,
                      hit_rate=0.9, drafts_offered=0, drafts_accepted=0)
        view = self.ingest(source, 6.0, strata_live(), requests=[record])
        self.assertEqual(len(view['history']), 1)
        row = view['history'][0]
        self.assertEqual((row['task'], row['source'], row['input'], row['cached'], row['new'], row['output'], row['status']),
                         (1, 'metrics', 10000, 4000, 6000, 80, 'done'))
        self.assertEqual((row['prefill_rate'], row['decode_rate'], row['prefill_s'], row['decode_s']), (2000.0, 50.0, 3.0, 1.6))
        text = plain(top.render(snapshot_with(source, 6.0), 120, 30))
        self.assertIn("1'077 cached on the GPU (3.4 GiB)", text)
        self.assertIn('last request 90.0% of expert uses from VRAM', text)

    def test_back_to_back_requests_are_told_apart_by_the_elapsed_time(self):
        source = self.source()
        self.ingest(source, 0.0, strata_live())
        self.ingest(source, 1.0, strata_live('generating', 5000, 4000, generated=30, elapsed=3.0))
        view = self.ingest(source, 1.5, strata_live('reading', 5000, 4000, read=4500, elapsed=0.2))
        self.assertEqual(view['slots'][0]['task'], 2)
        self.assertEqual((view['history'][0]['task'], view['history'][0]['end_seen']), (1, False))

    def test_the_live_state_wins_over_a_slot_list_read_just_before(self):
        source = self.source()
        self.ingest(source, 0.0, strata_live())
        slot = self.ingest(source, 1.0, strata_live('reading', 3000, 0, read=1000, elapsed=0.5), processing=False)['slots'][0]
        self.assertEqual((slot['running'], slot['phase'], slot['processed']), (True, 'prefill', 1000))

    def test_polystrata_is_recognised_over_http_and_its_json_metrics_are_read_every_poll(self):
        server = FakeServer()
        server.strata = strata_metrics(strata_live())
        server.slots = [dict(id=0, n_ctx=139264, is_processing=False, n_prompt_tokens=0)]
        source = top.LlamaCppSource(server.url, 0.5, None, lambda *args: None)
        try:
            source.ingest(0.0, source.fetch(0.0))
            self.assertEqual(source.engine, 'Strata')
            self.assertIn('/health', server.hits)
            raw = source.fetch(0.5)
            self.assertIn('strata', raw)
            self.assertNotIn('metrics', raw)                               # not parsed as Prometheus text
            source.ingest(0.5, raw)
            self.assertEqual((source.view(0.5)['engine_version'], source.view(0.5)['metrics_status']), ('0.1.66', 'ok'))
        finally:
            source.client.close()
            server.close()

    def test_the_engine_child_is_found_behind_the_python_listener(self):
        table = {50: (1, 'python.exe'), 100: (50, 'python.exe'), 200: (100, 'strata-poly.exe'), 201: (100, 'strata-vision.exe'),
                 300: (1, 'pythonw.exe'), 400: (1, 'llama-server.exe'), 500: (400, 'strata.exe')}
        self.assertEqual(top.strata_engines({100, 300, 400}, table), {100: (200, 'strata-poly.exe')})

    def test_discovery_and_process_figures_use_the_engine_and_a_new_engine_is_no_restart(self):
        monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:1']))
        names, engines = {100: 'python.exe', 300: 'python.exe'}, {100: (200, 'strata-poly.exe')}
        added = monitor.discover(0.0, {8196: 100, 8000: 300}, names, engines)
        self.assertEqual([source.port for source in added], [8196])
        self.assertEqual(monitor.events[0][2], 'found strata-poly.exe (python.exe) listening on :8196')
        describe = lambda pid: dict(pid=pid, name='strata-poly.exe' if pid >= 200 else 'python.exe')
        monitor.apply_ports(1.0, {8196: 100}, describe, engines)
        self.assertEqual((monitor.pids[8196], monitor.processes[8196]['pid']), (100, 200))
        before = len(monitor.events)
        monitor.apply_ports(2.0, {8196: 100}, describe, {100: (201, 'strata-poly.exe')})
        self.assertEqual(monitor.processes[8196]['pid'], 201)
        self.assertEqual(len(monitor.events), before)                       # no "server process changed"
        source = next(s for s in monitor.sources if s.port == 8196)
        source.ingest(3.0, dict(slots=(200, [dict(id=0, n_ctx=139264, is_processing=False, n_prompt_tokens=0)], None),
                                slots_received=3.0, strata=strata_metrics(strata_live()),
                                props=(200, dict(model_alias='inkling2-mini'), None), health_info=dict(service='strata')))
        self.assertIn('PolyStrata 127.0.0.1:8196', plain(top.render(monitor.snapshot(3.0), 120, 30)))


class RequestStateAcrossReadings(unittest.TestCase):
    """0.4.1: `KeyError: 'total'` seen live on PolyStrata after a reconnect. A busy slot read once without the
    Strata `live` block (first poll after a reconnect, /metrics failed) left a record without `total`, and
    the next poll with /metrics raised in the polling thread; the error then stayed on screen for good."""

    BUSY = dict(id=0, task=None, n_ctx=139264, processing=True, occupancy=48608, cached=None,
                processed=None, decoded=None, remain=None, n_predict=None)

    def busy(self):
        return [dict(self.BUSY)]

    def live(self, state='generating', generated=10, elapsed=5.0):
        return dict(live=strata_live(state, 48608, 48566, read=20000, generated=generated, elapsed=elapsed))

    def test_the_original_failure_a_poll_without_metrics_then_one_with_metrics(self):
        for engine in ('Strata', None):          # None: the call as 0.4.0 made it, without the engine
            adapter = top.SlotAdapter()
            first = adapter.apply(self.busy(), None, engine)[0]
            second = adapter.apply(self.busy(), self.live(), engine)[0]      # 0.4.0: KeyError: 'total'
            self.assertEqual((first['task'], second['task']), (1, 1), engine)
            self.assertEqual((second['phase'], second['decoded']), ('decode', 10))

    def test_a_metrics_failure_inside_a_request_keeps_its_id(self):
        adapter = top.SlotAdapter()
        tasks = [adapter.apply(self.busy(), self.live(elapsed=1.0), 'Strata')[0]['task'],
                 adapter.apply(self.busy(), None, 'Strata')[0]['task'],      # 0.4.0 here: KeyError: 'signature'
                 adapter.apply(self.busy(), None, None)[0]['task'],
                 adapter.apply(self.busy(), self.live(generated=40, elapsed=3.0), 'Strata')[0]['task']]
        self.assertEqual(tasks, [1, 1, 1, 1])
        held = adapter.apply(self.busy(), None, 'Strata')[0]
        self.assertEqual((held['phase'], held['processed'], held['decoded'], held['input']), ('busy', None, None, 48608))

    def test_a_new_request_during_a_metrics_failure_is_still_told_apart(self):
        adapter = top.SlotAdapter()
        adapter.apply(self.busy(), self.live(), 'Strata')
        idle = dict(self.BUSY, processing=False)
        adapter.apply([idle], None, 'Strata')
        self.assertEqual(adapter.apply(self.busy(), None, 'Strata')[0]['task'], 2)
        self.assertEqual(adapter.apply(self.busy(), self.live(), 'Strata')[0]['task'], 2)

    def test_another_engine_on_the_port_does_not_inherit_slot_records(self):
        adapter = top.SlotAdapter()
        values = dict(self.BUSY, cached=100)
        self.assertEqual(adapter.apply([dict(values)], dict(counters={}, scheduler={}), 'NInfer')[0]['task'], 1)
        self.assertEqual(adapter.apply(self.busy(), self.live(), 'Strata')[0]['task'], 2)

    def raw(self, now, live=None, processing=True, strata=True, requests=()):
        slot = dict(id=0, n_ctx=139264, is_processing=processing, n_prompt_tokens=48608)
        raw = dict(slots=(200, [slot], None), slots_received=now)
        if strata:
            raw['strata'] = strata_metrics(live or strata_live(), requests)
        return raw

    def online(self, source, now, raw):
        """A poll as the first one after (re)connecting sends it: /props and /health name the service."""
        raw.update(props=(200, dict(model_alias='inkling2-mini', default_generation_settings=dict(n_ctx=139264)), None),
                   health_info=dict(status='ok', service='strata'))
        source.ingest(now, raw)

    def test_a_reconnect_while_busy_polls_on_without_error_and_keeps_numbers_and_history(self):
        events = []
        source = top.LlamaCppSource('http://127.0.0.1:8194', 0.5, None, lambda now, level, text: events.append(text))
        record = dict(id='9f2c', time=1795699990.0, duration_s=5.0, finish='stop', prompt_tokens=7000, prompt_total=7000,
                      prompt_read=1000, reused=6000, output_tokens=50, prompt_ms=500.0, decode_ms=1000.0, decode_tok_s=50.0)
        self.online(source, 0.0, self.raw(0.0, requests=[record]))
        self.assertEqual([row['task'] for row in source.history], [1])
        source.ingest(1.0, dict(slots=(None, None, 'refused')))                 # the server restarts
        self.assertEqual(source.state, 'offline')
        # first poll back: the fetch still took it for llama.cpp, so /metrics was not read; a request runs already
        self.online(source, 2.0, self.raw(2.0, strata=False))
        self.assertEqual(source.engine, 'Strata')
        busy = dict(state='generating', prompt_tokens=48608, reused=48566)
        source.ingest(2.5, self.raw(2.5, strata_live(generated=10, elapsed=5.0, **busy), requests=[record]))
        source.ingest(3.0, self.raw(3.0, strata_live(generated=30, elapsed=5.5, **busy), requests=[record]))
        slot = source.view(3.0)['slots'][0]
        self.assertEqual((slot['task'], slot['phase'], slot['decoded']), (2, 'decode', 30))   # not 1 again
        done = dict(record, id='77ab', prompt_tokens=48608, prompt_total=48608, prompt_read=42, reused=48566, output_tokens=40)
        source.ingest(4.0, self.raw(4.0, processing=False, requests=[done, record]))
        self.assertEqual([(row['task'], row['input']) for row in source.history], [(2, 48608), (1, 7000)])
        self.assertEqual(events, ['Strata 127.0.0.1:8194 online', 'Strata 127.0.0.1:8194 offline (refused)',
                                  'Strata 127.0.0.1:8194 back online'])

    def test_a_failing_poll_is_shown_with_its_time_and_leaves_the_screen_once_it_works_again(self):
        monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', 'http://127.0.0.1:1']))
        monitor.sources = []
        calls = []

        class Flaky:
            label, interval = '127.0.0.1:8194', 0.0
            client = types.SimpleNamespace(close=lambda: None)

            def fetch(self, now):
                return {}

            def ingest(self, now, raw):
                calls.append(now)
                if len(calls) <= 2:
                    raise KeyError('total')
                monitor.stop.set()

            def next_poll(self, now):
                return now

        source = Flaky()
        # two failing polls, inspected before the third one
        monitor.fault(10.0, source.label, KeyError('total'))
        monitor.fault(12.0, source.label, KeyError('total'))
        snap = monitor.snapshot(12.0)
        self.assertEqual({k: (v['count'], v['first'], v['last']) for k, v in snap['faults'].items()},
                         {'127.0.0.1:8194': (2, 10.0, 12.0)})
        lines = plain(top.render(snap, 120, 30)).split('\n')
        wall = lambda at: top.clock(at+snap['wall_offset'])
        self.assertTrue(any(f"{wall(12.0)}  127.0.0.1:8194: KeyError: 'total' (2× since {wall(10.0)})" in line for line in lines))
        self.assertIn("! 1 failing: 127.0.0.1:8194", lines[-1])
        monitor.recovered(13.0, source.label)
        snap = monitor.snapshot(13.0)
        self.assertEqual(snap['faults'], {})
        self.assertEqual(monitor.events[0][1:], ('warn', "127.0.0.1:8194: KeyError: 'total' (2× in 2.0 s), working again"))
        self.assertNotIn('failing', plain(top.render(snap, 120, 30)).split('\n')[-1])
        # the polling thread itself: errors are recorded as faults and cleared by the next good poll
        calls.clear()
        monitor.stop.clear()
        monitor._source_loop(source)
        self.assertEqual(len(calls), 3)
        self.assertEqual(monitor.faults, {})
        self.assertEqual(monitor.events[0][1], 'warn')
        self.assertRegex(monitor.events[0][2], r"^127\.0\.0\.1:8194: KeyError: 'total' \(2× in .+\), working again$")
        self.assertEqual(monitor.errors, {})                                   # not a permanent device error any more


class PrefillKinds(unittest.TestCase):
    """Cold (nothing cached), mixed, warm (everything cached) or unknown; a long cold prefill has blue digits."""

    def test_the_kind_follows_the_cache_split_and_is_unknown_when_it_does_not_add_up(self):
        kind = top.prefill_kind
        self.assertEqual([kind(0, 238132), kind(107070, 7933), kind(5000, 0), kind(None, 10), kind(10, None)],
                         ['C', 'M', 'W', '?', '?'])
        self.assertEqual((kind(0, 0), kind(-1, 5), kind(100, 20, 120), kind(100, 20, 130), kind(100, None, 130)),
                         ('?', '?', 'M', '?', 'M'))
        row = dict(input=33120, cached=0, new=33120)
        self.assertEqual(top.row_prefill_kind(row), 'C')
        self.assertEqual(top.row_prefill_kind(dict(row, input=40000)), '?')                  # does not add up
        self.assertEqual(top.row_prefill_kind(dict(row, input=40000, input_derived=40000)), 'C')   # not a check

    def test_a_running_prefill_is_cold_or_mixed_from_its_first_new_tokens_and_warm_only_when_stated(self):
        slot = dict(cached=0, processed=0, new_total=None, input=None, input_basis=None, input_approx=False)
        self.assertEqual(top.slot_prefill_kind(slot), '?')                   # llama.cpp without a log, no batch yet
        self.assertEqual(top.slot_prefill_kind(dict(slot, processed=512)), 'C')
        self.assertEqual(top.slot_prefill_kind(dict(slot, cached=9000, processed=512)), 'M')
        stated = dict(slot, cached=9000, input=9000, input_basis='engine', new_total=0)
        self.assertEqual(top.slot_prefill_kind(stated), 'W')
        self.assertEqual(top.slot_prefill_kind(dict(stated, input_approx=True)), '?')        # ≈ length: no W from it

    def test_the_recorded_cold_ninfer_prefill_is_blue_and_its_history_rows_carry_the_letters(self):
        case = RecordedNInfer()
        case.setUpClass()
        truth = case.truth[42]                                               # 33 120 tokens, nothing cached
        source = top.LlamaCppSource('http://127.0.0.1:8195', 1.0, None, lambda *args: None)
        at = None
        for record in case.records:
            feed_ninfer(source, record)
            at = record['t']
            if record['t'] > truth['start']+20:
                break
        frame = top.render(snapshot_with(source, at), 120, 30)
        text = plain(frame)
        self.assertIn('COLD PREFILL tok/s · live', text)
        self.assertIn('task 6  ·  cold prefill  ·  request', text)
        legend = next(line for line in frame if 'COLD PREFILL' in line)
        self.assertIn(top.COLD_BLUE+top.BOLD+'COLD PREFILL', legend)
        self.assertTrue(any(top.COLD_BLUE in line and '█' in top.ANSI.sub('', line) for line in frame[:6]))
        for record in case.records[case.records.index(record)+1:]:
            feed_ninfer(source, record)
            at = record['t']
        frame = top.render(snapshot_with(source, at), 120, 30)
        lines = plain(frame).split('\n')
        rows = {line.split()[0]: line for line in lines if line[:7].strip().isdigit()}
        self.assertIn('0.0% C', rows['6'])
        self.assertIn('99.9% M', rows['7'])
        self.assertIn('last done 973.9 C', plain(frame))                    # the last sized prefill was the cold one
        # the capture ends in task 8: 65 601 new tokens behind 287 cached ones (0.4 %): mixed, but blue
        self.assertIn("input   65'888 tok = 287 cached (0.4%) + 65'601 new", plain(frame))
        legend = next(line for line in frame if 'MIXED PREFILL' in line)
        self.assertIn(top.COLD_BLUE+top.BOLD+'MIXED PREFILL', legend)

    def test_a_short_cold_or_a_mixed_prefill_keeps_yellow_digits(self):
        source = top.LlamaCppSource('http://127.0.0.1:8196', 0.5, None, lambda *args: None)
        case = PolyStrata()
        case.ingest(source, 0.0, strata_live())
        for name, reused in (('COLD', 0), ('MIXED', 90000)):
            case.ingest(source, 1.0, strata_live('reading', 100000, reused, read=reused+2000, elapsed=1.0))
            frame = top.render(snapshot_with(source, 1.0), 120, 30)
            legend = next(line for line in frame if f'{name} PREFILL' in line)
            if name == 'COLD':
                self.assertIn(top.COLD_BLUE, legend)                         # 100 000 new: long and cold
            else:
                self.assertIn(top.YELLOW+top.BOLD+'MIXED PREFILL', legend)
            case.ingest(source, 2.0, strata_live())
        case.ingest(source, 3.0, strata_live('reading', 3000, 0, read=1000, elapsed=1.0))
        legend = next(line for line in top.render(snapshot_with(source, 3.0), 120, 30) if 'COLD PREFILL' in line)
        self.assertIn(top.YELLOW+top.BOLD+'COLD PREFILL', legend)          # 3 000 new: cold but short


class NewerLlamaCpp(unittest.TestCase):
    """llama.cpp b12651 no longer logs 'new prompt … task.n_tokens', 'cached n_tokens' and 'init sampler'."""

    def read_log(self, path):
        log = top.LlamaLog(path, 0.0)
        while True:
            chunk = log.read()
            if chunk is None:
                return log
            log.parse(chunk[0], 1000.0, live=False)

    def test_requests_are_recognised_in_the_b12651_log(self):
        log = self.read_log(os.path.join(FIXTURES, 'b12651-server.log'))
        self.assertEqual(sorted(log.tasks), [4716, 5158, 5234])
        self.assertTrue(all(record['done'] for record in log.tasks.values()))
        record = log.tasks[5234]
        self.assertEqual((record['prompt_new'], record['eval_tokens'], record['ctx_end'], record['input_derived']),
                         (33280, 78, 65965, 65888))
        self.assertEqual(log.tasks[4716]['input_derived'], 33120)

    def test_logged_progress_fractions_bound_the_input_length(self):
        points = self.read_log(os.path.join(FIXTURES, 'b12651-server.log')).tasks[5234]['progress_points']
        for count in (1, 3, 10, len(points)):
            low, high = top.input_bounds(32608, points[:count])
            self.assertTrue(low <= 65888 <= high, (count, low, high))
        self.assertLess(high-low, 0.002*65888)
        self.assertIsNone(top.input_bounds(None, points))
        self.assertIsNone(top.input_bounds(0, []))

    def test_prefill_shows_the_bounded_length_as_approximate(self):
        source = top.LlamaCppSource('http://127.0.0.1:8195', 0.5, None, lambda *args: None)
        source.log = top.LlamaLog('unused.log', 0.0)
        lines = [b'1.00.000.000 I slot launch_slot_: id  0 | task 9 | processing task, is_child = 0',
                 b'1.02.000.000 I slot print_timing: id  0 | task 9 | prompt processing, n_tokens =   2048, progress = 0.53, t =   2.00 s / 1024.00 tokens per second',
                 b'1.04.000.000 I slot print_timing: id  0 | task 9 | prompt processing, n_tokens =   4096, progress = 0.56, t =   4.00 s / 1024.00 tokens per second']
        source.log.parse(b'\n'.join(lines)+b'\n', 0.0, live=False)
        view = feed(source, 5.0, [busy(task=9, cached=32608, processed=4096, occupancy=37216, decoded=0)])
        slot = view['slots'][0]                  # true length 65 888: (32608+4096)/65888 = 0.557
        self.assertTrue(slot['input_approx'])
        self.assertLess(abs(slot['input']-65888)/65888, 0.02)
        text = plain([top.input_line(slot, 'prefill', 120)])
        self.assertIn('input   ≈ 6', text)
        self.assertIn("32'608 cached", text)

    def test_a_wide_bound_shows_only_the_logged_fraction(self):
        source = top.LlamaCppSource('http://127.0.0.1:8195', 0.5, None, lambda *args: None)
        source.log = top.LlamaLog('unused.log', 0.0)
        source.log.parse(b'1.00.000.000 I slot launch_slot_: id  0 | task 9 | processing task, is_child = 0\n'
                         b'1.02.000.000 I slot print_timing: id  0 | task 9 | prompt processing, n_tokens =   1323, '
                         b'progress = 0.04, t =   3.73 s / 354.33 tokens per second\n', 0.0, live=False)
        slot = feed(source, 5.0, [busy(task=9, cached=0, processed=1323, occupancy=1835, decoded=0)])['slots'][0]
        self.assertIsNone(slot['input'])
        self.assertEqual(slot['progress'], 0.04)
        text = plain([top.input_line(slot, 'prefill', 120)])
        self.assertIn("≥ 1'835", text)
        self.assertIn('4% of the input (server log)', text)

    def test_a_log_without_recognised_requests_is_reported(self):
        source = top.LlamaCppSource('http://127.0.0.1:8195', 0.5, None, lambda *args: None)
        source.log = top.LlamaLog('unused.log', 0.0)
        source.log.parse(b''.join(b'1.00.000.%03d I slot some_function: id  0 | task 9 | a line of a future format\n' % n
                                  for n in range(25)), 0.0, live=False)
        view = feed(source, 5.0, [busy(task=9, cached=0, processed=10, decoded=0)])
        self.assertEqual(view['log']['state'], 'no request lines')
        self.assertIn('log no request lines', plain(top.render(snapshot_with(source, 5.0), 120, 30)))

    def test_polled_b12651_requests_get_exact_figures_from_metrics(self):
        source = top.LlamaCppSource('http://127.0.0.1:8195', 1.0, None, lambda *args: None)
        replay(source, load_jsonl('b12651-slots.jsonl'))
        rows = {row['task']: row for row in source.history}
        self.assertEqual((rows[5234]['input'], rows[5234]['cached'], rows[5234]['new']), (65888, 32608, 33280))
        self.assertTrue(rows[5234]['prefill_exact'])
        self.assertAlmostEqual(rows[5234]['prefill_s'], 109.3, delta=0.1)
        self.assertEqual((rows[5935]['input'], rows[5935]['new']), (82272, 16896))
        self.assertEqual(source.engine, 'llama.cpp')


class Headline(unittest.TestCase):
    def test_led_temperature_is_three_rows_of_nine_columns(self):
        for value in (None, 7, 64, 99, 100, 123):
            rows = top.led_temperature(value, top.GREEN, ghost=False)
            self.assertEqual([top.visible(row) for row in rows], [9, 9, 9], value)
        blank = [top.ANSI.sub('', row) for row in top.led_temperature(None, top.GREEN, ghost=False)]
        self.assertEqual(blank, [' '*9]*3)
        below, above = (plain(top.led_temperature(v, top.GREEN, ghost=False)) for v in (99, 100))
        self.assertTrue(all(line[0] == ' ' for line in below.split('\n')))               # no leading 1 below 100
        self.assertTrue(all(line[0] != ' ' for line in above.split('\n')[:2]))

    def test_temperature_fields_show_now_peak_and_watts(self):
        snap = demo_frame(120, 30, 40.0)
        rows = top.temperature_fields(snap, ghost=False)
        self.assertEqual([top.visible(row) for row in rows], [2*top.LED_TEMP_WIDTH+2]*3)
        text = [top.ANSI.sub('', row) for row in rows]
        self.assertIn('GPU°C', text[0])
        self.assertIn('CPU°C', text[0])
        self.assertRegex(text[1], r'pk ?\d+ .*pk ?\d+')
        self.assertRegex(text[2], r'\d+ W .*\d+ W')
        snap['cpu']['temp'] = None                                                      # no CPU sensor: one field
        self.assertEqual(top.visible(top.temperature_fields(snap, ghost=False)[0]), top.LED_TEMP_WIDTH)
        snap['gpus'] = []
        self.assertIsNone(top.temperature_fields(snap))

    def test_headline_keeps_its_width_with_and_without_temperatures(self):
        for width in (100, 117, 118, 120, 160):
            for at in (21.0, 40.0, 60.0):
                lines = top.render(demo_frame(width, 30, at), width, 30)
                self.assertEqual({top.visible(line) for line in lines}, {width}, (width, at))
                text = plain(lines)
                self.assertEqual('GPU°C' in text, width >= 118, (width, at))

    def test_a_five_character_rate_fits_beside_the_temperatures(self):
        source = top.LlamaCppSource('http://127.0.0.1:8194', 0.5, None, lambda *args: None)
        base = dict(slot=0, source='metrics', output=50, ctx_end=None, n_predict=None, decode_s=2.0, decode_rate=111.9,
                    prefill_exact=True, decode_exact=True, output_exact=True, status='done')
        source.history.appendleft(dict(base, task=1, end=1.0, input=33120, cached=0, new=33120, prefill_s=80.5, prefill_rate=411.4))
        feed(source, 3.0, [busy(task=2, cached=64783, processed=32, decoded=40)])
        monitor = top.Monitor(top.parse_options(['--no-gpu', '--no-ollama', '--llamacpp-url', source.url]))
        monitor.sources = [source]
        monitor.apply_gpus(3.0, [dict(index=0, name='GPU', vram_total=8*top.GIB, vram_used=6*top.GIB, util=50, temperature=64,
                                      power=38.0, power_limit=85.0, clock_sm=2000, slowdown=102, throttle=[])])
        monitor.apply_sensors(3.0, dict(cpu_temp=82.0, cpu_power=38.0, zone='z', zones=['z']))
        text = plain(top.render(monitor.snapshot(3.5), 120, 30))
        self.assertIn('last done 111.9 ', text)
        self.assertIn('last done 411.4 ', text)
        self.assertIn('GPU°C', text)
        legend = next(line for line in text.split('\n') if 'tok/s · live' in line)
        self.assertNotIn('prefill', legend.replace('PREFILL', ''))            # 32 new tokens: no prefill average shown

    def test_tiny_prefill_rates_are_marked_and_not_used_as_last_done(self):
        source = top.LlamaCppSource('http://127.0.0.1:8195', 0.5, None, lambda *args: None)
        base = dict(slot=0, source='metrics', output=50, ctx_end=None, n_predict=None, decode_s=2.0, decode_rate=25.0,
                    prefill_exact=True, decode_exact=True, output_exact=True, status='done')
        source.history.appendleft(dict(base, task=1, end=1.0, input=33120, cached=0, new=33120, prefill_s=97.4, prefill_rate=340.0))
        source.history.appendleft(dict(base, task=2, end=2.0, input=33204, cached=33185, new=19, prefill_s=0.55, prefill_rate=34.8))
        feed(source, 3.0, [released(2, 33260)])
        text = plain(top.render(snapshot_with(source, 3.0), 120, 30))
        self.assertIn('(34.8)', text)
        prefill_row = next(line for line in text.split('\n') if ' prefill ' in line and 'tok/s' in line)
        self.assertIn('last done 340.0', prefill_row)


class NvmlSample(unittest.TestCase):
    """The NVML reader against a stand-in library: what one sample holds and how many calls it takes."""

    class Library:
        def __init__(self):
            self.calls = []

        def nvmlDeviceGetMemoryInfo(self, handle, memory):
            self.calls.append('memory')
            memory._obj.total, memory._obj.used = 8 * top.GIB, 7 * top.GIB
            return 0

        def nvmlDeviceGetUtilizationRates(self, handle, utilization):
            self.calls.append('utilization')
            utilization._obj.gpu, utilization._obj.memory = 71, 48
            return 0

        def reasons(self, handle, mask):
            self.calls.append('reasons')
            mask._obj.value = 0x4
            return 0

        def __getattr__(self, name):                    # the readings that return one unsigned number
            values = dict(nvmlDeviceGetPowerUsage=63700, nvmlDeviceGetEnforcedPowerLimit=75000,
                          nvmlDeviceGetTemperature=66, nvmlDeviceGetClockInfo=2400)
            if name not in values:
                raise AttributeError(name)

            def call(handle, *args):
                self.calls.append(name)
                args[-1]._obj.value = values[name]
                return 0
            return call

    def test_a_sample_keeps_nvml_memory_share_without_another_call(self):
        nvml = top.Nvml.__new__(top.Nvml)
        nvml.lib = self.Library()
        nvml.handles, nvml.names, nvml.slowdown, nvml.limits = [object()], ['NVIDIA test GPU'], [102], [(87, 89)]
        nvml.reasons = nvml.lib.reasons
        sample, = nvml.sample()
        self.assertEqual((sample['util'], sample['mem_busy'], sample['power'], sample['throttle']),
                         (71, 48, 63.7, ['power cap']))
        self.assertEqual(sorted(nvml.lib.calls), sorted(
            ['memory', 'utilization', 'reasons', 'nvmlDeviceGetPowerUsage', 'nvmlDeviceGetEnforcedPowerLimit',
             'nvmlDeviceGetTemperature', 'nvmlDeviceGetClockInfo']))            # each reading once per sample


if __name__ == '__main__':
    unittest.main()
