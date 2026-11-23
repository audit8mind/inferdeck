"""Tests for InferDeck. Standard library only:  python -m unittest -v test_inferdeck

Fake llama.cpp and Ollama servers run on free localhost ports, and a recorded read-only capture of a
real llama.cpp b12588 server (tests/fixtures) is replayed through the trackers. No inference request,
GPU or network is needed. The Windows API tests are skipped on other systems.
"""
import http.server
import json
import os
import random
import socket
import sys
import tempfile
import threading
import time
import unittest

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
                    return self.reply(200, '{"status":"ok"}')
                if self.path == '/props':
                    return self.reply(200, json.dumps(dict(model_alias='fake-model', model_ftype='Q4_K_M - 4.5 bpw',
                        total_slots=1, default_generation_settings=dict(n_ctx=4096))))
                if self.path == '/slots':
                    if owner.slots_delay:
                        time.sleep(owner.slots_delay)
                    return self.reply(200, json.dumps(owner.slots))
                if self.path == '/metrics':
                    if not owner.serve_metrics:
                        return self.reply(501, 'metrics disabled')
                    text = ''.join(f'# TYPE llamacpp:{k} counter\nllamacpp:{k} {v}\n' for k, v in owner.metrics.items())
                    return self.reply(200, text, 'text/plain')
                if self.path == '/api/ps':
                    return self.reply(200, json.dumps(dict(models=[dict(name='qwen3:8b', size=6*2**30, size_vram=5*2**30,
                        expires_at='2099-01-01T00:00:00Z', details=dict(parameter_size='8.2B', quantization_level='Q4_K_M'))])))
                self.reply(404, 'not found')

            def reply(self, code, body, kind='application/json'):
                data = body.encode()
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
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
        self.assertEqual(view['history'][0]['status'], 'unseen end')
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
            options = top.parse_options(['--no-gpu', '--interval', '250', '--llamacpp-url', self.server.url,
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

    def gpu(self, temperature, throttle=()):
        return [dict(index=0, name='NVIDIA GeForce NVIDIA GPU', vram_total=8*top.GIB, vram_used=6*top.GIB, util=50,
                     temperature=temperature, power=40.0, power_limit=85.0, clock_sm=2000, slowdown=87, throttle=list(throttle))]

    def test_temperature_warnings_have_hysteresis_and_peaks_are_kept(self):
        for t, temp in enumerate([70, 81, 82, 86, 84, 82, 78, 76, 81]):
            self.monitor.apply_gpus(float(t), self.gpu(temp))
        texts = [text for _, _, text in reversed(self.monitor.events)]
        self.assertEqual(texts, ['GPU 0 81°C ≥ warning 80°C', 'GPU 0 86°C ≥ alarm 85°C', 'GPU 0 back to 76°C',
                                 'GPU 0 81°C ≥ warning 80°C'])
        snap = self.monitor.snapshot(9.0)
        self.assertEqual(snap['gpus'][0]['temp_peak'], (86, 3.0))
        self.assertEqual(snap['gpus'][0]['above_warn'], 6.0)
        footer = plain(top.render(snap, 120, 30)).split('\n')[-1]
        self.assertIn('! GPU 0 81°C (peak 86°C', footer)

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

    def test_gpu_memory_counters_return_numbers_when_available(self):
        try:
            counters = top.GpuMemoryCounters()
        except OSError:
            self.skipTest('GPU memory counters not available')
        sample = counters.sample()
        self.assertIn('processes', sample)
        for values in sample['adapters'].values():
            self.assertGreaterEqual(values['dedicated'], 0)


if __name__ == '__main__':
    unittest.main()
