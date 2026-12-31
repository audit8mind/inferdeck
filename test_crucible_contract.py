"""Standalone synthetic regression checks for the Crucible adapter.

python -B test_crucible_contract.py [path-to-inferdeck] [-v]
The default is the adjacent checkout. Uses no port, credentials, SSH or inference.
Test optional KV visibility, disagreeing snapshots and turn accounting.
"""
from pathlib import Path
import json
import re
import sys
import time
import unittest
import tempfile
from types import SimpleNamespace
from unittest import mock

DEFAULT = Path(__file__).resolve().parent
target = DEFAULT
if __name__ == "__main__" and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    target = Path(sys.argv.pop(1)).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(target))
import host_probe as probe
import infrastructure as infra
import inferdeck as deck
import test_infrastructure as existing

for module in (probe, infra, deck, existing):
    if Path(module.__file__).resolve().parent != target.resolve():
        raise RuntimeError("Unexpected source directory for " + module.__name__)


class CrucibleContract(unittest.TestCase):
    def test_delayed_pool_on_admission_and_newer_health(self):
        data = self.snapshot(1, [], [5])
        pool = data["crucible_kv_pool"]
        pool.update(sample_age_s=.32, before_health=True)
        view, frame = self.frame(data)
        self.assertIn("KV stale", frame)
        self.assertIsNone(view["crucible_kv_pool"])
        self.assertIn("req-5", frame)
        # The pool can be newer than a health read, even when the counts differ.
        pool.update(before_health=False, sample_age_s=1.8)
        view, frame = self.frame(data)
        self.assertIn("sample 1.8s", frame)
        self.assertNotIn("current 1.8s", frame)

    def test_first_turn_and_async_completion_do_not_revive_old_gauge(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        host, ep = fixture.host, fixture.ep
        data = dict(self.snapshot(2, [12, 13], [12, 13]), owner_pid=51)
        for event in data["crucible_live"]:
            event.update(active_decoders=2)
        host.ingest("Inference", data, 11)
        self.assertEqual(ep.view(11, True)["active_decoders"], 2)
        record, _ = self.turn()
        record.update(instance=51)
        packet = dict(endpoint="Inference", instance=51, engine="crucible", pid=51, journal=[record])
        host.ingest("!journal", packet, 11.1)
        view = ep.view(11.2, True)
        self.assertIsNone(view["active_decoders"])
        self.assertIsNone(view["requests_processing"])
        self.assertIsNone(view["crucible_kv_pool"])
        self.assertEqual([s["task"] for s in view["slots"] if s["running"]], [13])
        self.assertEqual(ep.at, 11)
        host.ingest("Inference", data, 12)  # late packet prepared before completion
        host.ingest("!journal", packet, 12.1)
        view = ep.view(12.2, True)
        self.assertEqual(len(view["history"]), 1)
        self.assertEqual(view["kv_warning"], "KV stale")
        self.assertIsNone(view["active_decoders"])
        host.ingest("Inference", dict(data, owner_pid=52), 13)
        self.assertEqual(ep.view(13, True)["active_decoders"], 2)

    def test_recovery_bounded_by_log_identity_and_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            proc = root / "76"
            (proc / "fd").mkdir(parents=True)
            stat = proc / "stat"
            stat.write_text("76 (demo) " + "0 " * 19 + "1")
            path = proc / "fd" / "2"
            path.write_bytes(b'crucible_turn {"request_id":5}\n')
            monitor = probe.CrucibleJournal()
            monitor.pid = 76
            seen = []
            monitor.publish = lambda pid, rec: seen.append((pid, rec))
            start = monitor.checkpoint(76, root)
            self.assertIsNotNone(start)
            with path.open("ab") as f:
                f.write(b'crucible_decode {"request_id":6,"active_decoders":1}\n'
                        b'crucible_turn {"request_id":6,"cont_request_id":7,"prompt":"PRIVATE"}\n')
                expected = f.tell()
                f.write(b'crucible_turn {"request_id":8')
            self.assertEqual(monitor.recover(76, start, root), expected)
            self.assertEqual([(pid, r["request"]) for pid, r in seen], [(76, "r6")])
            self.assertFalse(monitor.live)
            self.assertNotIn("PRIVATE", repr(seen))
            row = infra.journal_row(seen[0][1], 100)
            self.assertEqual(row["also_retired"], ["r7"])
            self.assertEqual(deck.completion_clock(row, 20), "—")
            stat.write_text("76 (demo) " + "0 " * 19 + "2")
            self.assertIsNone(monitor.recover(76, start, root))
            stat.write_text("76 (demo) " + "0 " * 19 + "1")
            path.write_bytes(b"")
            self.assertIsNone(monitor.recover(76, start, root))
            self.assertEqual(len(seen), 1)

    def test_journal_catchup_cannot_replay_an_old_live_phase(self):
        follow = probe.CrucibleJournal()
        p = SimpleNamespace(stdout=[
            '2024-03-01T00:00:00.999999+00:00 demo: crucible_turn {"request_id":5}\n',
            '2024-03-01T00:00:01.124500+00:00 demo: crucible_decode {"request_id":6,"active_decoders":1}\n'])
        follow.pid, follow.process = 71, p
        follow.read(p, 1800000000)
        self.assertEqual([r["request"] for r in follow.records], ["r5"])
        self.assertFalse(follow.live)
        follow.process = None
        follow.read(p, 1800000000)
        self.assertEqual(len(follow.records), 1)

    def test_discovered_crucible_to_gufo_same_port_and_late_packet(self):
        host = infra.RemoteHost(dict(name="Box", endpoints=[], ssh="example"),
                                deck.LlamaCppSource, deck.parse_prometheus)
        old = (8790, "127.0.0.1", "crucible", 55)
        new = (8790, "127.0.0.1", "gufo", 56)
        def scan(key, now):
            cfg = dict(name="Demo", port=key[0], adapter=key[2])
            host.ingest("!discovery", dict(available=True, listeners=[(key, cfg)]), now)
        scan(old, 1)
        data = dict(self.snapshot(1, [12], [12]), owner_pid=55)
        data["crucible_live"][0].update(active_decoders=1)
        host.ingest(old, data, 2)
        self.assertEqual(host.view(2)["endpoints"][0]["active_decoders"], 1)
        scan(new, 3)
        host.ingest(new, dict(engine="gufo", owner_pid=56, health_status=200, model_status=200,
                              models=["fixture"], health="ok", slots_status=200,
                              slots=[dict(id=0, n_ctx=4096, is_processing=False)]), 4)
        host.ingest(old, data, 5)
        record, _ = self.turn()
        host.ingest("!journal", dict(endpoint=list(old), engine="crucible", pid=55,
                                     instance=55, journal=[dict(record, instance=55)]), 5)
        view = host.view(5)
        ep, = view["endpoints"]
        self.assertEqual(ep["engine"], "gufo")
        self.assertFalse(ep["history"])
        self.assertEqual(view["retired"][0]["task"], 12)
        self.assertIsNone(ep.get("active_decoders"))
        self.assertIsNone(ep.get("crucible_kv_pool"))
        self.assertEqual(len(ep["slots"]), 1)
        self.assertNotIn("request_label", ep["slots"][0])

    def test_unmatched_gpu_pid_during_loading_has_no_endpoint_claim(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.ep.ingest(10, dict(self.snapshot(0, [], []), owner_pid=40))
        fixture.ep.gone = True
        host = fixture.host.view(11)
        host.update(process_rows=[dict(pid=42, name="crucible", ports=[])])
        snap = dict(now=11, wall_offset=0, hosts=[host])
        plain = deck.ANSI.sub("", "\n".join(deck.infrastructure_frame(snap, 120, 48, {})))
        self.assertIn("GPU · no endpoint match", plain)
        self.assertIn("offline", plain)
        self.assertNotIn("decoders 0", plain)

    def test_recovered_primary_and_continuation_retire_before_first_poll(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        turn, _ = self.turn(cont_request_id=13)
        turn.update(instance=75, recovered=True)
        data = dict(self.snapshot(1, [13], []), owner_pid=75)
        fixture.host.ingest("!journal", dict(endpoint="Inference", engine="crucible",
                            pid=75, instance=75, journal=[turn]), 10)
        fixture.host.ingest("Inference", data, 11)
        v = fixture.ep.view(11, True)
        self.assertEqual(v["kv_warning"], "KV stale")
        self.assertIsNone(v["history"][0]["end_wall"])
        self.assertFalse(any(s.get("task") for s in v["slots"]))
        fixture.host.ingest("Inference", dict(self.snapshot(1, [14], []), owner_pid=75), 12)
        self.assertEqual(fixture.ep.view(12, True)["slots"][0]["task"], 14)

    def test_redirected_stderr_uses_current_regular_log_only(self):
        follow = probe.CrucibleJournal.follow_command
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            proc = root / "83"
            (proc / "fd").mkdir(parents=True)
            (proc / "cgroup").write_text("0::/user.slice/user@1000.service/demo")
            fd = proc / "fd" / "2"
            log = root / "engine.log"
            log.touch()
            with mock.patch.object(probe.os, "readlink", return_value=str(log)):
                self.assertEqual(follow(83, root)[:2], ["journalctl", "--user"])
                probe.os.link(log, fd)
                command = follow(83, root)
                self.assertEqual(command[:4], ["tail", "-n", "0", "-f"])
                self.assertEqual(command[-2:], ["--pid=83", str(log)])
                log.rename(root / "rotated.log")
                log.touch()
                self.assertEqual(follow(83, root)[0], "journalctl")
            self.assertEqual(follow(99, root)[-1], "_PID=99")

    def test_differently_named_stderr_log_is_followed(self):
        """Crucible 0.61 units may redirect stderr to any log name; the file itself is what counts."""
        follow = probe.CrucibleJournal.follow_command
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            proc = root / "84"
            (proc / "fd").mkdir(parents=True)
            (proc / "cgroup").write_text("0::/user.slice/user@1000.service/demo")
            log = root / "rollback-256.log"
            log.touch()
            fd = proc / "fd" / "2"
            probe.os.link(log, fd)
            with mock.patch.object(probe.os, "readlink", return_value=str(log)):
                command = follow(84, root)
                self.assertEqual(command[:4], ["tail", "-n", "0", "-f"])
                self.assertEqual(command[-2:], ["--pid=84", str(log)])

    def test_redirected_events_are_live_and_filtered(self):
        listener = probe.CrucibleJournal()
        listener.read(SimpleNamespace(stdout=[
            'unrelated line\n',
            'crucible_prefill {"request_id":1,"done":60,"total":60,"elapsed_s":2}\n',
            'crucible_decode {"request_id":1,"completion_tokens":70,"elapsed_s":2,"prompt":"PRIVATE"}\n',
        ]))
        self.assertEqual(listener.live[1]["decode_rate"], 35)
        self.assertEqual(listener.live[1]["prompt_tokens"], 60)
        listener.read(SimpleNamespace(stdout=[
            'crucible_turn {"request_id":1,"completion_tokens":70,"decode_s":2,"text":"PRIVATE"}\n',
        ]))
        self.assertFalse(listener.live)
        self.assertEqual(listener.records[0]["decode_tps"], 35)
        self.assertNotIn("PRIVATE", repr(listener.records))

    def snapshot(self, active, pool_ids, events, status=200):
        sessions = dict(max_streams=4, active_streams=len(pool_ids), items=[
            dict(id=f"req-{i}", state="decode", prompt_tokens=123,
                 generated_tokens=20, content="PRIVATE_SENTINEL") for i in pool_ids
        ])
        paths = {
            "/v1/models": (200, dict(crucible_version="0.56.0",
                                    data=[dict(id="fixture", owned_by="crucible")])),
            "/health": (200, dict(status="ok", active=active, queued=0, sessions=4, context=393216)),
            "/metrics": (200, f"crucible_active_requests {active}\n"),
            "/v1/crucible/kv-pool": (status, dict(supported=True, timestamp_s=time.time(), sessions=sessions) if status == 200 else None),
        }
        result = probe.poll_endpoint(dict(name="Inference", adapter="crucible", port=8790),
                                     lambda port, path, headers: paths[path])
        result["crucible_live"] = [
            dict(request_id=i, phase="decode", decode_rate=50, age_s=0.2, generated_tokens=20)
            for i in events
        ]
        self.assertNotIn("PRIVATE_SENTINEL", json.dumps(result))
        return result

    def frame(self, data):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        now = time.monotonic()
        fixture.host.ingest("Inference", data, now)
        frame = deck.ANSI.sub("", "\n".join(deck.render(fixture.monitor.snapshot(now), 145, 66,
                                                      {"infrastructure": True})))
        view = fixture.ep.view(now, True)
        return view, frame

    def occupancy(self, data, expected):
        view, frame = self.frame(data)
        self.assertEqual(view.get("requests_processing"), expected)
        self.assertEqual(re.findall(r"\d+/4 busy", frame), [f"{expected}/4 busy"])
        return [r for r in view["slots"] or [] if r.get("running")]

    def test_consistent_two_active_and_redaction(self):
        active = self.occupancy(self.snapshot(2, [1, 2], [1, 2]), 2)
        self.assertEqual({r["request_label"] for r in active}, {"req-1", "req-2"})

    def test_partial_pool_keeps_health_count(self):
        self.occupancy(self.snapshot(2, [1], [1, 2]), 2)

    def test_idle_with_unavailable_pool_discards_late_event(self):
        self.assertEqual(self.occupancy(self.snapshot(0, [], [1], 404), 0), [])

    def test_idle_with_empty_pool_discards_late_event(self):
        self.assertEqual(self.occupancy(self.snapshot(0, [], [1]), 0), [])

    def test_missing_pool_preserves_confirmed_activity(self):
        active = self.occupancy(self.snapshot(1, [], [1], 404), 1)
        self.assertEqual(len(active), 1)

    def test_denied_pool_is_visible_while_engine_is_healthy(self):
        data = self.snapshot(1, [], [1], 403)
        self.assertEqual(data["crucible_kv_status"], 403)
        view, frame = self.frame(data)
        self.assertEqual(view["state"], "ready")
        markers = re.findall(r"(?i)\b(?:403|forbidden|denied)\b", frame)
        self.assertTrue(markers, "Missing KV access warning in the rendered frame")

    def test_kv_pool_export_keeps_paused_state(self):
        pool = probe.crucible_kv_pool(dict(supported=True, sessions=dict(
            active_streams=1, max_streams=2, paused_count=1, fifo_queue_depth=0,
            items=[dict(id="req-3", state="paused", prompt_tokens=10, generated_tokens=0)])))
        self.assertEqual(pool["sessions"]["items"][0]["state"], "paused")

    def test_paused_pool_state_is_shown(self):
        data = self.snapshot(2, [1, 2], [])
        data["crucible_kv_pool"]["sessions"]["items"][0]["state"] = "paused"
        data["crucible_kv_pool"]["sessions"]["paused_count"] = 1
        data["crucible_kv_pool"]["segments"] = dict(allocated_segments=1, max_segments=8,
                                                    pressure_state="normal")
        rows = infra.crucible_request_slots(data)
        self.assertEqual(rows[0]["phase"], "paused")
        view, frame = self.frame(data)
        self.assertIn("1 paused", frame)

    def test_prefill_rate_survives_chunk_batching_gap(self):
        # Prefill arrives in whole chunks (16K tokens is ~9 s between events at ~1.8K tok/s);
        # the last chunk's completed counter delta stays valid while the pool still says prefill.
        data = self.snapshot(1, [1], [])
        data["crucible_kv_pool"]["sessions"]["items"][0]["state"] = "prefill"
        data["crucible_live"] = [dict(request_id=1, phase="prefill", prefill_rate=1793,
                                      age_s=10.0, prompt_tokens=100)]
        row = infra.crucible_request_slots(data)[0]
        self.assertEqual((row["phase"], row["prefill_rate"]), ("prefill", 1793))

    def test_decode_rate_still_expires_quickly(self):
        # Decode streams continuously: an old estimate is a stall, not throughput.
        data = self.snapshot(1, [1], [])
        data["crucible_live"] = [dict(request_id=1, phase="decode", decode_rate=50,
                                      age_s=4.1, generated_tokens=20)]
        self.assertIsNone(infra.crucible_request_slots(data)[0]["decode_rate"])

    def test_pool_rows_survive_health_count_race(self):
        # Pool and /health are sampled milliseconds apart, so at a request boundary the coarse
        # count can lag the request-keyed pool. Keep the server's own rows instead of dropping
        # the whole table (that read as the live display vanishing mid-request).
        data = self.snapshot(1, [1, 2], [])
        rows = infra.crucible_request_slots(data)
        self.assertEqual([r["request_label"] for r in rows[:2]], ["req-1", "req-2"])
        self.assertEqual([r["phase"] for r in rows[:2]], ["decode", "decode"])
        view, frame = self.frame(data)
        self.assertEqual(view["requests_processing"], 1)
        self.assertIn("req-1", frame)

    def test_lagging_health_does_not_hide_a_new_pool_row(self):
        # The pool is read after /health, so a just-admitted request can appear there while
        # the coarse count still says idle; the row is server data, not an invented delta.
        data = self.snapshot(0, [7], [])
        rows = infra.crucible_request_slots(data)
        self.assertEqual(rows[0]["request_label"], "req-7")
        self.assertTrue(all(not r["running"] for r in rows[1:]), rows)

    def test_prefill_rate_does_not_leak_into_decode(self):
        # The engine moved on: the pool says decode and the last prefill event is stale.
        # The row must switch to decode and drop the prefill rate (no stale values).
        data = self.snapshot(1, [1], [])
        data["crucible_kv_pool"]["sessions"]["items"][0]["state"] = "decode"
        data["crucible_live"] = [dict(request_id=1, phase="prefill", prefill_rate=1793,
                                      age_s=5.0, prompt_tokens=100)]
        row = infra.crucible_request_slots(data)[0]
        self.assertEqual(row["phase"], "decode")
        self.assertIsNone(row["prefill_rate"])

    def test_rate_expires_without_inventing_zero(self):
        data = self.snapshot(1, [1], [1])
        self.assertIsNone(infra.crucible_request_slots(data, event_age=4.1)[0]["decode_rate"])

    def turn(self, **extra):
        journal = probe.CrucibleJournal()
        fields = dict(request_id=12, prompt_tokens=400, cached_tokens=320, prefill_tokens=80,
                      completion_tokens=110, decode_s=2, ttft_s=0.5, finish="stop", **extra)
        def event(kind, payload):
            return journal.handle("2026-12-25T00:00:00+01:00 local: crucible_" + kind + " "
                                  + json.dumps(payload), now=2)
        for rid in (12, 13, 14):
            event("decode", dict(request_id=rid, completion_tokens=20, elapsed_s=0.2))
        self.assertTrue({12, 13, 14}.issubset(journal.live))
        rec = event("turn", fields)
        return rec, set(journal.live)

    def test_generated_rate_excludes_forced_output(self):
        turn, _ = self.turn(generated_tokens=100, forced_tokens=10, cont_request_id=13)
        self.assertEqual((turn["generated_tokens"], turn["decode_tps"], turn["ctx_end"]), (100, 50, 510))

    def test_zero_generated_is_not_missing(self):
        turn, _ = self.turn(generated_tokens=0, forced_tokens=110)
        self.assertEqual((turn["generated_tokens"], turn["decode_tps"]), (0, 0))

    def test_legacy_turn_without_split(self):
        turn, remaining = self.turn()
        self.assertEqual((turn["generated_tokens"], turn["decode_tps"]), (110, 55))
        self.assertEqual(remaining, {13, 14})

    def test_retire_both_ids_keep_unrelated_request(self):
        _, remaining = self.turn(generated_tokens=100, forced_tokens=10, cont_request_id=13)
        self.assertEqual(remaining, {14})

    def test_partial_pool_has_no_invented_rate_or_id(self):
        view, _ = self.frame(self.snapshot(2, [1], [2, 1]))
        active = [s for s in view["slots"] if s["running"]]
        self.assertEqual(len(active), 2)
        anonymous, = [s for s in active if s["id"] is None]
        self.assertIsNone(anonymous["decode_rate"])
        self.assertEqual(anonymous["phase"], "busy")

    def test_excess_live_events_do_not_select_an_arbitrary_id(self):
        active = self.occupancy(self.snapshot(1, [], [2, 1], 404), 1)
        self.assertEqual(len(active), 1)
        self.assertIsNone(active[0]["decode_rate"])
        self.assertIsNone(active[0]["task"])

    def test_distinguish_pool_states(self):
        for code, expected in ((404, "KV unsupported"), (None, "KV unavailable")):
            with self.subTest(code=code):
                view, frame = self.frame(self.snapshot(0, [], [], code))
                self.assertEqual(view["state"], "ready")
                self.assertIn(expected, frame)
        _, frame = self.frame(self.snapshot(0, [], [], 200))
        self.assertNotIn("KV unavailable", frame)

    def test_reused_prefix_is_never_fresh_work(self):
        first = dict(done=156519, total=196169, chunk_rows=16384, elapsed_s=9.146)
        second = dict(first, done=172903, elapsed_s=18.508)
        rate = probe.CrucibleJournal.rate
        self.assertIsNone(rate(None, first, "crucible_prefill")[0])
        self.assertAlmostEqual(rate(first, second, "crucible_prefill")[0], 16384 / (18.508 - 9.146))
        for done, rows in ((65555, 21), (55, 0), (8192, None)):
            event = dict(done=done, total=done, chunk_rows=rows, elapsed_s=.2005)
            self.assertIsNone(rate(None, event, "crucible_prefill")[0])

    def test_cold_chunk_and_counter_reset(self):
        event = dict(done=16384, total=65536, chunk_rows=16384, elapsed_s=5.9521)
        rate = probe.CrucibleJournal.rate
        self.assertAlmostEqual(rate(None, event, "crucible_prefill")[0], 16384 / 5.9521)
        for updates in (dict(done=2), dict(elapsed_s=.2), dict(total=70000), dict(elapsed_s=7)):
            self.assertIsNone(rate(event, dict(event, **updates), "crucible_prefill")[0])

    def test_newer_explicit_pool_phase_wins_even_with_recent_event(self):
        data = self.snapshot(1, [1], [])
        data["crucible_live"] = [dict(request_id=1, phase="prefill", prefill_rate=999, age_s=.1)]
        for phase in ("decode", "paused"):
            data["crucible_kv_pool"]["sessions"]["items"][0]["state"] = phase
            row = infra.crucible_request_slots(data)[0]
            self.assertEqual(row["phase"], phase)
            self.assertIsNone(row["prefill_rate"])

    def test_reserved_prompt_and_progress_are_distinct(self):
        data = self.snapshot(1, [1], [])
        item = data["crucible_kv_pool"]["sessions"]["items"][0]
        item.update(state="prefill", prompt_tokens=65536, generated_tokens=0, private_pages=1024)
        data["crucible_live"] = [dict(request_id=1, phase="prefill", prompt_tokens=65536,
                                     done=16384, age_s=1, prefill_rate=2752.6)]
        view, frame = self.frame(data)
        row = view["slots"][0]
        self.assertEqual((row["input"], row["progress"], row["occupancy"]), (65536, 16384, None))
        self.assertIsNone(row["processed"])
        self.assertIn("16'384", frame)
        self.assertIn("65'536", frame)
        self.assertIsNone(infra.crucible_request_slots(data, 30)[0].get("progress"))

    def test_active_decoders_are_one_gauge_not_added_per_slot(self):
        data = self.snapshot(4, [1, 2, 3, 4], [1, 2, 3, 4])
        for e in data["crucible_live"]:
            e["active_decoders"] = 3
        data["crucible_live"][0].update(active_decoders=4, age_s=1.1)
        view, frame = self.frame(data)
        self.assertEqual(view["active_decoders"], 3)
        self.assertIn("decoders 3", frame)
        self.assertIn("4/4 busy", frame)
        self.assertIsNone(infra.observed_decoders(infra.crucible_request_slots(data, 4), 4))
        data["crucible_live"][1]["active_decoders"] = 2
        self.assertIsNone(infra.observed_decoders(infra.crucible_request_slots(data), 4))

    def test_real_parallelism_in_history_at_normal_width(self):
        record, _ = self.turn(decoders_per_pass=3.9275, queue_s=2.25, stall_s=.1, restore_s=.05)
        # The completion predates this boot. Use a fixed pair of clocks.
        wall = probe.datetime.datetime.fromisoformat(record["completed"]).timestamp()
        with mock.patch.object(infra.time, "time", return_value=wall + 3600.001):
            row = infra.journal_row(record, 12)
        self.assertLess(row["end"], 0)
        self.assertEqual((row["queue_s"], row["stall_s"], row["restore_s"]), (2.25, .1, .05))
        row["drafts"] = (3, 6)
        header, lines, _ = deck.recent_table_rows([row], 120, wall + 3600 - 12)
        self.assertIn(deck.clock(wall), lines[0])
        self.assertEqual(deck.completion_clock(row, 0), deck.clock(wall))
        self.assertEqual(deck.completion_clock(dict(row, end_wall=None), 0), "—")
        self.assertIn("D/pass", header)
        self.assertIn("3.93", lines[0])
        self.assertIn("500 ms", lines[0])
        self.assertLessEqual(deck.visible(lines[0]), 120)

    def test_turnover_at_constant_allocation_and_allowed_fields(self):
        data = self.snapshot(0, [], [])
        for grows in (0, 3):
            data["crucible_kv_pool"] = probe.crucible_kv_pool(dict(
                schema_version=1, supported=True, segments=dict(allocated_segments=8, max_segments=9),
                sessions=dict(active_streams=0, max_streams=4, items=[]),
                tokens=dict(total_tokens=524288, active_tokens=0, cached_tokens=524224, free_tokens=64),
                stats=dict(segment_expands=grows, segment_shrinks=grows, cold_evictions=17085,
                           pressure_shrink_evicted_pages=215, idle_shrink_evicted_pages=0,
                           preemptions=0, secret="sentinel", prefix_page_hits=-1)))
            data["crucible_kv_pool"]["sample_age_s"] = .1
            view, frame = self.frame(data)
            self.assertNotIn("sentinel", repr(view))
            self.assertNotIn("prefix_page_hits", view["crucible_kv_pool"]["stats"])
            self.assertIn("segments 8/9", frame)
            self.assertIn(f"grow {grows} · shrink {grows}", frame)
            self.assertIn("pressure 215", frame)
            self.assertIn("cold 17'085", frame)

    def test_fresh_transport_does_not_revive_an_expired_pool(self):
        for extra, expected in ((dict(sample_age_s=16), "KV stale"),
                                (dict(sample_age_s=-60), "KV stale"),
                                (dict(unsupported_schema=True), "KV schema unsupported")):
            data = self.snapshot(0, [1], [])
            data["crucible_kv_pool"].update(extra)
            view, frame = self.frame(data)
            self.assertIn(expected, frame)
            self.assertIsNone(view["crucible_kv_pool"])
            self.assertNotIn("req-1", frame)
        self.assertEqual(probe.crucible_kv_pool(dict(schema_version=2)), {"unsupported_schema": True})

    def test_health_wins_and_only_unambiguous_gauges_fill_gaps(self):
        data = self.snapshot(1, [], [])
        data["crucible"]["queued"] = None
        data["metrics"] = "crucible_active_requests 3\ncrucible_queued_requests 2\n"
        view, frame = self.frame(data)
        self.assertEqual((view["queued"], view["requests_processing"]), (2, 1))
        self.assertIn("metrics fallback", frame)
        for other in ("crucible_queued_requests 3", "crucible_queued_requests 2"):
            self.assertNotIn("queued", infra.crucible_gauges(dict(data, metrics=data["metrics"] + other)))
        for line in ('crucible_active_requests{slot="1"} 2', 'crucible_sessions -2',
                     'crucible_context_tokens NaN', 'crucible_queued_requests 2.4'):
            self.assertFalse(infra.crucible_gauges(dict(data, metrics=line)))

    def test_absent_metrics_leave_health_and_counters_independent(self):
        for status, marker in ((501, "unsupported"), (503, "unavailable"), (200, "unavailable")):
            data = self.snapshot(1, [1], [1])
            data.update(metrics_status=status, metrics="")
            view, frame = self.frame(data)
            self.assertIn("metrics " + marker, frame)
            self.assertEqual(view["state"], "ready")
            self.assertIsNone(view["active_decoders"])
            self.assertEqual(view["slots"][0]["decode_rate"], 50)
            self.assertIn("metrics " + marker, infra.endpoint_status(
                dict(data, crucible=None, slots=[]), "llama.cpp"))

    def test_timestamped_pool_cannot_resurrect_completed_request(self):
        data = self.snapshot(0, [1], [1])
        data["crucible_kv_pool"].update(before_health=True, sample_age_s=.7)
        view, frame = self.frame(data)
        self.assertIsNone(view["crucible_kv_pool"])
        self.assertIn("KV stale", frame)
        self.assertNotIn("req-1", frame)
        self.assertTrue(all(r["id"] is None for r in view["slots"]))

    def test_new_decode_can_advance_a_cached_snapshot(self):
        data = self.snapshot(1, [1], [1])
        pool = data["crucible_kv_pool"]
        pool["sample_age_s"] = .75
        pool["sessions"]["items"][0].update(state="prefill", generated_tokens=0)
        data["crucible_live"][0]["active_decoders"] = 1
        row = infra.crucible_request_slots(data)[0]
        self.assertEqual((row["phase"], row["decoded"], row["active_decoders"]), ("decode", 20, 1))
        pool["sample_age_s"] = .1
        self.assertEqual(infra.crucible_request_slots(data)[0]["phase"], "prefill")
        pool["sample_age_s"] = .8
        pool["sessions"]["items"][0]["state"] = "paused"
        self.assertEqual(infra.crucible_request_slots(data)[0]["phase"], "paused")

    def test_segment_bytes_use_gib_and_keep_missing_counter_unknown(self):
        data = self.snapshot(1, [1], [])
        data["crucible_kv_pool"].update(segments=dict(allocated_bytes=6748635136, max_bytes=8857583616),
                                         stats=dict(segment_expands=0))
        _, frame = self.frame(data)
        self.assertIn("KV 6.29/8.25 GiB", frame)
        self.assertIn("grow 0 · shrink —", frame)

    def test_numeric_boundaries_and_partial_metrics(self):
        self.assertFalse(probe.crucible_number(10**500))
        self.assertIsNone(infra.crucible_request_id("req-" + "1"*5000))
        data = self.snapshot(1, [], [])
        data["crucible"]["sessions"] = 10**500
        data["metrics"] = "crucible_sessions 9999999999999"
        view, _ = self.frame(data)
        self.assertIsNone(view["slots"])
        data["metrics"] = "crucible_prompt_tokens_total 842"
        self.assertIn("metrics incomplete", self.frame(data)[1])

    def test_llama_metrics_visibility_keeps_slot_data(self):
        for code, expected in [(404, "unavailable"), (403, "denied"), (501, "disabled")]:
            source = deck.LlamaCppSource("http://127.0.0.1:31234", 1)
            source.ingest(1, dict(slots=(200, [dict(id=0, is_processing=False, n_ctx=1000)], None),
                                  metrics=(code, None, None)))
            endpoint = infra.direct_endpoint(dict(source.view(1), local_machine=True), {})
            self.assertEqual(endpoint["state"], "ready · metrics " + expected)
            self.assertEqual(len(endpoint["slots"]), 1)

    def test_history_uses_delivered_output_and_generation_rate(self):
        turn, _ = self.turn(generated_tokens=100, forced_tokens=10)
        row = infra.journal_row(turn, time.monotonic())
        self.assertEqual((row["output"], row["decode_rate"]), (110, 50))
        turn, _ = self.turn(generated_tokens=0, forced_tokens=110)
        row = infra.journal_row(turn, time.monotonic())
        self.assertEqual((row["output"], row["decode_rate"]), (110, 0))

    def test_completion_invalidates_survivor_until_new_gauge(self):
        journal = probe.CrucibleJournal()

        def emit(kind, task, **values):
            payload = json.dumps(dict(request_id=task, **values))
            journal.handle(f"2026-01-01T00:00:00Z probe: crucible_{kind} {payload}", now=10)

        for task in (1, 2):
            emit("decode", task, completion_tokens=15, elapsed_s=.5, active_decoders=2)
        emit("turn", 2, completion_tokens=15, decode_s=.5)
        self.assertNotIn("active_decoders", journal.live[1])
        data = self.snapshot(1, [1], [])
        data["crucible_live"] = [dict(journal.live[1], age_s=.05)]
        self.assertIsNone(self.frame(data)[0]["active_decoders"])
        emit("decode", 1, completion_tokens=30, elapsed_s=1, active_decoders=1)
        data["crucible_live"] = [dict(journal.live[1], age_s=.05)]
        self.assertEqual(self.frame(data)[0]["active_decoders"], 1)

    def test_gauge_must_fit_current_cohort(self):
        data = self.snapshot(2, [1, 2], [1])
        event = data["crucible_live"][0]
        event["active_decoders"] = 1
        self.assertIsNone(self.frame(data)[0]["active_decoders"])  # a new decoder with no event yet
        for state in ("prefill", "paused"):
            data["crucible_kv_pool"]["sessions"]["items"][1]["state"] = state
            event["active_decoders"] = 2
            self.assertIsNone(self.frame(data)[0]["active_decoders"])
            event["active_decoders"] = 1
            self.assertEqual(self.frame(data)[0]["active_decoders"], 1)
        event.pop("age_s")
        self.assertIsNone(self.frame(data)[0]["active_decoders"])

    def test_pool_ages_out_without_moving_rows_and_recovers(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        ep = fixture.ep
        data = self.snapshot(1, [1], [1])
        pool = data["crucible_kv_pool"]
        pool.update(sample_age_s=.3, segments=dict(max_segments=8), stats=dict(cold_evictions=41))
        ep.ingest(10, data)
        self.assertAlmostEqual(ep.view(11, True)["pool_age"], 1.3)
        stale = ep.view(13.8, True)
        self.assertEqual((stale["kv_warning"], stale["pool_rows"]), ("KV stale", 3))
        self.assertIsNone(stale["crucible_kv_pool"])
        for age in (None, float("inf"), True, -1, 6):
            ep.ingest(14, dict(data, crucible_kv_pool=dict(pool, sample_age_s=age)))
            v = ep.view(14, True)
            self.assertIsNone(v["crucible_kv_pool"])
            self.assertTrue(v["kv_warning"].startswith(("KV stale", "KV unavailable")))
        ep.ingest(15, dict(data, crucible_kv_status=503))
        self.assertIsNone(ep.view(15, True)["crucible_kv_pool"])
        ep.ingest(16, data)
        self.assertEqual(ep.view(16, True)["crucible_kv_pool"]["stats"]["cold_evictions"], 41)

    def test_old_pool_cannot_restore_a_finished_request_after_another_poll(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        ep = fixture.ep
        turn, _ = self.turn()
        turn["instance"] = 100
        data = dict(self.snapshot(1, [12], []), owner_pid=100)
        ep.ingest(1, dict(data, journal=[turn]))
        ep.ingest(2, data)
        self.assertEqual(ep.view(2, True)["kv_warning"], "KV stale")
        ep.ingest(3, dict(data, owner_pid=101))
        self.assertEqual(ep.view(3, True)["slots"][0]["task"], 12)
        older = self.snapshot(1, [12, 13], [])
        older["crucible_kv_pool"].update(before_health=True, sample_age_s=.25)
        ep.ingest(4, older)
        self.assertEqual(ep.view(4, True)["kv_warning"], "KV stale")

    def test_disconnect_reconnect_and_engine_without_slots(self):
        fixture = existing.InfrastructureTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        ep = fixture.ep
        data = dict(self.snapshot(1, [12], [12]), owner_pid=101)
        data["crucible_live"][0]["active_decoders"] = 1
        ep.ingest(1, data)
        self.assertEqual(ep.view(1, True)["active_decoders"], 1)
        ep.valid = False  # lost SSH transport
        for connected in (False, True):
            lost = ep.view(2, connected)
            self.assertIsNone(lost.get("active_decoders"))
            self.assertIsNone(lost["crucible_kv_pool"])
            self.assertTrue(all(r["task"] is None for r in lost["slots"]))
        ep.ingest(3, self.snapshot(1, [13], []))
        self.assertEqual(ep.view(3, True)["slots"][0]["task"], 13)
        ep.ingest(4, dict(engine="llama.cpp", owner_pid=101, health="ok"))
        self.assertIsNone(ep.view(4, True)["slots"])
        ep.ingest(5, data)
        self.assertEqual(ep.view(5, True)["slots"][0]["task"], 12)

    def test_missing_gauge_cannot_fall_back_to_an_older_count(self):
        data = self.snapshot(2, [1, 2], [1, 2])
        data["crucible_live"][0].update(age_s=.7, active_decoders=2)
        self.assertIsNone(self.frame(data)[0]["active_decoders"])
        data["crucible_live"][1].update(age_s=.1, active_decoders=2)
        data["crucible"].pop("active")
        data["metrics"] = ""
        data["crucible_kv_pool"]["sessions"].update(active_streams=1)
        self.assertIsNone(self.frame(data)[0]["active_decoders"])

    def test_no_timestamp_is_unavailable_even_on_a_new_poll(self):
        data = self.snapshot(1, [1], [])
        for key in ("timestamp_s", "sample_age_s", "before_health"):
            data["crucible_kv_pool"].pop(key)
        view, frame = self.frame(data)
        self.assertIn("KV unavailable (no age)", frame)
        self.assertNotIn("req-1", frame)
        self.assertIsNone(view["crucible_kv_pool"])
        self.assertEqual(view["requests_processing"], 1)

    def test_alias_and_complete_led_groups_in_a_two_host_window(self):
        model = "sample-family-a-preview"
        alias = model + "-prime"
        data = dict(self.snapshot(1, [8], [8]), models=[model, alias])
        self.assertEqual(deck.served_names(model + ", " + alias, 37), model + ", …-prime")
        self.assertIn("(+1)", deck.served_names(model + ", " + alias, 29))
        self.assertIn(alias, self.frame(data)[1])
        frame = deck.Frame()
        for i in range(43):
            frame.add(2, "fixed")
        for host in range(2):
            for bank in range(2):
                for _ in range(3):
                    frame.add(3, "LED", (host, bank))
            for i in range(10):
                frame.add(4.2 + i/100, "history", f"recent:{host}")
        with mock.patch.object(deck, "_infrastructure_lines", return_value=(frame, None)):
            lines = deck.infrastructure_frame(dict(hosts=[]), 120, 60, {})
        self.assertEqual(sum("LED" in line for line in lines), 12)
        self.assertEqual(sum("history" in line for line in lines), 4)
        self.assertIn("q quit", lines[-1])


if __name__ == "__main__":
    unittest.main()
