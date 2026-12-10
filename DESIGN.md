# InferDeck — design rationale

The development was done against a live llama.cpp server, which was only read
(`GET /slots`, `/metrics`, `/props`, `/health`, the log file); no inference request was sent and
nothing was restarted. The findings below are reproduced from that server and are part of this
document's rationale.

## Guiding principle: a calm instrument

InferDeck is first of all a live instrument that stays visible all day and is read in passing.
It favours visual calm, stable positions, recognition at a glance and quick reading. It avoids
showing and hiding rows on its own, rows that jump, and layouts that change with the data. New
telemetry has to add insight, not visual activity. The LED digits and the compact technical
presentation are part of its character. After several hours beside other work it should still
be pleasant to watch.

In practice:

- A row that exists keeps its place. Missing values read as `—`, an idle slot keeps its detail row
  and an unlit LED field, a not yet filled history keeps its height.
- Rows do not expire on a timer. A finished request stays until a newer one replaces it; a transient
  read error keeps the last state instead of collapsing a block.
- Heights do not follow the data or the window. A larger window gets no extra rows that then shift
  everything below them; only a window too small for everything drops the least important rows.
- Labels and ages that change every second (such as "sampled 0.4 s ago") are left out unless they
  warn; a reading older than 15 s is marked stale.
- Before a new field is added, it has to answer a question the screen could not answer before.

## 1. What was wrong with the earlier implementation

Defects found and fixed in this version (all reproduced; the first four against a live server):

1. **Context is double-counted.** The slot bar uses `n_prompt_tokens + n_decoded`, but `n_prompt_tokens`
   already contains the generated tokens. With 3 000 output tokens the bar is 3 000 tokens too high.
2. **The "prompt" number grows during decode** for the same reason: it is the slot occupancy, not the input.
3. **Prefill without cache is shown as decode.** With no cached prefix `n_prompt_tokens_processed ==
   n_prompt_tokens` during prefill, which is classified as "prompt fully processed → decode".
4. **Prefill rate spikes 0 / 500 tok/s.** The counter moves in 256-token batches every ~3.3 s; per-poll
   deltas at 500 ms are 0 or ~512 tok/s (the audit measured 507–540 t/s against a true 129.8 t/s).
5. "last request" rates survive a server restart that happens between two polls; `/slots` with
   `null` entries or `next_token: [null]` can end the polling thread (an unhandled exception in the template).
6. The headline rate is the mean of the last four *non-zero* samples, which hides a stall.
7. Graphs grow with the terminal width (90 columns at 160 columns) instead of adding information.
8. The process itself: full redraw of every line ten times per second; history copied on every frame.

## 2. What llama.cpp b12588 actually reports

Checked against the server source (`server-context.cpp`, `to_json`: `n_prompt_tokens =
prompt.tokens.size()`) and a 15-minute read-only capture of the live server at 4 Hz
(derived replay fixture in `tests/fixtures`):

| Field | During prefill | During decode | After release (idle) |
| --- | --- | --- | --- |
| `n_prompt_tokens` | cached + processed + **the batch in flight** | input + output (the last sampled token not yet in the KV cache) | final occupancy = input + output − 1 |
| `n_prompt_tokens_cache` | cached prefix | cached prefix | **0** |
| `n_prompt_tokens_processed` | new tokens of completed batches | all new tokens | **0** |
| `next_token.n_decoded` / `n_remain` | 0 / n_predict | output / left | **0 / −1** |
| total input length | **not exposed** | cached + processed (= `task.n_tokens` in the log) | — |

* `/slots` answers immediately even during a 3.3-s prompt batch (latency ≤ 30 ms in the capture).
* `/metrics`: `prompt_tokens_total` / `prompt_seconds_total` jump **once, when a prefill ends**;
  `tokens_predicted_total` / `…_seconds_total` jump **once, when a request is released**;
  `prompt_tokens_cached_total` at request start. A delta inside a 2-s scrape window is therefore
  normally exactly one request (e.g. task 23665: +898 tokens / +12.202 s = 73.6 tok/s prefill,
  +829 tokens / +56.92 s = 14.56 tok/s decode — identical to the server log).
* The server log (`--log-file`, here at verbosity 5, ~3 MB per 15 minutes) has per task:
  `new prompt … task.n_tokens = N`, the first `cached n_tokens = C`, prefill progress every 3 s,
  `prompt eval time`, `eval time`, `stop processing: n_tokens = …, truncated = …`.

## 3. Design

**Separation of acquisition and display.** One thread per HTTP source (necessary: a closed localhost
port blocks a connect for ~2 s on Windows), one machine thread running a small scheduler, and the
main thread rendering. Telemetry is applied under one lock; the renderer takes a snapshot that copies
only the last 40 graph samples and at most 40 history rows.

**Cadences** (kept after measurement): `/slots` 500 ms,
`/metrics` 2 s, `/props` 60 s, log tail 1 s, NVML 1 s, memory/CPU 1 s, WDDM counters 2 s, process
memory 2 s, port discovery 5 s, Ollama 2 s, screen 4 FPS. Requests to one llama.cpp server drop from
6/s on new connections per poll to 2.5/s on one kept-alive
connection. Offline servers are retried every 3 s with a single connect.

**Rendering.** Lines carry priorities; when the terminal is short the least important rows go first
(history and events before hardware, hardware before the request rows; header, phase and the
warning/offline line always stay). Every line is cut or padded to the exact width, autowrap is
switched off (`DECAWM`), lines are written with absolute cursor positions and no newline, and only
changed lines are written. Graphs are fixed at 20–40 columns; extra width is left to text.

**Rates.** `StepRate` records a point only when a counter changes and averages over the changes of the
last 4 s (decode) or 5 s with at least two steps (prefill). A batch counter therefore reads as its true
rate; a counter that stops for longer than 1.5 × its recent step interval is averaged up to *now*, so
a stall lowers the value. Counter decreases reset the estimator. Live rate, the running request's
average and the last completed request are shown side by side, never mixed.

**Request reconstruction.** Per slot, the last busy sample holds the final input split (cached,
new, output) because the idle slot reports zeros; the idle occupancy gives the tokens kept. Rows are
upgraded by the best available source: server log (exact) > `/metrics` delta (exact when the delta
matches exactly one request by token count) > polling (durations marked `~`). A request that began and
ended between two polls is listed as `unseen`; one whose end fell between two polls because the next
request followed at once is `done` like any other, with its figures from the last busy sample and
marked `~` (up to 0.3.1 it read `unseen end`, which filled the list on agent loops); one
interrupted by a server loss or restart as `lost`. Nothing is invented: a missing field stays `—`.

**Input during prefill.** Without the log the screen says `≥ N tok so far = cached + new + in batch,
total unknown until prefill ends`. With the log attached (found automatically from the server's
command line via `NtQueryInformationProcess`, or `--server-log`) the request length from
`task.n_tokens` gives a real progress bar and ETA. The log reader reads only appended bytes; at attach
time it steps back in 4-MiB blocks until it has seen 12 finished requests (at most 64 MiB), so a
multi-gigabyte log is never scanned. Truncation or replacement restarts it.

**Phases and missing data.** `is_processing` false → IDLE; true with `n_decoded > 0` → DECODE, `= 0` →
PREFILL, missing → BUSY (phase unknown); `is_processing` missing or not a boolean → UNKNOWN. Without
`/slots` the panel falls back to `requests_processing` from `/metrics`, labelled as such. Slot data
older than 3 s is flagged; graphs show gaps (·) instead of zeros for unknown samples.

**Restarts.** Detected by a different PID on the server port (5-s discovery), task ids going back,
or `/metrics` counters going back. Running requests become `lost`, estimators and per-session state
are reset, the log is re-attached.

**GPU and system.** Current value and session peak are shown separately (`peak 86°C 14:32`,
`min` available RAM, `pk` commit since start). Temperature warning/alarm thresholds (default 80/85 °C,
`--temp-warn/--temp-alarm`) with 3 °C hysteresis, time spent above the warning level, NVML clock
event reasons (thermal and hardware slowdown become events; the usual power cap is only shown), and
the driver's slowdown temperature. Warnings stay on the bottom line; events keep their time stamps.

## 4. Frames

Captured with `--once` (plain text; the colours are not part of the files):

* `evidence/after/inferdeck-*.txt` (demo prefill and decode at 100×25, 120×30, 160×40)

## 5. Resource measurements

`bench/measure.py` started the monitor against the same live llama.cpp server, without a console
(`CREATE_NO_WINDOW`, stdout to a file, 120 × 30 frames via `COLUMNS`/`LINES`), 8 s warm-up, then
150 s of 1-s samples of `GetProcessTimes`, `GetProcessMemoryInfo` and the thread count.
16 logical CPUs.

| Process | CPU s / 150 s | % of one core | % of all cores | private MiB | working set MiB | threads | terminal output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **InferDeck** | **1.06** | **0.71** | **0.044** | 44.3 | 56.2 | 12 | **2.3 KB/s** |
| InferDeck `--no-server-log` | 0.97 | 0.64 | 0.040 | 42.9 | 54.8 | 12 | 2.3 KB/s |

* **Terminal output: ~2.3 KB/s** (only changed lines), and no newline at all in the output
  (switched on the alternate screen and autowrap off); no traceback.
* **Requests to llama.cpp: 2.5/s**, on one kept-alive connection (checked against the fake server in
  `test_requests_use_one_kept_alive_connection_and_metrics_less_often`).
* **Private bytes: ~44 MiB** (NVML alone accounts for ~14 MiB; reading the server log adds ~1.4 MiB;
  the attach-time catch-up reads 2-MiB blocks; Python peak traced 10 MiB, down from 21.5 MiB with
  8-MiB blocks). The numbers are stable across the run (no growth).

## 6. Unresolved data limitations

* **Request length during prefill** is not available from the HTTP API of b12588; only from the log.
  Without the log, progress is a lower bound.
* **Exact per-request timings without the log** depend on one request ending per 2-s `/metrics`
  window. With parallel slots or very short requests the deltas are ambiguous and the row stays `~`.
* **Output count without log or metrics** is the larger of the last polled `n_decoded` and
  `occupancy − input`; the KV cache keeps one token less than was sampled, so it can be one short.
* **Time to first token** is the server's prefill time (log or metrics) or, observed, the time from the
  first busy sample to the first sample with output (±0.5 s). Queueing and tokenisation before the slot
  starts are not visible.
* **Stop reason** (EOS, stop string, limit, client cancel) is not exposed; `limit` is inferred from
  `n_remain = 0`, `truncated` comes from the log.
* **Log timestamps** are offsets since server start; wall times are derived from the process creation
  time and refined by live lines (accurate to the log latency, well under a second).
* **WDDM process counters** need the server process to be visible to the current user; per-process GPU
  memory is omitted otherwise. Several GPUs: the shared figure belongs to the busiest adapter.
* **Other llama.cpp builds** may block `/slots` during a batch or include prompt text in `/slots`;
  the 15-s reply timeout and the stale/pending indicators cover the first, the second only costs bytes.
* KV cache usage (`kv_cache_usage_ratio`) is not exported by b12588 and is not shown.

## 7. What needs Pi or other agent telemetry

| Wish | Possible from the server alone? | Needs |
| --- | --- | --- |
| TTFT as the agent experiences it | server-side prefill time only | Pi's request send time and first streamed delta (session JSONL or a Pi extension event) |
| Agent waiting state (Pi waits for Bash / for the model / model computes / idle) | only "model computes" vs. "server idle" | Pi's tool-call start/end and request start/end events; a running `find /` is invisible to llama.cpp |
| Compaction threshold and Pi's token estimate | no | Pi's `settings.json`/`models.json` (shown with `--pi-agent-dir`, read-only) and Pi's own estimate per turn |
| Which turn / tool result caused a long prefill | no | Pi session entries with their token counts |
| Request purpose (main turn, compaction summary, retry) | no | Pi request metadata |

The request history (input, cache share, prefill and decode time and rate, output, status) and the
prompt/cache view are implemented from server data alone. TTFT is shown from the server's side.

## 8. Validation

`python -X utf8 -W default -m unittest test_inferdeck`: **41 tests, OK** (≈ 20 s). Covered:
rate estimation with 256-token batches and jitter (always within ±15 % of the true rate),
decode smoothing that still follows a halving within 6 s, stalls and counter resets; slot semantics
(no double count, prefill without cache, unknown input during prefill, final counts after the zeroed
idle slot, exact rows from `/metrics` deltas, missing/invalid fields never read as idle, requests
between polls, task change without idle, restart by task ids); a replay of the recorded b12588 capture
with and without the log (task 23665 reconstructed exactly: 51'279 input, 50'381 cached, 898 new,
829 output, 12.20 s prefill, 14.56 tok/s decode); the log reader (split lines, truncation, 84-MiB file
read only at its tail, colours, missing timestamps); fake servers (kept-alive connection, request
counts, slow `/slots`, offline → online → offline → online on one port, missing `/metrics`, Ollama,
four sources in one monitor and a shutdown within 3 s); temperature hysteresis and peaks, thermal
throttle events, PID change as restart with log re-attach, Pi config; every frame line exactly the
width at 100×25, 120×30, 160×40, 80×24, 60×15, 40×10, 20×5 and 1×1 in four demo phases, no newline,
graphs ≤ 40 columns, priority layout at 120×9, the diff writer, `--once`; Windows APIs (memory, commit,
CPU, port → PID with image name, command line and creation time, GPU memory counters).

Not verified: the interactive mode in a visible Windows Terminal window (that would need a window on
a desktop session). It ran headless for 150 s in every measurement, writing the alternate-screen,
autowrap-off and cursor-addressed output that the tests check line by line.

## 9. 0.3.1: retro LED digits

0.2.0 showed the generation rate in large block digits; 0.3.0 dropped them for the compact rate rows.
0.3.1 brings them back without giving up the calm board:

* **Same number as the rows.** The digits show the already smoothed live rate of the current phase
  (decode green, prefill yellow) or, while idle, the last completed request in grey. They never use
  per-poll deltas, so they change no faster than the row beside them.
* **Fixed field.** `888.8` is always 16 columns and 3 rows; values from 1 000 tok/s show four evenly
  spaced digits in the same field, so nothing to the right moves. The decimal point sits half a row
  below the baseline and cannot merge with a bottom bar.
* **Ghost segments** (`38;5;235`, just above the background) only in terminal output; `--once` without
  `--color` prints the lit segments alone so the digits stay readable in logs.
* **Only where there is room:** from 100 × 24 characters on, first slot only.

Cost, measured with the demo snapshot at 120 × 30 (2 000 frames, after warm-up):

| Version | render per frame | at 4 FPS | full frame |
| --- | --- | --- | --- |
| 0.3.0 | 0.317 ms | 0.13 % of one core | 5 439 bytes |
| 0.3.1 | 0.350 ms | 0.14 % of one core | 5 686 bytes |

The screen still writes only changed lines, so the digits cost output only when the rate changes.

## 10. 0.4.0: engines, temperatures, PCIe

0.4.0 follows a review of 0.3.1 against a newer llama.cpp build and a second engine on the same port.
Everything below was first shown on recorded data and then changed; the read-only captures are now
test fixtures.

### What was wrong

| Finding | Evidence | Change |
| --- | --- | --- |
| The log reader recognised no request on llama.cpp b12651 and still reported `log on`. | The b12651 log has 33 `stop processing` lines and no `new prompt … task.n_tokens`, `cached n_tokens` or `init sampler`; the reader created its record only on `new prompt`. | Records start at `processing task`. The input length is bounded from the logged progress fractions (below). A log with slot lines but no recognised request shows `log no request lines`. |
| NInfer was labelled llama.cpp and never showed a running request. | Replay of a capture through 0.3.1: 525 samples with `is_processing`, 0 shown as running. NInfer's `/slots` has no `id_task`, `n_prompt_tokens_processed` or `next_token`; the tracker started a request only on a new task id. | `SlotAdapter` (below); the engine is named from what it says about itself. |
| "last done" on NInfer was a two-second slice. | NInfer advances `llamacpp:*_total` while a request runs; 0.3.1 took every `/metrics` delta as one request. | Counter deltas are per-request figures only for llama.cpp. |
| The shared-GPU-memory warning fired permanently on NInfer. | NInfer logs `pinned expert sources 9821 MiB`; WDDM reports 10.0 GiB shared from load on. A real llama.cpp spill in an earlier experiment was 1.8 GiB. The absolute level does not tell the two apart. | No colour, no footer warning: a plain number. |
| Temperature events flooded the list. | 13 of 14 visible events within 2.5 minutes. The GPU reading follows GPU power within a second (correlation 0.96 over 523 s, up to 13 °C per second), so a 3 °C hysteresis is smaller than one load change. | Episodes: 5 s at or above the level to start, 15 s below to end, one event row per sensor. |
| 80 / 85 °C did not fit the device. | NVML reports 87 °C as the regulation target, 89 °C as maximum, 102 °C slowdown. | Default levels come from the device. |
| Prefill rates of a few tokens stood beside real ones. | 17–19 new tokens at 28–35 tok/s next to 16 896–33 280 tokens at 279–340 tok/s. | Bracketed in the history; `last done` uses the last prefill of at least 512 tokens. |

### Engines without task ids

`SlotAdapter` gives the tracker what llama.cpp provides natively. A request starts when
`is_processing` turns true, or when the slot's prompt size or cached prefix changes while it stays
true. For NInfer the request length and cached prefix come from `/slots` (constant during a request),
phase and progress from `GET /stats` (`scheduler`, `counters`). The counters are server-wide, so they
are attributed to a request only while one request runs; with several the slot shows as busy without
numbers.

Checked against NInfer's own request lines on a capture of six requests (`tests/fixtures`): input
and cached prefix of every request match; the live decode rate is within 8 % of NInfer's figure for
two requests of 1 000 output tokens; a cold prefill of 33 120 tokens shows monotonic progress and
a live rate within 20 % of NInfer's 1 000 tok/s.

Limits that remain:

* Per-request figures on NInfer are polled, not exact. Requests that follow each other within a poll
  interval share counter increments: in a wider check of 39 requests the output count matched in 13.
  NInfer writes exact per-request records to `--request-log-jsonl`; reading that file is the next step.
* NInfer's decode counter leaves out control tokens (101 of 128 in requests without thinking).
* Request numbers on such engines are InferDeck's own count since it started.
* Strata and PolyStrata: see "Strata and PolyStrata" below.

### Input length from progress fractions

b12651 logs `prompt processing, n_tokens = N, progress = F`, where F is (cached + N) / total with two
decimals. Each line therefore bounds the total to [(cached+N)/(F+0.005), (cached+N)/(F−0.005)], and
the intersection tightens with every line. On the recorded request of 65 888 tokens the bounds were
65 865–66 918 after one line and 65 884–65 930 after 48. The length is shown as `≈ N` once the bounds
are within 3 %; before that the logged fraction is shown as a bar with `≥ so far`. For finished
requests `/metrics` gives exact cached and new counts on b12651 (`prompt_tokens_cached_total`).

### Two temperatures

The headline carries the GPU and CPU temperature as LED fields at its right edge, in the same three
rows as the token rate: the reading of this second large, session peak and watts small beside it.
A field is 9 + 1 + 5 columns; two fit at 118 columns without a new row because the running request's
averages move to the legend row.

CPU temperature without a driver is an ACPI thermal zone, and Windows does not say what a zone
measures. On the development laptop (Ryzen AI 7 350, one zone `\_TZ.TZ01`) it was checked with a
CPU-only load step while the GPU idled at 10 W:

| Second | Phase | Zone | CPU power | GPU temperature |
| --- | --- | --- | --- | --- |
| 19 | idle | 43 °C | 2 W | 43 °C |
| 24 | 8 busy processes | 90 °C | 70 W | 45 °C |
| 32 | 8 busy processes | 100 °C | 68 W | 50 °C |
| 39 | 8 busy processes | 100 °C | 64 W | 52 °C |
| 48 | idle | 53 °C | 3 W | 49 °C |

It rises and falls within seconds with CPU power and holds at exactly 100 °C, the processor's limit,
while the power drops. That is a die temperature. Under mixed load it also carries GPU heat (a
regression over 523 s of inference gives CPU and GPU power about equal weight), as a CPU on a shared
heat pipe does. On other machines the zone may be something else; with more than one zone none is
shown until `--cpu-temp-zone` names it.

### PCIe throughput

With expert weights in host memory the traffic across the link is part of the picture. NVML measures a
20 ms window per call: a 20 s series during NInfer decode gave a mean of 6.3 GB/s to the GPU with
single values from 1.3 to 21.9, one of them above the link's capacity (Gen4 ×8, about 15.8 GB/s).
Shown is therefore only the mean of the last five one-second samples, labelled from the GPU's side.
The numbers are signatures, not diagnoses.

### Cost

75 s side by side against a running NInfer server (`bench/measure.py`, 16 logical CPUs):

| | % of one core | % of all | private MiB | output B/s |
| --- | ---: | ---: | ---: | ---: |
| 0.3.1 | 0.62 | 0.039 | 42.4 | 1 570 |
| 0.4.0 | 0.93 | 0.058 | 44.2 | 5 093 |
| 0.4.0 `--no-pcie` | 0.85 | 0.053 | 43.7 | 4 938 |

0.3.1 writes less here because it shows a static `BUSY` on NInfer; 0.4.0 updates rates, progress and
temperatures. The two PCIe calls block the machine thread for about 60 ms per second without using
CPU time.

0.5.0 with a monitored host (`bench/overhead.py`, raw data in `evidence/bench/0.5.0-overhead.json`): the
same request went from the laptop (16 logical CPUs) to a Gufo server on a Linux host (32 logical CPUs),
three times per 40 s window: about 5,860 fresh prompt tokens (no prefix reused), 400 output tokens,
temperature 0. Four rounds of three variants in rotating order; median (range) over the four windows of a
variant, for the two client figures over its twelve requests:

| | no InferDeck | `--local` on the laptop | overview monitoring the host |
| --- | ---: | ---: | ---: |
| laptop, InferDeck: % of one core | – | 0.66 (0.59–0.74) | 1.09 (0.94–1.13) |
| laptop, SSH client: % of one core | – | – | 0.12 (0.12–0.16) |
| laptop, InferDeck: private MiB | – | 58.4 (56.4–60.0) | 57.7 (56.6–58.6) |
| laptop, SSH client: private MiB | – | – | 2.9 (2.9–2.9) |
| host, probe and helpers: % of one core | – | – | 1.91 (1.90–2.00) |
| host, probe and helpers: resident MiB | – | – | 88.0 (87.6–88.4) |
| host, sshd session: resident MiB | – | – | 7.4 (7.4–7.5) |
| client: time to first token, s | 1.99 (1.97–2.01) | 1.99 (1.97–2.00) | 2.00 (1.98–2.02) |
| client: decode, tok/s | 100.8 (89.4–107.0) | 103.4 (96.1–112.7) | 100.7 (92.3–104.8) |

On the host the probe is one `python3` with two followers that stay (`podman logs -f` for the Gufo journal,
`journalctl -f` for the embedding server) and short calls of `ss` and `systemctl`, whose CPU time is counted
through the parent. 1.91 % of one core is 0.06 % of that host's 32; the three processes share memory, their
proportional set size is 56 MiB. The sshd session used no measurable CPU time. Time to first token and decode
rate differ less between the variants than within the variant without InferDeck. Not measured: the work the
container runtime and journald do to serve the two followers, more than one host, and sessions longer than
these windows.

### Servers are found by their process

The launch scripts on the development machine put the same server on port 8194 or 8195 depending on the
script, and a monitor started with the other port showed `no inference server reachable` beside a GPU at
97 %. The port list is therefore no longer the only way in: every 5 s the listening sockets are matched to
process images, and a `llama-server` or `ninfer-serve` listening on a port without a source gets one
(event `found ninfer-serve.exe listening on :8195`). A discovered source is dropped once it is offline and
its process is gone; configured URLs always stay. Image names are read once per listening process.
Checked live by starting with a dead port only: the NInfer server on 8195 appeared within the first poll.
A Python process that owns a port and runs `strata.exe` or `strata-poly.exe` as its child is found the
same way (event `found strata-poly.exe (python.exe) listening on :8196`); the process list is read only
when a Python process listens.

### Strata and PolyStrata

Checked against PolyStrata v0.2.20-poly.5 (engine 0.1.66, source `serve/server.py` `metrics()`) and a
running server. Its `/props` has no `build_info`; `/health` says `"service": "strata"`. `/slots` has
four fields. GET `/metrics` is JSON and is read on every poll instead of the Prometheus text: `live`
holds the running request (state `reading` or `generating`, `prompt_tokens`, `reused`, the engine's
progress `prompt_read`/`prompt_total` counted from position 0 and so including the reused prefix,
`generated`, `elapsed_s`); `requests` holds the finished ones, newest first, with `prompt_read` (new
tokens), `reused`, `output_tokens`, `prompt_ms`, `decode_ms`, `decode_tok_s`, `hit_rate` and drafts.
A request starts when `live` turns busy or `elapsed_s` goes back; when it ends, the row the slot
tracker made is completed with the engine's figures (source `metrics`), and requests InferDeck did not
see get rows of their own (the last ten at start). `hit_rate` is the share of the request's expert uses
served from VRAM; with `--tail-skip` it reads high (skipped experts count as found). With parallel
slots `live` describes only the newest request.

The HTTP server is a Python process; the engine is its child and holds the memory, so the process line
and per-process GPU memory follow the child (`strata-poly.exe` names the panel PolyStrata). A new engine
under the same Python process (Strata restarts or unloads it) is not a server restart.

### Not in 0.4.0

Recording to a file (hardware per request, energy, paging, expert cache), exact NInfer history from
its JSONL log. Shared GPU memory, paging and expert-cache
figures belong to that recording, not to the instrument.

### Validation

`python -X utf8 -m unittest test_inferdeck`: **93 tests, OK**. New: replays of the b12651 and NInfer
captures, the HTTP path to an NInfer-shaped fake server, engines with a bare `/slots`, the b12651 log
and the bounds on the input length, temperature episodes, device limits, CPU sensor selection, the
PCIe average, the temperature fields and every frame line at exact width from 100 to 160 columns with
and without them, and PolyStrata (a captured `/metrics`, a running request, back-to-back requests,
discovery behind the Python process, an engine restart). Checked live against NInfer during a
263 000-token prefill (engine named, progress and rate shown), with no server running, and against an
idle PolyStrata server found without its URL. Not verified: the interactive mode in a visible terminal
window, a PolyStrata request while InferDeck watched, and Strata 0.1.58 (Gyro).

## 11. 0.4.1: request state across readings, current errors

### What was wrong

Seen live with 0.4.0 on 2026-11-26 (screen capture, PolyStrata on :8194 after the port went offline and
came back): `127.0.0.1:8194: KeyError: 'total'` in red in the events panel, without a time, while the
history below went on filling.

- The Strata reading of `SlotAdapter` keeps `total` and `elapsed` per request, the counter reading used
  for NInfer keeps `signature` and `base`. A Strata poll without the `live` block went to the counter
  reading: the first poll after a reconnect (the fetch still took the server for llama.cpp, so `/metrics`
  was not read) and any poll whose `/metrics` failed or timed out. When that poll found the slot busy,
  its record had no `total`, and the next poll with `/metrics` raised `KeyError: 'total'` on every poll
  until the slot went idle. The opposite order raised `KeyError: 'signature'`. Reproduced with the 0.4.0
  code; the regression tests fail on it.
- The error was caught in the polling thread and stored per source, but never removed; it had no time,
  so a failure from long ago looked current. With two events per row it was also cut at half width.
- `_reset` on reconnect started InferDeck's own request numbers at 1 again while the history was kept,
  and read the Strata request list from scratch: a repeated number could merge or drop history rows,
  and the last ten finished Strata requests could be added a second time.

### Changes

- Every request record has the fields of both readings and says which one last updated it. A busy slot
  that is read the other way without going idle keeps its number; the other reading takes it over from
  that poll on (counters from the current sample, `total` from the `live` block).
- A Strata poll without `live` no longer uses the counter reading: the slot shows busy without phase
  and progress, keeps its number, and gets a new one only after it was idle or when its prompt size
  changes between two such polls, as before for a Strata without JSON `/metrics`.
- When the engine named for the port changes, the per-slot records are dropped; the count goes on.
- The request count and the ids of Strata requests already in the history survive a reconnect.
- Failures of a polling thread or machine task are kept as a run (text, first and last time, count).
  While it lasts it has a full-width red row with the time of the last failure, and the footer names
  it. The first good poll ends the run and leaves one event row (`…, 2× in 2.0 s, working again`). A
  different error of the same source ends the earlier run first. Devices that could not be opened at
  start stay as before (`errors`, fixed for the session).

### Cold, mixed and warm prefill

A prefill that reads the whole prompt and one that adds a few hundred tokens to a cached prefix of
100 000 do not run at comparable rates, and the history mixed them. Each request now has a kind from the
split InferDeck already had (llama.cpp `n_prompt_tokens_cache` from the start of the prefill, NInfer
`/slots`, Strata `reused`): `C` nothing cached, `M` cached prefix plus new tokens, `W` everything cached,
`?` when the split is missing or cached + new is not the input (a length derived from the log's context
end is not used as that check). A running prefill is `C` or `M` from its first processed batch; `W` needs
the stated length, so llama.cpp without a log shows `?` until the first batch ends.

The LED digits turn blue for a long, nearly cold prefill: at least 16 384 new tokens (stated, or already
processed) and at least 98 % of the input new. The share and not `C` alone, because a chat template or
system prompt can stay cached: in the NInfer capture the last request read 65 601 new tokens behind 287
cached ones (0.4 %), `M` by the letter and as expensive as a cold one. Checked on the fixtures: the
33 120-token NInfer request is `C` and blue, the 5 603-token PolyStrata request `C` and yellow, all other
recorded requests `M`.

### Not in 0.4.1

- llama.cpp numbers requests itself; after a llama.cpp restart its numbers start again, and a number
  already in the kept history can still collide. When llama.cpp and an engine without task ids follow
  each other on one port, their numbers can also meet.
- During a `/metrics` failure a Strata request that ends and is followed by one of the same prompt size
  between two polls is not told apart; the elapsed time that separates them in `live` is not available.

### Validation

`python -X utf8 -m unittest test_inferdeck`: **103 tests, OK** (93 earlier, unchanged, plus 6 in
`RequestStateAcrossReadings` and 4 in `PrefillKinds`). The six fail against the 0.4.0 code; the reconnect test fails there with
`KeyError: 'total'`. Not verified: a reconnect or `/metrics` failure of a live PolyStrata server while
0.4.1 watched it, and the interactive mode in a visible terminal window.
