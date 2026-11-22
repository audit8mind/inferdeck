# InferDeck — design rationale

The development was done against a live llama.cpp server, which was only read
(`GET /slots`, `/metrics`, `/props`, `/health`, the log file); no inference request was sent and
nothing was restarted. The findings below are reproduced from that server and are part of this
document's rationale.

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
ended between two polls is listed as `unseen`; one whose end was not observed as `unseen end`; one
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
