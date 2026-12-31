# Engines

[← README](../README.md)

The table below covers ordinary endpoint polling. In [passive hybrid mode](host-overview.md#hybrid-operation-optional)
the probe reads existing gateway, Gufo and llama.cpp records. Only an explicit Gufo cache mode
can identify live reuse or a restore from RAM or SSD. A cached token count alone leaves the
method unknown.

For ordinary endpoints InferDeck asks the server what it is and does not assume llama.cpp. What is shown depends on what the
engine reports; a value an engine does not report is left out or named as not reported, never shown
as idle or zero.

| Engine | Recognised by | Live | Per finished request |
| --- | --- | --- | --- |
| llama.cpp | `build_info` in `/props` | `/slots`: phase, cached, new, output | exact from `/metrics` counter deltas or the server log |
| Crucible | `crucible_version` or `owned_by` set to `crucible` on Linux | Health supplies occupancy. A timestamped pool supplies sessions and allocation. PID-bound events supply decoder observations and live estimates. | Turn records supply measured counts, timings and mean decoders per pass. |
| NInfer | header `X-NInfer-Version` on every reply | `/slots` for input and cached prefix, `/stats` for phase and progress | polled (`~`); request numbers are InferDeck's own count |
| Strata, PolyStrata | `service: strata` in `/health` (older: `build_info`) | JSON `/metrics`: phase, progress, cached prefix, output; experts on the GPU. A poll without it (first poll after a reconnect, `/metrics` failed) shows the slot busy without progress and keeps the request number | exact from `/metrics` (`requests`): prompt and decode time, expert share from VRAM, drafts |
| Basalt 0.9.0 | `basalt` in `/props` build information or the service name in `/health` | Per-slot prompt progress, prefix, generated tokens, context and rate | Counts, prompt time, decode rate and TTFT from JSON `/metrics` |
| other servers with a bare `/slots` | `build_info` | busy or idle, prompt size | start and end as polled |

### PolyStrata RAM reports on Windows

When the Python listener uses `--config` with an absolute local path ending in `config.json`, InferDeck
looks for the adjacent `strata.log`. It does not open that configuration file. If the run log lives
elsewhere, use `--server-log PORT=PATH` with the local PolyStrata port. Use `--no-server-log` to turn
these notices off. A missing log leaves the normal HTTP readings available.

Only new lines count after attachment. Each engine process starts a fresh count. The host overview
shows `RAM reports` beside the endpoint. The events panel keeps a single neutral entry for that port
with the latest reported size and the count. Repeated notices can refer to the same memory.
[PolyStrata issue 800](https://github.com/simplexai-labs/PolyStrata/issues/800#issuecomment-7812302525)
documents a change in poly.16. Compare the host's available memory over time to assess actual pressure.

### Basalt on Windows

On Windows, Basalt's Python listener owns the port and its engine child holds the model memory.
Use the local detail view for the last request's expert and draft figures. An expert hit rate describes
accesses during that request. It cannot tell you how many experts fit in VRAM. An absent SSD share
stays unknown. A missing rate is shown as a dash. The API may require authentication.

Verified against llama.cpp b12588 and b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(engine 0.1.66) with read-only captures (`tests/fixtures`). For a Strata server the process line shows
the engine child (`strata-poly.exe`), which holds the model's memory, not the Python server in front of it.

### Where each engine is found

**Auto**: InferDeck finds the listening port from the running process. **Default port**: it checks a known
address. **Manual**: you name the endpoint. On Linux, automatic discovery needs a loopback-accessible listener
whose owning process is visible to the user running the probe. On the local Linux computer, the direct
collectors handle llama.cpp, NInfer and Ollama. Gufo, Crucible, engine children and
protected listeners use the local probe. Either direct URL option
also works without discovery. The right column below describes the separate SSH probe.

A direct llama.cpp-compatible server must return recognizable slots, properties, engine metrics
or an engine identifier. A web page, a generic health response or HTTP 404 alone gives
`unrecognized API`. An unused default address stays out of the overview.

| Engine | Windows, local view | Linux host over SSH |
| --- | --- | --- |
| llama.cpp | Auto: `llama-server` | Auto: `llama-server` |
| Basalt | Auto when a Python listener has a `basalt.exe` child | listener detection with standard counters only |
| Strata, PolyStrata | Direct process or recognized engine child | Direct process or Python controller with an engine child. Configured ports can use the `llama.cpp` adapter. |
| Gufo | process discovery with standard slots only | Auto: `gufo`, `.gufo-wrapped` or a verified Gufo executable mapped by the bundled Linux x86-64 loader |
| Crucible | no dedicated Windows discovery | Auto: `crucible`; manual adapter `crucible` |
| NInfer | Auto: `ninfer-serve` | Auto: `ninfer-serve`, through the model-listing adapter |
| Ollama | Default port: `127.0.0.1:11434`, or `--ollama-url` | Auto: `ollama`, through the model-listing adapter |
| other OpenAI-compatible servers | no generic process discovery | Manual: configure the port with the `openai` adapter (model IDs and endpoint status) |

### What each endpoint reports

| Engine and view | While a request runs | After a request |
| --- | --- | --- |
| llama.cpp, Windows and Linux | `/slots`: slot state, cached and processed prompt tokens, output progress, context occupancy. Counter changes give the live prefill and decode rates (`~`). | A readable engine log gives the engine's own per-request timings. A `/metrics` counter delta is attached to a request only when it can belong to exactly one; ambiguous deltas stay unused. Otherwise the row comes from polling, with durations marked `~`. |
| Basalt, Windows | `/slots` gives each active slot its own counters. Prefill uses newly read tokens. A live rate can be missing early in the request. | The ten most recent `/metrics` records can fill gaps between polls. The slot and start time distinguish requests across restarts. |
| Strata and PolyStrata on Windows and Linux | JSON `/metrics`: phase, prompt progress, reused prefix, generated tokens. Work running outside the slot list has its own row; per-slot rates appear when the engine lists its slots. | The engine's `requests` records: prompt, reused and output tokens, prefill time, decode rate. |
| Gufo chat, Linux | `/slots` and `/metrics` provide slot progress and counters. For identified Gufo servers, ~context uses prefix plus processed tokens during prefill and prompt plus decoded tokens during generation. Standalone polling retains observed results with lower bounds on output. | With access to the container journal, `src journal` rows carry Gufo's own token counts, prefill and decode rates, server-side time to first token, duration and outcome. |
| Crucible, Linux | `req-<id>` identifies a request. Pool and log observations can arrive at different times. | `crucible_turn` reports token counts, stage times, TTFT and optional draft counters. |
| Gufo image, Linux | model identity and readiness | From the container journal: image size, steps, encode, denoise and VAE times, total duration, or the reported error. |
| llama.cpp embeddings, Linux | the `--embedding` flag of the discovered process marks the endpoint | With access to the server log or journal, one row per input: token count, server-side latency, tokens per second derived from the two. One API call can give several rows. |
| NInfer, Windows | `/slots`: prompt length and cached prefix. `/stats`: phase and progress. The server-wide output counter counts for a request only while it runs alone. | Polling estimates; the request numbers are InferDeck's own count. |
| Ollama, Windows | `/api/ps`: loaded models, parameter size, quantisation, size, VRAM use, context size and time until unload, where reported | no per-request timings |
| NInfer, Ollama and the `openai` adapter, Linux | `/v1/models`: model IDs and endpoint status | no slot history, cache reuse or per-request throughput through this adapter |

Crucible reports aggregate capacity through `/health`. An unlabelled, unique integer gauge
in `/metrics` can fill a missing active count, queue length, session count or context limit.
Per-segment series and lifetime totals cannot supply a live request rate. KV schema 1 and
legacy snapshots without a version both need a valid `timestamp_s` for live display.
A newer schema leaves pool readings unavailable.

| Crucible source | What the screen can establish | When evidence is missing |
|---|---|---|
| Health and scalar gauges | Busy, capacity, queue and logical context limit | Keep unknown values blank or `—`. |
| Timestamped KV pool | Current allocation, session states, cumulative page and segment counters | Show the reason and hide the old values. Health remains independent. |
| Decode event | One engine-wide `active_decoders` sample, plus per-request rate estimates | A completion invalidates the old count. Wait for another consistent event. |
| Prefill event | Progress including restored rows, estimated processing rate for a compatible interval | No rate from an ambiguous initial chunk. |
| Finished turn | Reuse, fresh tokens, output, stage rates, engine TTFT and optional draft statistics | Do not infer TTFT, vision activity or an MTP mode from a model name. |

Occupied sessions can be waiting, paused or processing a prompt. The decoder gauge
can be lower than the number of decode rows. A new decode row without an event can
make a previous count ambiguous. `D/pass` describes a completed turn. Neither measure
establishes simultaneous execution on a GPU. See the [pool states](host-overview.md).

`crucible_prefill.done` includes restored tokens. InferDeck measures deltas between compatible
events and only uses the first observation as a rate when the whole count equals one fresh
chunk. A reset suppresses that interval. A decode event can instead supply a server mean.
The `~` rates are last observations. Several active requests can be waiting for a prefill.

Finished prefill uses `prefill_tokens / prefill_s`. Decode uses `generated_tokens / decode_s`.
When generated tokens are absent the adapter subtracts known forced tokens from completion
tokens, or uses the full completion for older records without the split. The output column
counts delivered tokens. Engine TTFT comes from `ttft_s` and the displayed duration combines
TTFT and decode time. A client trace is needed to measure end-to-end latency.
The draft column uses accepted and proposed drafts. It cannot identify a speculation method.

For llama.cpp on Linux, `discover_engine_logs` (discovered listeners) or `engine_log` (a
configured endpoint) turns the log reader on. Prompt evaluation and evaluation timings
can recover throughputs, reuse and output. These facts alone leave TTFT unknown.

## Embedding servers

A llama-server started with `--embedding`/`--embeddings` logs no prompt or eval timing, only the start (`processing task`) and the release (`stop processing: n_tokens = N`) of each input. When such a server runs as a systemd service, its stdout/stderr go to the journal; the host probe then follows the journal of that process (`journalctl [--user] _PID=<pid> -f`, from attach time on) instead of a log file. Each input appears in the recent table as `embed` with its input tokens (`in`, = `n_tokens`), no output, and the server-side latency from start to release in milliseconds (`time`); `prefill` shows tokens per second over that span. Several inputs of one `/v1/embeddings` call appear as several rows. Without the `--embedding` flag on the command line such lines are not interpreted as embeddings. Checked against llama.cpp b12977 with Qwen3-Embedding-0.6B: 7 / 23 / 221 tokens as reported in the API usage, 49 / 74 / 262 ms.

## Image servers

For Gufo chat, a slot returning to idle with an ID of -1 closes only its own
observed request. The poll-derived result reads **ended** when the finish reason is
unknown. A request entirely between polls can be absent. The logical context estimate
does not measure physical KV allocation. Missing counters or estimates above the
reported context limit leave the reading unavailable. Generic compatible endpoints
without a Gufo identity retain their native slot semantics.

A Gufo image server (every model in `/v1/models` has `"capability": "image"`, e.g. qwen-image-2.1-turbo) has no `/slots` or `/metrics`; InferDeck polls only `/v1/models` and `/health` there and shows the state "ready, image generation". Finished images come from the container journal, like Gufo chat requests: the `[image] event=generated` line (size, steps, mode, reference images, prompt-encode, denoise and VAE times) is joined by request id with the `[http] event=completed` line for `/v1/images/*` (duration, status). Each request appears as `image` with its total duration and `1024x1024 · 8 steps · encode … · denoise … · vae …`; a refused request (status ≥ 400) appears as `failed` with Gufo's error code. Seeds and prompts are not passed on. Checked by replaying a recorded gufo-image journal (three images of 21–29 s, one 400 invalid_request).
