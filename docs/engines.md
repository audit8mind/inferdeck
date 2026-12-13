# Engines

[← README](../README.md)

InferDeck asks the server what it is and does not assume llama.cpp. What is shown depends on what the
engine reports; a value an engine does not report is left out or named as not reported, never shown
as idle or zero.

| Engine | Recognised by | Live | Per finished request |
| --- | --- | --- | --- |
| llama.cpp | `build_info` in `/props` | `/slots`: phase, cached, new, output | exact from `/metrics` counter deltas or the server log |
| NInfer | header `X-NInfer-Version` on every reply | `/slots` for input and cached prefix, `/stats` for phase and progress | polled (`~`); request numbers are InferDeck's own count |
| Strata, PolyStrata | `service: strata` in `/health` (older: `build_info`) | JSON `/metrics`: phase, progress, cached prefix, output; experts on the GPU. A poll without it (first poll after a reconnect, `/metrics` failed) shows the slot busy without progress and keeps the request number | exact from `/metrics` (`requests`): prompt and decode time, expert share from VRAM, drafts |
| other servers with a bare `/slots` | `build_info` | busy or idle, prompt size | start and end as polled |

Verified against llama.cpp b12588 and b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(engine 0.1.66) with read-only captures (`tests/fixtures`). For a Strata server the process line shows
the engine child (`strata-poly.exe`), which holds the model's memory, not the Python server in front of it.

### Where each engine is found

**Auto**: InferDeck finds the listening port from the running process. **Default port**: it checks a known
address. **Manual**: you name the endpoint. On Linux, automatic discovery needs a loopback-accessible listener
whose owning process is visible to the SSH user.

| Engine | Windows, local view | Linux host over SSH |
| --- | --- | --- |
| llama.cpp | Auto: `llama-server` | Auto: `llama-server` |
| Strata, PolyStrata | Auto: a Python listener with a `strata.exe` or `strata-poly.exe` child | Manual: configure the port with the `llama.cpp` adapter; the probe reads Strata's JSON `/metrics` |
| Gufo | no Gufo-specific discovery or journal reader | Auto: `gufo` or `.gufo-wrapped` |
| NInfer | Auto: `ninfer-serve` | Auto: `ninfer-serve`, through the model-listing adapter |
| Ollama | Default port: `127.0.0.1:11434`, or `--ollama-url` | Auto: `ollama`, through the model-listing adapter |
| other OpenAI-compatible servers | no generic process discovery | Manual: configure the port with the `openai` adapter (model IDs and endpoint status) |

### What each endpoint reports

| Engine and view | While a request runs | After a request |
| --- | --- | --- |
| llama.cpp, Windows and Linux | `/slots`: slot state, cached and processed prompt tokens, output progress, context occupancy. Counter changes give the live prefill and decode rates (`~`). | A readable engine log gives the engine's own per-request timings. A `/metrics` counter delta is attached to a request only when it can belong to exactly one; ambiguous deltas stay unused. Otherwise the row comes from polling, with durations marked `~`. |
| Strata, PolyStrata, Windows and a configured Linux endpoint | JSON `/metrics`: phase, prompt progress, reused prefix, generated tokens. Work running outside the slot list has its own row; per-slot rates appear when the engine lists its slots. | The engine's `requests` records: prompt, reused and output tokens, prefill time, decode rate. |
| Gufo chat, Linux | `/slots` and `/metrics`: slot progress and counters. The slot LEDs show polling estimates. | With access to the container journal, `src journal` rows carry Gufo's own token counts, prefill and decode rates, server-side time to first token, duration and outcome. |
| Gufo image, Linux | model identity and readiness | From the container journal: image size, steps, encode, denoise and VAE times, total duration, or the reported error. |
| llama.cpp embeddings, Linux | the `--embedding` flag of the discovered process marks the endpoint | With access to the server log or journal, one row per input: token count, server-side latency, tokens per second derived from the two. One API call can give several rows. |
| NInfer, Windows | `/slots`: prompt length and cached prefix. `/stats`: phase and progress. The server-wide output counter counts for a request only while it runs alone. | Polling estimates; the request numbers are InferDeck's own count. |
| Ollama, Windows | `/api/ps`: loaded models, parameter size, quantisation, size, VRAM use, context size and time until unload, where reported | no per-request timings |
| NInfer, Ollama and the `openai` adapter, Linux | `/v1/models`: model IDs and endpoint status | no slot history, cache reuse or per-request throughput through this adapter |

For llama.cpp on Linux, `discover_engine_logs` (discovered listeners) or `engine_log` (a configured endpoint)
turns the log reader on. Time to first token in these rows is measured inside the engine; how long the caller
waited needs a trace on the client.

## Embedding servers

A llama-server started with `--embedding`/`--embeddings` logs no prompt or eval timing, only the start (`processing task`) and the release (`stop processing: n_tokens = N`) of each input. When such a server runs as a systemd service, its stdout/stderr go to the journal; the host probe then follows the journal of that process (`journalctl [--user] _PID=<pid> -f`, from attach time on) instead of a log file. Each input appears in the recent table as `embed` with its input tokens (`in`, = `n_tokens`), no output, and the server-side latency from start to release in milliseconds (`time`); `prefill` shows tokens per second over that span. Several inputs of one `/v1/embeddings` call appear as several rows. Without the `--embedding` flag on the command line such lines are not interpreted as embeddings. Checked against llama.cpp b12977 with Qwen3-Embedding-0.6B: 7 / 23 / 221 tokens as reported in the API usage, 49 / 74 / 262 ms.

## Image servers

A Gufo image server (every model in `/v1/models` has `"capability": "image"`, e.g. qwen-image-2.1-turbo) has no `/slots` or `/metrics`; InferDeck polls only `/v1/models` and `/health` there and shows the state "ready · image generation". Finished images come from the container journal, like Gufo chat requests: the `[image] event=generated` line (size, steps, mode, reference images, prompt-encode, denoise and VAE times) is joined by request id with the `[http] event=completed` line for `/v1/images/*` (duration, status). Each request appears as `image` with its total duration and `1024x1024 · 8 steps · encode … · denoise … · vae …`; a refused request (status ≥ 400) appears as `failed` with Gufo's error code. Seeds and prompts are not passed on. Checked by replaying a recorded gufo-image journal (three images of 21–29 s, one 400 invalid_request).
