# InferDeck 0.6.0

A compact terminal monitor for local LLM inference on Linux and Windows: what the inference server is doing
right now, how much of each prompt comes from the cache, how fast prefill and decode run, how full the
context is, and how hot the GPU and the CPU are while they share the work. It needs only Python's standard
library.

![InferDeck 0.6.0 on Linux, host overview at 120 × 30 for the computer it runs on: four requests decoding at once at 35 to 41 tok/s each on a four-slot Gufo server, AMD GPU at 97 %, 61 °C and 85 W, and three finished requests from Gufo's journal with their cached share](evidence/frames/inferdeck-0.6.0-linux-four-requests-120x30.svg)

*Four requests decoding in parallel on Strix Halo. Each green readout shows the estimated decode rate for one slot
in tokens per second. Synthetic example based on measurements from a real run.*

### Live demonstration

Two machines. Five inference slots. One terminal.

<a href="evidence/video/inferdeck-live-demo.mp4?raw=true"><img src="evidence/video/inferdeck-live-demo-poster.png" width="480" alt="InferDeck in a terminal: a Windows laptop decoding at about 54 tok/s and a Linux host with four slots decoding at about 64 tok/s each, with the title InferDeck and the line Two machines. Five inference slots. One terminal."></a>

*Click the picture for the recording (100 seconds, 7 MB, no sound).*

A recording of InferDeck watching two local inference systems, at native speed:

- AMD Strix Halo, 64 GB unified memory, Linux: four concurrent inference slots
- RTX 5060 laptop, 8 GB VRAM, Windows: a local coding agent
- Prompt processing, cache reuse, token generation and hardware telemetry

The four server sessions are a scripted, repeatable load: the model returns source files with small changes, so
speculative decoding accepts most tokens and a single slot runs far above its usual rate. The laptop runs a
coding agent on a small prepared task. Generation rates vary with the workload and with how many speculated
tokens are accepted.

```
python3 inferdeck.py              # Linux: the overview for this computer, no inventory and no SSH
```

On Windows:

```
inferdeck                         # or: python inferdeck.py
inferdeck --llamacpp-url http://host:8080           # a server InferDeck cannot find by itself
inferdeck --demo                  # synthetic server, GPU and machine data
inferdeck --infrastructure        # host overview; i switches to the local detail view
inferdeck --once --width 120 --height 30      # one plain-text frame, e.g. for a log
```

Running `llama-server` and `ninfer-serve` processes, and Strata or PolyStrata servers (a Python process
running `strata.exe` or `strata-poly.exe`), are found by themselves, on whatever port they listen; no
port has to be given.

Keys: `q` quit · `p` pause the display · `h` recent requests on/off · `e` events on/off ·
`r` reset peaks and graphs · `+`/`-` slot poll interval · `?` help.

### On Linux

```
git clone https://github.com/audit8mind/inferdeck
cd inferdeck
python3 inferdeck.py
```

On Linux a plain start opens the host overview for this computer. It needs no inventory and no SSH: InferDeck
starts its probe (`host_probe.py`, the one it runs on SSH hosts) directly and reads its output. Running
`llama-server`, Gufo, Ollama and NInfer listeners are found by their process; Gufo requests appear as
`src journal` rows when the user may read the container's journal; CPU, RAM and AMD GPU readings (load,
temperature, power, VRAM, GTT, GPU processes) come from `/proc` and sysfs. With an `infrastructure.json` this
computer comes first, once, followed by the SSH hosts; `--local` leaves those out. `q` ends the probe and the
journal followers it started. `i` switches to the detail view, which is built for Windows and shows less here.
See "Requirements and limits" for what the probe needs.

The frame at the top is drawn from a synthetic probe stream (`probes/overview_frames.py`). Its figures follow
what a 64 GB Strix Halo computer with Gufo measured: four requests at once about 38 tok/s each; in the recent
table, one request alone about 100 tok/s, the first token after 2.0 s for 5.9K new tokens and after 0.3 s for
a follow-up that reuses its prefix.

## Host overview

### Two hosts in four steps

1. Clone the repository and start InferDeck: `python inferdeck.py`. Without an `infrastructure.json`
   it opens the local view, as before.
2. Check that `ssh <alias> python3 --version` answers without a password prompt or a host-key
   question: an entry for the host in `~/.ssh/config` (the alias may use letters, digits, `.`, `_`
   and `-`), a key the host accepts, and its host key in `known_hosts`.
3. Copy `infrastructure.example.json` to `infrastructure.json` (ignored by Git). Set `name` to a short
   host name, `ssh` to the alias and the endpoint's `port` to the port of your server on that host,
   or remove `endpoints`: running `llama-server`, Gufo, Ollama and NInfer listeners are found by
   themselves.
4. `python inferdeck.py` now opens the overview with this computer and the host. `i` switches to the
   local detail view; `--local` starts without the inventory.

On Windows an ordinary start registers the current computer and opens the detail view. Press
`i` for its overview. This needs no inventory, SSH connection or remote service.
When an `infrastructure.json` lies beside the script, an ordinary start loads it and
opens the overview instead; `--local` keeps to this computer. `--infrastructure` opens
the overview in any case. An explicit filename selects a different inventory. Local and remote collectors publish the same host, endpoint
and slot records to this view.
[infrastructure.example.json](infrastructure.example.json) shows the format: a host has a
`name` and an SSH config alias (`ssh`); `local` names this computer and defaults to its host name.
The endpoints list is optional. Each configured endpoint selects its own
`port`, `name`, `adapter` and optional `key_file` on that host. The `openai` adapter
lists model IDs. The `llama.cpp` adapter also reads health, slots and metrics; the
`gufo` adapter reads the same llama.cpp-style endpoints from a Gufo server. When a Gufo process owns the
port, the remote probe follows that container's request journal (`podman logs -f`) and the recent table lists
Gufo's own per-request record (`src journal`, cancellations as `cancel`). These rows are Gufo's measurements; the
live slot LEDs and every rate marked `~` remain estimates from polling.

On a registered Linux host the sampler uses `ss -Hltnp` to find loopback-accessible
listeners owned by visible `llama-server`, `gufo` (Nix: `.gufo-wrapped`), `ollama` and
`ninfer-serve` processes. The last two use the model-listing adapter. Newly discovered listeners are polled
without credentials. Configured ports keep their own adapter and key. A listener
that disappears on a successful scan stays as `offline` with its last slot rows; the
next new listener on that host takes its place (the same port first), so the blocks
below do not move. A new owner starts a fresh slot history. A failed scan leaves the last inventory in place and flags the discovery
failure. `--no-discover` keeps explicitly configured endpoint probes. Linux local
collection also uses procfs, AMDGPU sysfs and the listener list when the host
modules are present. The Windows detail view keeps its existing native collectors.

The local computer needs an OpenSSH client (`ssh` on the PATH; on Windows the built-in one). InferDeck
runs it with `BatchMode=yes` and `StrictHostKeyChecking=yes`, so the host must accept a key or agent
without a prompt and its host key must already be known. The remote Linux host needs `python3` (3.7 or
later) and read access to its kernel counters and the configured key file; see
[Requirements and limits](#requirements-and-limits) for the optional tools. A single SSH channel per host carries the sampler on stdin. The
sampler runs in memory, reads each endpoint over remote loopback and returns counters.
The bearer token stays on the host. Hardware and endpoint sampling run independently
at three-second intervals after each read. Disconnects retry after five seconds.

On monitored Linux hosts, the hardware rows also show processes with a readable
DRM render-node file descriptor. This includes standalone CLI benchmarks. `device open`
means a client was observed, and `active` means its GPU engine counter advanced between
samples. A model filename is shown when supplied through a recognized model argument.
Throughput and slot data require a separate endpoint measurement. Processes that start
and finish between samples or belong to inaccessible users can be missed. Each such host
has two fixed process rows that show only running processes: a process keeps its row while
it runs; once its PID ends the row reads `—` (the height stays) until a new process needs
it, and `+N more` counts running processes without a row. When the process's own PID listens
on an endpoint port (configured or discovered), the row names that port, e.g. `:18196`;
otherwise, as for an engine behind a separate HTTP process, the field stays empty.

An endpoint that becomes unreachable keeps the slot rows it last reported, marked
`offline` and without values, so its block and LED fields keep their place.

The infrastructure view shows the last six completed requests per endpoint, newest first,
with the time each ended. Rows stay until newer requests replace them, and the block keeps
its height while it fills; every slot keeps its detail row and its LED field (unlit while
idle), so lines do not move when a request starts or ends. Only a window too short for
everything drops the least important rows, active slots and endpoint status last.

The overview shows available/total RAM, allocated/total VRAM and used GTT/limit
separately. Available RAM turns yellow below 4 GiB and red below 2 GiB, and `min` gives
its lowest value since InferDeck started (or `r`). On a unified-memory host this is also
what a growing context can still take. A `last N s` row per host draws GPU load and the
summed live decode and prefill rates of its busy slots, one sample per second; a gap means
no reading. AMD GPUs are named from libdrm's `amdgpu.ids` table when the host has it.
When space allows, each host has retro LED digits for live slot throughput
and measured GPU/CPU temperatures. Each rate names its endpoint port and slot. The existing
phase colours apply to decode, prefill and long cold prefill.

Each slot row shows its context against the slot's `n_ctx` as a bar and percentage. With a
unified KV cache every slot reports the whole pool as its `n_ctx`; the slot rows then show
tokens only, and the shared-pool row compares the tokens all slots hold with the pool size.
For a host with `"unified_memory": true`, GTT comes first with a usage bar
and the reserved VRAM pool appears alongside as numbers. On an APU, SoC power includes CPU power. Each endpoint has its own slot
tracker. Slot IDs refer to reusable engine slots; request IDs are scoped to that engine.
The last server rates use counter deltas. Live slot rates marked `~` use polling.
Strata's `engine 1st` is its time to the first engine token. Client first-token
latency requires a client trace. Missing readings display as `—`.
An assigned slot with both token counters at zero shows how long the observer has seen
no progress. Once tokens advance, the slot reports its phase and occupied context.
From about 110 columns the completed requests form a table: outcome, end time, slot, request,
duration, source (`log`, `metrics`, `poll`), input, cached share with the prefill kind
(`C` cold, `M` mixed, `W` warm, `?` unknown, as in the detail view), new tokens, prefill
rate, output and decode rate. A prefill rate for fewer than 512 new tokens is shown in
brackets: it measures start-up cost, not throughput. Narrower terminals use two lines per
request. The history preserves an engine-reported `length`: a backend
can also return it when a reasoning-loop guard fires. Reported repeat coverage
and the model filename behind an advertised alias are displayed when available. A polled
output count is a lower bound until a final count is available. A zero observed
before decode gives no final output count. `server` is the engine-reported duration;
`observed` is approximate and bounded by the polls. Client latency is a separate measurement.

A host's `led_ports` (a list of port numbers, optional) chooses which endpoints get the large slot LEDs and in which
order, for example `"led_ports": [18196, 18194]`. Without it every endpoint's slots get LEDs. The slot tables below
the LEDs always list every endpoint.

Configured llama.cpp endpoints can opt into `engine_log`. A host can opt its
discovered llama.cpp listeners into the same reader with `discover_engine_logs`.
The SSH probe uses `ss`
to identify the listening process and follows its open regular log file (stdout,
stderr or `--log-file`). It recognises a startup record in the last 8 MiB, then
forwards only numeric events appended after attachment. These include short requests
that complete between polls. A confirmed unified KV pool and its global capacity
appear once at endpoint level. Pipes, journal-only output or an unrecognised log
leave the monitor on API and polling data.
Disconnected hosts and samples older than 15 seconds suppress their live values.
Press `i` to return to the local detail screen, or `q` to close the monitor.

## What the screen shows (120 × 30)

![InferDeck 0.4.1 watching PolyStrata at 120 × 30: decoding at 44.6 tok/s, GPU and CPU temperature as LED digits, input split, context, process memory, GPU, system, and nine recent requests with cold and mixed prefills](evidence/frames/inferdeck-0.4.1-live-polystrata-120x30.svg)

A live capture (`inferdeck --once --color --width 120 --height 30 --collect 165`): PolyStrata on a laptop with an
8 GB GPU, serving a chat workload of two conversations. Requests 11 and 16 are their cold first turns; request 20
is decoding. `inferdeck --demo` shows the same layout with synthetic data.

<details>
<summary>The same frame as text</summary>

```
InferDeck 0.4.1  20:51:38  up 2:45                                          h history  e events  p pause  ? help  q quit
── inkling2-mini ─────────────────────────────────────────────── PolyStrata 127.0.0.1:8194 · n_ctx 139'264 · pid 2440 ──
  DECODE    task 20  ·  mixed prefill  ·  request ~9.6 s  ·  first token after ~3.5 s  ·  decoding 6.0 s
     █ █ █ █  █▀▀  decode    44.6 tok/s                         █████  last done 36.8     █▀▀ ▀▀█ GPU°C    ▀▀█ █▀█ CPU°C
     ▀▀█ ▀▀█  █▀█  prefill      — tok/s                     ▅██        last done 201.5    █▀█ ▀▀█ pk 73      █ █▀█ pk 85
       ▀   ▀▄ ▀▀▀  DECODE tok/s · live   this request: decode 44.4  prefill 799.4         ▀▀▀ ▀▀▀  62 W      ▀ ▀▀▀  27 W
 input   15'893 tok = 13'057 cached (82.2%) + 2'836 new   output 250
 context ███░░░░░░░░░░░░░░░░░░░░░░░░░░░ 16'143 / 139'264 11.6%  free 123'121
 process strata-poly.exe  WS 8.3 GiB  private 9.0 GiB (peak 9.5)   GPU dedicated 6.7 GiB  shared 0.4 GiB
 experts 1'399 cached on the GPU (4.4 GiB)  ·  last request 89.7% of expert uses from VRAM
── GPU 0 · RTX 5060 Laptop GPU ──────────────────────────── ── System ──────────────────────────────────────────────────
 util  ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁█████████  97%  SM 2407 MHz            CPU    ▁▁▁▂▁▁▁▂▁▁▂▂▁▁▁▃▄▃▄▄▄▄▄▄  41%
 temp  63°C  peak 73°C 20:49:51  GPU limits 87/89            CPU    78°C  peak 85°C 20:49:40  27 W  peak 30 W
 power 62/65 W  peak 86 W  clocks limited: power cap         RAM    ██████████░░ 26.5/31.3 GiB  avail 4.8  min 4.1
 PCIe  RX 0.2 / TX 0.1 GB/s  at the GPU · 5 s mean           commit ███████░░░░░ 43.1/79.3 GiB  free 36.2  pk 43.9
 VRAM  ████████████ 7.7/8.0 GiB  shared 0.4 GiB pk 0.6       InferDeck 0.10% CPU (all cores) · 47 MB private
── recent requests ───────────────────────────────────────── log/metrics = server-measured · slots = polled, ~ ±0.5 s ──
 task       done   input   cached    new  prefill  tok/s output   decode  tok/s context status     src
 19     20:50:55  13'058  79.4% M  2'696     13 s  201.5    207    5.6 s   36.8  13'265 done       metrics
 18     20:50:36  10'363  75.9% M  2'497    6.8 s  366.1    194    4.2 s   46.5  10'557 done       metrics
 17     20:50:25   7'867  66.5% M  2'636    3.2 s  826.9    500     14 s   36.7   8'367 limit      metrics
 16     20:50:08   5'232   0.0% C  5'232    5.0 s   1042    226    4.9 s   46.6   5'458 done       metrics
 15     20:49:58  16'739  83.1% M  2'829    3.6 s  779.8    280    6.4 s   43.9  17'019 done       metrics
 14     20:49:48  13'911  79.5% M  2'856    3.5 s  807.6    158    3.5 s   44.8  14'069 done       metrics
 13     20:49:41  11'056  70.7% M  3'239    3.8 s  856.9    337    7.3 s   45.9  11'393 done       metrics
 12     20:49:30   7'818  64.0% M  2'817    3.3 s  847.6    455    9.7 s   46.8   8'273 done       metrics
 11     20:49:17   5'002   0.0% C  5'002    8.7 s  575.7    500     11 s   44.8   5'502 limit      metrics
── events ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
 20:48:53  Strata 127.0.0.1:8194 online
 no warnings
```

</details>

Top to bottom: model, engine and server · phase (PREFILL, DECODE, IDLE, BUSY = the server reports no
phase, UNKNOWN = slot data incomplete) with elapsed times · the headline: live token rate, decode and
prefill rows with graphs, and at the right the GPU and CPU temperature with session peak and watts ·
input split into cached prefix and new tokens, output against the request's limit where the engine
reports one · context occupancy and what is left · server process memory, and for Strata the experts held
on the GPU · GPU and system · recent requests · events · warnings and offline servers on the last line. On smaller terminals the least important rows are dropped; nothing
wraps or scrolls. The temperature fields need 118 columns; below that the temperatures are in the GPU
and System blocks only.

## Engines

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

## What the numbers mean

| Field | Source and meaning |
| --- | --- |
| `input` | llama.cpp: `n_prompt_tokens_cache` + `n_prompt_tokens_processed` once prefill is done. During prefill llama.cpp does not expose the request length. With the server log the line shows it: exactly where the log has `task.n_tokens` (up to b12588), and as `≈ N` where the log only has progress fractions (b12651), once those pin the length to 3 %; before that the logged fraction is shown as a bar. Without a log the line reads `≥ N so far`. NInfer states the request length and the cached prefix in `/slots` from the start. |
| prefill kind | `C` cold: nothing taken from the cache. `M` mixed: a cached prefix plus new tokens. `W` warm: the whole prompt from the cache. `?`: the cache split is not reported, or cached and new do not add up to the input. Shown in the history beside `cached`, after `last done` for the prefill rate, on the `last` line and on the status line of a running request. Cold describes the prompt, not the server: a server running for hours reads an unseen prompt cold. Cold and mixed prefill rates are not comparable. llama.cpp and Strata recompute at least one token, so `W` is rare there; a running prefill counts as warm only when the engine or the log states its length. |
| `output` | llama.cpp: `next_token.n_decoded` against `n_predict`, with `~time to limit` when there is room. NInfer: the server-wide decode counter since the request began, so only while one request runs; NInfer does not count control tokens there. |
| `context` | llama.cpp: `n_prompt_tokens`, the slot's token count (prompt **and** output); it is not added to the output again. NInfer: prompt plus the output counted so far; idle, the retained session. |
| `decode` / `prefill` live | Rate of the token counters over the last ~4–5 s of *counter changes*. Prompt batches read as their real rate, not as alternating 0 and 512 tok/s. A stall pulls the rate down instead of freezing it. |
| LED digits | The live rate of the current phase: green decode, yellow prefill, grey = last request while idle. Blue: a long, cold prefill (at least 16,384 new tokens and at least 98 % of the input new), the expensive case whose rate is not comparable with a cached one. The caption names the kind (`COLD PREFILL`, `MIXED PREFILL`, `WARM PREFILL`). |
| LED temperatures | GPU (NVML) and CPU temperature as read this second, large; below them the session peak (`pk`) and the power in watts. Green below the warning level, yellow from it, red from the alarm level. From 100 °C a narrow leading 1 lights up. |
| CPU temperature | An ACPI thermal zone from Windows' performance counters, no driver needed. Windows does not say what a zone measures. On the development laptop the single zone followed a CPU-only load step from 43 to 100 °C within 12 s while the GPU idled, and fell back within seconds (see DESIGN.md §10). With several zones none is shown until `--cpu-temp-zone` names one. |
| CPU power | Windows' `Energy Meter` counter for the CPU, in watts. |
| GPU limits | Warning and alarm level default to the GPU's own regulation target and maximum operating temperature from NVML (87 and 89 °C on the RTX 5060 Laptop), unless set by option. A temperature episode starts after 5 s at or above the warning level and ends after 15 s below it; all episodes of a sensor share one event row. |
| `PCIe RX / TX` | Throughput as the GPU sees it: RX is host to GPU. NVML measures 20 ms per call, so single values scatter widely; shown is the mean of the last five seconds. |
| `shared` | WDDM shared GPU memory, as a plain number. For llama.cpp growth here means VRAM spill; NInfer keeps its expert weights there on purpose (pinned host memory). InferDeck does not judge it. |
| `request` | Average of the running request. Beside the temperature fields it moves to the legend row (`this request: …`). |
| `last done` / history | Per completed request. `src log`: from the server log (exact). `src metrics`: from `/metrics` counter deltas, exact when one request ended in the 2-s scrape window. `src slots`: from polling, durations marked `~`. A prefill rate in brackets, e.g. `(56.1)`, belongs to a prefill of fewer than 512 new tokens: that is start-up cost, not throughput, and `last done` skips it. |
| `first token after` | Prefill time of the running request (server log or `/metrics` when available, otherwise observed). |
| `N waiting` | Requests queued behind the running ones (`requests_deferred`, or NInfer's `requests.waiting`). |
| peaks | `peak`, `min`, `pk` are since InferDeck started (or `r`), shown next to the current value. |

## Data sources and cadences

| Source | Interval | Notes |
| --- | --- | --- |
| `/slots` | 500 ms (`--interval`) | one kept-alive HTTP connection per server |
| NInfer `/stats` | with `/slots` | only for NInfer |
| `/metrics` | 2 s | finished-request counters (llama.cpp) |
| `/props` | 60 s | model, quantisation, `n_ctx`, engine |
| llama.cpp server log | 1 s, appended bytes only | found from `--log-file` on the server's command line, or `--server-log` |
| NVML (temperature, power, util, clocks, throttle reasons) | 1 s | NVIDIA only |
| NVML PCIe throughput | 1 s | two calls of about 30 ms; `--no-pcie` turns it off |
| CPU temperature and power | 1 s | Windows performance counters; `--no-cpu-sensors` turns it off |
| Windows memory, commit, CPU | 1 s | CPU load as in Task Manager (share of time) |
| WDDM GPU memory per process and adapter | 2 s | performance counters |
| server process memory | 2 s | working set, private bytes |
| listening ports → processes | 5 s | a new PID on a server port counts as a restart; a `llama-server` or `ninfer-serve` process, or a Python process with a Strata engine child, listening on any port is added as a server, and dropped again when it is gone |
| Ollama `/api/ps` | 2 s | |
| screen | 4 FPS (`--fps`) | only changed lines are written |

Offline servers are retried every 3 s (Ollama 5 s) without a second connect attempt.

A poll or sampling task that raises does not stop InferDeck. While it keeps failing, the events panel
shows it in red on a row of its own with the time of the last failure and, after the first, how often
and since when; the footer names it (`! 1 failing: …`). The first good poll removes it and leaves one
event row (`…, working again`). InferDeck's own request numbers (NInfer, Strata) continue across
reconnects, so rows already in the history are neither merged with nor repeated by later requests.

With `--pi-agent-dir`, the context line shows the configured default model's Pi window and
compaction threshold from 120 columns on. The reserve uses the model override, then the global
setting, then Pi's default of 16,384 tokens. InferDeck reads these files without changing them.

## Options

```
--llamacpp-url URL        repeatable; default http://127.0.0.1:8080, :8193 and :8194
--ollama-url URL          repeatable; default http://127.0.0.1:11434
--no-ollama / --no-gpu
--no-discover             only the configured URLs, no search for server processes
--infrastructure [FILE]   host overview; FILE defaults to infrastructure.json beside the script
--local                   this computer only, even if infrastructure.json exists
--server-log [PORT=]PATH  llama-server log (otherwise taken from the server's --log-file)
--pi-agent-dir DIR        show Pi's context window and compaction threshold (read-only)
--interval MS             /slots poll interval, 250..5000, default 500
--fps N                   screen refreshes per second, 1..10, default 4
--temp-warn C / --temp-alarm C            GPU levels; default: the GPU's own limits from NVML, else 80 / 85
--cpu-temp-warn C / --cpu-temp-alarm C    CPU levels, default 90 / 97
--cpu-temp-zone NAME      which ACPI thermal zone is the CPU when the machine has several
--no-cpu-sensors / --no-pcie
--demo [--demo-at S]      synthetic data (S = virtual second shown by --once)
--once [--collect S] [--color] [--width W] [--height H]
```

## Requirements and limits

- Windows 10 1709 or later, Python 3.12 or later (tested with 3.13), a terminal with VT support
  (Windows Terminal, conhost, PowerShell, cmd). `--demo` and the server parts also run elsewhere.
- On Linux: Python 3.12 or later (tested with 3.14) for InferDeck itself, and on the same computer what the
  probe needs on a host (see the host overview point below); no SSH client.
- GPU telemetry needs an NVIDIA driver (NVML). The WDDM memory counters are vendor-neutral; with several
  adapters the shared figure belongs to the adapter with the most dedicated use.
- InferDeck only sends GET requests and reads files; it never sends an inference request.
- Host overview: an OpenSSH client on this computer and, on each Linux host, `python3` 3.7 or later (tested with
  3.14), `/proc`
  and `ss` (iproute2) for the listener discovery. GPU readings come from AMDGPU sysfs (other GPUs appear
  without readings); GPU processes from DRM render-node fdinfo. Optional: `journalctl` for engines that log to
  the journal, rootless `podman` for Gufo's container journal, `systemctl --user` for engine profiles. The probe
  runs as the SSH user and sees only what that user may read.
- Across four rounds on one remote inference host, median time to first token was 1.99 s with monitoring off and
  2.00 s with the SSH overview active. Median decode throughput was 100.8 and 100.7 tok/s, respectively. See
  "Cost" in [DESIGN.md](DESIGN.md) for the measurement and what it used on both machines.
- See [DESIGN.md](DESIGN.md) for the design rationale, measurements and the list of data limitations.

## Tests

```
python -m unittest -v test_inferdeck test_infrastructure
```

Tests cover fake llama.cpp/NInfer/Ollama servers on free localhost ports, replays of read-only
captures of llama.cpp b12588, llama.cpp b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(`tests/fixtures`), request numbering across reconnects, engine changes and `/metrics` failures,
layout checks at 100×25, 120×30, 160×40 and small sizes, and Windows API checks (skipped elsewhere).
`test_infrastructure` covers the inventory, the SSH probe's parsers (listeners, GPU processes, engine logs,
journals, profile state) and the overview's layout with fake hosts; it needs no SSH connection.

## Changes

See [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).

## Authorship

Authored by Audit8Mind.

## History and Strata endpoints

- Each endpoint lists its last ten finished requests. A window too short for everything first gives up the detail rows (`prompt — prefix — …`) of slots without data (offline, no data), from the bottom up, then shrinks every history, row by row, down to three; only then are LED displays dropped (wrapped LED rows first).
  Rows do not expire. A discovered local server that stops keeps its block, marked "stopped HH:MM", with the
  requests it finished, until a new server on the same port takes them over; the last three stopped servers are kept.
- A Strata server (its /metrics is JSON) fills the history from its own request list: exact prompt, reused and output
  tokens, prefill and decode rates (source "strata"). Its "live" block gives the LED its phase and rate; Strata
  reports a prefill rate only after the first prompt block (32K tokens by default).
- Strata can serve a request outside its slots (`live.outside_slots`). `/slots` then reads idle. Every Strata block therefore has a fixed row `outside slots`: `—` while nothing runs there, otherwise state and phase, prompt (and reused) tokens, output against the limit and the live decode rate, or `reading` with the prompt read so far and the prefill rate. The rate also feeds the host's decode/prefill trend. The slot LEDs stay idle, because the slots are.
- When Strata's live block lists its slots (`live.slots`, with state, generated tokens and tok_s per slot), each busy slot takes its phase and decode rate from there, so every slot LED shows a rate with several requests in parallel. That per-slot tok_s is the mean since the request started (generated / elapsed), shown as an estimate (`~`). A reading slot gets the live prefill rate only while it is the only one reading.
- A remote endpoint with a busy slot is polled every second, an idle one every three seconds.

## Embedding servers

A llama-server started with `--embedding`/`--embeddings` logs no prompt or eval timing, only the start (`processing task`) and the release (`stop processing: n_tokens = N`) of each input. When such a server runs as a systemd service, its stdout/stderr go to the journal; the host probe then follows the journal of that process (`journalctl [--user] _PID=<pid> -f`, from attach time on) instead of a log file. Each input appears in the recent table as `embed` with its input tokens (`in`, = `n_tokens`), no output, and the server-side latency from start to release in milliseconds (`time`); `prefill` shows tokens per second over that span. Several inputs of one `/v1/embeddings` call appear as several rows. Without the `--embedding` flag on the command line such lines are not interpreted as embeddings. Checked against llama.cpp b12977 with Qwen3-Embedding-0.6B: 7 / 23 / 221 tokens as reported in the API usage, 49 / 74 / 262 ms.

## Image servers

A Gufo image server (every model in `/v1/models` has `"capability": "image"`, e.g. qwen-image-2.1-turbo) has no `/slots` or `/metrics`; InferDeck polls only `/v1/models` and `/health` there and shows the state "ready · image generation". Finished images come from the container journal, like Gufo chat requests: the `[image] event=generated` line (size, steps, mode, reference images, prompt-encode, denoise and VAE times) is joined by request id with the `[http] event=completed` line for `/v1/images/*` (duration, status). Each request appears as `image` with its total duration and `1024x1024 · 8 steps · encode … · denoise … · vae …`; a refused request (status ≥ 400) appears as `failed` with Gufo's error code. Seeds and prompts are not passed on. Checked by replaying a recorded gufo-image journal (three images of 21–29 s, one 400 invalid_request).

## Discovered servers in the overview

- A server with `--embedding` gets `ready · embeddings`, slot rows without the prompt/prefix/fresh detail row and
  three history rows.
- Running test servers found by discovery get LEDs after the configured `led_ports` (not embedding or image
  servers) and a full block; once they end, block and LEDs go.
- So the height changes when an engine really starts or stops (or a profile is switched), never with prefill,
  decode or idle.

## Engine profiles (optional)

Endpoints that replace each other on one host (one engine is stopped before the other starts) can share a
`group`. Each may name its `profiles`, a map from a profile name to the systemd user unit that runs it, e.g.
`"profiles": {"bulk": "strata-bulk.service"}`. The SSH probe reads each unit's state with
`systemctl --user is-active`. If a script switches between the profiles, two optional host keys describe it:
`profile_lock`, a lock file the switcher holds with `flock` while it switches (looked up in `/proc/locks`, never
taken), and `profile_log`, a log whose last `YYYY-MM-DD HH:MM:SS switch <profile>` line names the target. InferDeck
changes nothing. Without systemd, units or a switcher the group is shown as configured.

- The chosen profile (its unit runs) is shown with its slots and LEDs, labelled `name · profile (engine :port)`,
  beside the engine's observed state. Chosen but unreachable reads e.g. `Inference · coder … API unreachable`.
- Profiles at rest are not shown: no line, no LEDs, no slot rows. Only a profile whose unit is in another state
  than inactive (e.g. `failed`) is named under the chosen one, `profile  Bulk :18300 (bulk failed)`.
- During a switch the endpoint shown before keeps its place, slots and LEDs and reads `switching to <target>`.
  Afterwards the chosen one takes the place; the LED area then follows its slot count. A profile switch is a
  configuration change, so this is the one case where the height follows the engine.
- An engine that answers is shown even when no configured unit runs, so a server started by hand is not hidden.
- No profile chosen (every unit read, none runs, no member answers, no switch under way): the group is not
  shown. Only when a unit failed does it get one line, `Inference  no profile running   Inference :18194 (coder
  failed)`. A host that then shows no endpoint at all reads `No inference endpoint observed`.
