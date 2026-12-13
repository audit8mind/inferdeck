# Host overview

[← README](../README.md)

![InferDeck 0.6.0 on Linux, host overview at 120 × 30 for the computer it runs on: four requests decoding at once at 35 to 41 tok/s each on a four-slot Gufo server, AMD GPU at 97 %, 61 °C and 85 W, and three finished requests from Gufo's journal with their cached share](../evidence/frames/inferdeck-0.6.0-linux-four-requests-120x30.svg)

*Four requests decoding in parallel on Strix Halo. Each green readout shows the estimated decode rate for one slot
in tokens per second. Synthetic example based on measurements from a real run.*

## On Linux: this computer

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
See [Requirements and limits](reference.md#requirements-and-limits) for what the probe needs.

The frame at the top is drawn from a synthetic probe stream (`probes/overview_frames.py`). Its figures follow
what a 64 GB Strix Halo computer with Gufo measured: four requests at once about 38 tok/s each; in the recent
table, one request alone about 100 tok/s, the first token after 2.0 s for 5.9K new tokens and after 0.3 s for
a follow-up that reuses its prefix.

## Two hosts in four steps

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
[infrastructure.example.json](../infrastructure.example.json) shows the format: a host has a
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
[Requirements and limits](reference.md#requirements-and-limits) for the optional tools. A single SSH channel per host carries the sampler on stdin. The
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
