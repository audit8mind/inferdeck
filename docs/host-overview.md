# Host overview

[← README](../README.md)

![InferDeck 0.7.0 on Linux, host overview at 120 × 30 for the computer it runs on: four requests decoding at once at 35 to 41 tok/s each on a four-slot Gufo server, 153 tok/s together, the GPU at 97 % and 85 W, the last 16 seconds of GPU, CPU, decode and prefill as graphs in the same columns, and three finished requests from Gufo's journal with their reused share](../evidence/frames/inferdeck-0.7.0-linux-four-requests-120x30.svg)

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
The local probe shares its listener scan with the direct collectors. Explicit `--llamacpp-url` and
`--ollama-url` addresses appear even with `--no-discover` or without `ss`. A loopback URL takes precedence
over discovery on its port. A non-loopback URL appears under `Endpoint / host unassigned`. The automatic
Gufo collector uses the probe and its journal. Use discovery for Gufo instead of overriding its port with
a direct URL. The SSH hosts keep their own configured adapters and polling intervals.

See [Requirements and limits](reference.md#requirements-and-limits) for what the probe needs.

The frame at the top is drawn from a synthetic probe stream (`probes/overview_frames.py`). Its figures follow
what a 64 GB Strix Halo computer with Gufo measured: four requests at once about 38 tok/s each; in the recent
table, one request alone about 100 tok/s, the first token after 2.0 s for 5.9K new tokens and after 0.3 s for
a follow-up that reuses its prefix.

## AMD Strix Halo over SSH

On AMD Strix Halo, the CPU and GPU share memory. This guide shows how to monitor both
from another computer. The same SSH setup works on other Linux hosts, including machines
without an APU. The driver and firmware determine which extra readings are available.

### Connect from your workstation

Keep InferDeck and `infrastructure.json` on the computer where you watch the screen.
You need Python 3.12 or later and the OpenSSH client there. The remote host needs an SSH
account that can run `python3` and read the relevant Linux counters. InferDeck sends the
probe over standard input. It runs in memory as that user for the session, without root,
third-party Python packages or a permanent service.

1. Replace `gpubox` with your SSH alias. After verifying the host key and setting up key
   or agent authentication, check that this command prints the remote Python version
   without prompting.

   ```sh
   ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes gpubox python3 --version
   ```

   The basic probe requires Python 3.7 or later. Use Python 3.9 or later for
   [automatic detection of the bundled Linux Gufo server](reference.md#requirements-and-limits).

2. Save this example as `infrastructure.json` beside `inferdeck.py`, or add the host
   to your existing `hosts` list. Use the same SSH alias as above.

   ```json
   {
     "hosts": [
       { "name": "APU", "ssh": "gpubox", "unified_memory": true }
     ]
   }
   ```

   On Strix Halo, `unified_memory` puts GTT first in the memory row and labels power as
   `SoC`. Omit this setting for a discrete GPU. It does not enable extra sensors.

3. Run `python inferdeck.py` on Windows or `python3 inferdeck.py` on Linux.
   Look for `SSH connected` beside `APU`. A separate engine row confirms discovery.
   If only the host appears, check the listener requirements below or
   [configure the endpoint explicitly](#two-hosts-in-four-steps).

The probe polls supported APIs over the remote host's own loopback interface. The
inference port can stay private. InferDeck sends no model requests. If even a status
check could wake the model, see [passive monitoring for compatible gateways](#hybrid-operation-optional).

### What each reading needs

| Reading | What the SSH user needs on the Linux host |
| --- | --- |
| CPU and RAM | Read access to `/proc/stat` and `/proc/meminfo`. |
| Automatic engine discovery | `ss` from iproute2, a [supported listener](engines.md#where-each-engine-is-found) reachable over loopback and visibility of its owning process. |
| Slot activity and rates | The [API readings the engine exposes](engines.md#what-each-endpoint-reports). Protected APIs may need [credentials on the host](#credentials-for-discovery). |
| Request history | Optional engine logs, system journals or Gufo container logs can supply timings and short requests missed between polls. |
| GPU load, temperature and memory | The corresponding AMDGPU files under `/sys`. GPU process rows also need readable DRM client data in `/proc`. |
| [Storage and I/O stalls](#storage-on-linux-hosts) | `/proc/diskstats` for disk activity, Linux pressure stall information (PSI) for host stalls and the identified engine's cgroup `io.pressure` for engine stalls. |

For discovered llama.cpp or Crucible servers, add `"discover_engine_logs": true` to the
host entry in your local inventory to follow supported logs. Standalone Gufo can use
slot polling alone. Use `--no-server-log` to skip log collection.

### DRAM bandwidth and limits on AMD APUs

The Radeon 8060S on Strix Halo is a tested example. InferDeck needs a readable AMDGPU
`gpu_metrics` table in **format 3.0** for `DRAM` and `limit`. Other APUs can expose a
different format. Host and engine monitoring still work without these two rows.

`DRAM` measures reads across the whole chip, including the CPU. The firmware value wraps
every 65.536 GB/s. To count wraps, the probe needs one continuous second at or below 2% GPU
activity as a reference. A new session or a sampling gap over 250 ms can leave `DRAM` at
`—` until the next quiet interval. Inference can keep running. The `limit` counters work
independently. See [Memory traffic and limit](#memory-traffic-and-limit) for the details.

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

The `crucible` adapter samples health, metrics and the optional KV pool. It can follow the
PID's journal or a regular file verified against that process's redirected stderr.
The probe exports selected counters, request IDs and stages. A refusal on a protected
engine API stops log collection. A missing optional pool leaves health usable.

- `busy` counts occupied requests. A pool row may lead health by one poll. Anonymous rows
  preserve capacity without assigning slot IDs. `decoders` uses the freshest consistent
  engine-wide `active_decoders` observation once. `D/pass` is a completed turn's reported
  mean. These readings cannot establish simultaneous GPU execution or exclude contention.
- `prompt` is the reserved length. `done` includes restored rows. `output` counts generated
  tokens so far. Only decode shows a logical prompt-plus-output context estimate. The
  pool bar shows active token capacity. Cached and free tokens have separate counts.
- Allocated and maximum segment bytes are shown in GiB when space permits. Growth,
  shrink, cold evictions, pressure and idle eviction pages and preemptions are cumulative
  engine counters. Treat each counter independently across restarts and resets.
- Live decode and decoder count expire after four seconds. The last measured prefill
  chunk can remain for 30 seconds while the pool confirms prefill. A stale host sample
  invalidates live readings after 15 seconds. A completion invalidates the previous
  decoder observation immediately when the monitor receives the event.
- `current` marks a reading up to one second old. Older eligible readings say `sample`
  with their age in seconds. The probe compares `timestamp_s`
  with the monitored machine's own clock. InferDeck adds time since receipt. Network
  transit time is unknown. This is a sampled observation, not an atomic server view.
- `KV stale` suppresses pool readings older than four seconds, implausibly future-dated
  snapshots and cached rows contradicted by a newer health count or a completion.
  `KV unavailable` includes reads with no usable age. Denied access, unsupported
  endpoints and unknown schemas have distinct warnings. A fresh measurement restores
  the values. No additional probes are made to fill a gap.

Discovery can recover recent Crucible turn records from the current boot and PID
(up to 128 journal lines and 15 seconds since the previous scan). If a loading GPU process
was observed with a regular stderr file, the probe remembers its identity and offset.
After access checks it can recover complete turns appended since that observation
(up to 1 MiB). Recovered file turns without an original clock show `—` for the end time.
The file follower timestamps new unclocked events at receipt. Earlier requests, writes
during a disconnect and gaps after log rotation may be absent. A GPU process with
no matching listener can appear while the preceding endpoint is still offline.
The separate `Past` table shows up to three of the latest completions across previous endpoints and standby profiles.

See [engine measurements](engines.md) for the rate definitions and fallback rules.

Gufo completions are delivered as soon as the journal follower reads them. Replaying the same
container, request ID and completion timestamp adds no row. The follower has a bounded drain on
shutdown. A newly discovered Gufo container can include records since the previous scan
(up to 15 seconds). Standalone Gufo uses the HTTP slot measurements when there is no
container journal. Its slot history can miss a short request between polls.
The slot task ID and the HTTP request ID in the table are separate counters.
If `podman` cannot start or `--no-server-log` is set, the API readings continue without journal data.

### Following experimental profiles

Leave discovery on to follow services started after the screen opens. A new port gets a collector
only for a recognized listener. Other process names suggesting inference are displayed as
`unverified · no telemetry` without probing them. This is a bounded name heuristic. A generic Python
process without an identifiable worker can be invisible. Hybrid hosts keep their passive policy.

`idle` requires a slot reading. `offline` indicates a listener has gone. A listening process may have
no compatible API. Missing or denied metrics leave rates unknown. A failed scan preserves the last
inventory. A stale sample cannot supply current throughput. Set `"follow_listeners": true` on an SSH host
to give active services display priority over confirmed offline endpoints.

For Strata JSON statistics, `total` refers to counters since the engine started. `last` is the
request-level fallback. The optional `draft` column shows accepted proposals as a fraction of
offered proposals per completed request, or the provider's reported percentage. Missing counts
and an empty denominator display as a dash. A known native method flag such as `--dmtp5` takes
precedence over the outer controller's draft setting. The conversation cache line shows parked
entries, capacity, the cumulative fraction of reused prompt tokens and evictions. Expert hits
refer to the latest request when reported. Prefix reuse in the table remains per request.
Only an exact match shows `100.0%`. For example, reusing 79,984 of 80,000 tokens shows `99.98%`.
A partial match that rounds to 100% even with two decimals reads `>99.9%`.

#### Credentials for discovery

Discovery defaults to unauthenticated reads. To authorize a discovered worker, add a
`discovery_keys` object to the SSH host or to the root for local discovery.
Use `--infrastructure FILE` with a root-level rule and an empty `hosts` list for a local-only inventory.
The following example configures a remote host.

```json
{
  "hosts": [
    {
      "name": "BOX",
      "ssh": "box",
      "discovery_keys": {
        "19100": {
          "executable": "/opt/engine/python/bin/python3.12",
          "key_file": "~/.config/engine/monitor.key"
        }
      }
    }
  ]
}
```

Use an absolute, resolved path to the listening executable, often the controller's Python interpreter.
Use an absolute path or a path under the monitoring user's home directory (`~/`) for the key file.
Select a dedicated interpreter and a read-only token where available. The key file stays on the
monitored machine. The collector checks the configured port, executable and connected socket owner
before sending the bearer header. Windows credentialed discovery uses IPv4 loopback. The Linux probe
requires same-user procfs visibility and `ss`. If the port or executable changes, update the rule and
reopen InferDeck. Configured endpoints keep their existing explicit `key_file` setting.
Never put the token itself in the inventory. A shared interpreter path identifies the runtime only.
Use a separate runtime for a protected service. Explicit URLs take precedence over discovery.
Automatic discovery requires one owner per port. Python controllers and authenticated
discovery also require one distinct port per listener process.
IPv4 and IPv6 on the same port count once for the same owner. A Python controller needs
one recognized worker. The recognized worker names are `strata`, `strata-poly`, `strata-nemochonk`,
`polystrata` and `basalt`, with optional `.exe` on Windows. For custom builds or a process
with several ports, configure the intended endpoint explicitly. Check model IDs and host labels
before sharing a capture. A service can return an absolute path as its model ID.

### Listener ownership

On a registered Linux host the sampler uses `ss -Hltnp` to find loopback-accessible
listeners owned by visible `llama-server`, `gufo` (Nix: `.gufo-wrapped`), `ollama`,
`ninfer-serve`, `crucible` and Strata-family processes. A Python listener with a Strata or Basalt
engine child is eligible on both Linux and Windows. The child can change while the port stays up.
The monitor checks the listener list every few seconds. Configured ports keep their own adapter and key. On a successful scan a vanished
listener gives up its live rows. Its completed requests remain in `Past`, identified by port.
The host keeps the last ten retired rows in memory. A new owner starts a fresh slot history.
A returning listener needs a fresh sample even if its PID is unchanged. A failed slot read
leaves the slot positions in place with an unknown busy count and no live rates.
Restarting InferDeck clears the tables. A failed scan leaves the last inventory in place and flags the discovery
failure. `--no-discover` keeps explicitly configured endpoint probes. Linux local
collection also uses procfs, AMDGPU sysfs and the listener list when the host
modules are present. The Windows detail view keeps its existing native collectors.

The local computer needs an OpenSSH client (`ssh` on the PATH; on Windows the built-in one). InferDeck
runs it with `BatchMode=yes` and `StrictHostKeyChecking=yes`, so the host must accept a key or agent
without a prompt and its host key must already be known. The SSH user needs read access to
the relevant kernel counters and any configured API key file. See [Requirements and limits](reference.md#requirements-and-limits)
for remote Python versions and optional tools. A single SSH channel per host carries the sampler on stdin.
The sampler runs in memory, reads each endpoint over remote loopback and returns counters.
The bearer token stays on the host. Hardware samples run every three seconds. The probe polls ordinary endpoints
every second while busy and every three seconds while idle. Disconnects retry after five seconds.

On monitored Linux hosts, the hardware rows also show processes with a readable
DRM render-node file descriptor. This includes standalone CLI benchmarks. `device open`
means a client was observed, and `active` means its GPU engine counter advanced between
samples. The model file is shown with its folder when supplied through a recognized model argument, so two
model sets with equal file names can be told apart.
Throughput and slot data require a separate endpoint measurement. Processes that start
and finish between samples or belong to inaccessible users can be missed. Each such host
has two fixed process rows that show only running processes: a process keeps its row while
it runs; once its PID ends the row reads `—` (the height stays) until a new process needs
it, and `+N more` counts running processes without a row. When the process's own PID listens
on an endpoint port (configured or discovered), the row names that port, e.g. `:18196`;
otherwise, as for an engine behind a separate HTTP process, the field stays empty. While the host sends no
process list (disconnected, readings stale) the rows keep their place, greyed, and read `stale`.

An endpoint that becomes unreachable keeps its slot positions. A failed slot read immediately
clears the phase, occupancy, busy count and rates. A short request can finish between polls and
appear only in the completed table.

Everything under a remote host is measured on that host, which is what `SSH connected` in its title says.
Whether a client on this computer reaches the same API is a separate question: a tunnel, a proxy or a firewall
can sit in between. For that, an endpoint can carry the URL its clients use, for example
`"client_url": "http://127.0.0.1:18194/v1/chat/completions"`. InferDeck then asks that address every five
seconds from this computer for the endpoint's health route (`/health` for `llama.cpp` and `gufo`, `/v1/models`
for `openai`, on the part of the URL before `/v1`), without a key and without a proxy from the environment,
and shows the result in the endpoint's status line, e.g. `LAPTOP → 127.0.0.1:18194   HTTP 200   26 ms` or
`LAPTOP → 127.0.0.1:18194   connection refused`. Any HTTP answer below 500 counts as reached (401 and 403
read `no key sent`); a 5xx, a refused connection, a timeout or a name that does not resolve is shown as it
was observed, without a guess at the cause. The URL stays on this computer; the probe on the host does not
receive it. The check does not send a chat request, so it cannot show whether a client's key or its route
works.

Every host has one grid of readings below its LED digits. Each row has the same columns: the name, the value now,
the last N seconds (24, 16 or 10, by width) or a capacity bar, then details:

```text
                     now  last 16 s
  GPU                97%  ████████████████   SoC 83.8 W   Radeon 8060S
  decode      33.2 tok/s          ·███████
  prefill      0.0 tok/s  ████▆▆▆█
  DRAM          186 GB/s  ▂▂▃▂▃▂▂▂▃▅▆▆▇▇▇▇    77% of 242   write  1.7    5.53 GB/tok (5 s)
  limit              24%  ███████████▅▇▄▃▂   SoC power (sPPT)   GFX 2.89  MCLK 1.00  FCLK 1.86 GHz
  CPU                 4%  ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
  Engine I/O        0.0%                     Host I/O 0.0%
  NVMe read    0.1 MiB/s  ▅▁▁▁▃▁▄ ▁▁▁▁▁▁▁▁         5 IOPS   await  0.60 ms   QD   0.0    53°C
  NVMe write   2.0 MiB/s  ▁         ▁    ▂       314 IOPS   await  0.04 ms
  RAM           55.4 GiB  ███████████████░   / 59.2 GiB   avail 3.8 GiB   min 2.5 GiB 20:26
  GTT           52.7 GiB  ███████████████░   / 56.0 GiB   VRAM 0.2/2.0 GiB
  PID            1044973  gufo
```

- **Graphs.** All graphs show one sample per second in the same columns, so a drop in decode can be read against
  GPU, memory traffic, limit, CPU and I/O stalls of the same seconds. The value column holds the widest value the grid shows
  (`134.0 tok/s`, `12345 tok/s`), so no value moves a graph.
  - The value now is the graph's newest sample.
  - On a Linux host the probe reads CPU and GPU load once per second for this, beside its three-second hardware
    sample.
  - `decode` and `prefill` are the summed live rates of the busy slots. They read `—` when no slot has a reading,
    and while a slot is in that phase without a rate yet: a request that has just begun to decode has emitted too
    few tokens for one. `0.0` means that no slot is in that phase.
  - A slot's LED is drawn from the slot's live rate with every frame; the row shows the newest one-second sample.
    At the start of a decode the LED can therefore show a rate while the row still shows the second before
    (`—`, or `0.0` if that second was still prefill), for up to a second. The dot in the `decode` graph above is
    such a second: the decode had begun and had no rate yet.
  - Known limitation: the live rates are estimates from the slots' token counters, polled and smoothed over the
    last few seconds. At the start of a decode the estimate lags, so a short answer can read well off the
    engine's own rate. Measured on a laptop (PolyStrata, 2026-12-17, 61 requests, the shown value against the
    engine's figure per request): decodes of eight seconds or more within 3 %. Of the shorter ones half were within
    3 %, single answers of 300 tokens up to 33 % off. The request tables show each finished request's own
    figures.
- **Capacity bars.** RAM, GTT and VRAM show the used share as `used / total`; `avail` gives what is left.
  - Available RAM turns yellow below 4 GiB and red below 2 GiB. On a unified-memory host this is also what a
    growing context can still take.
  - `min` gives the lowest available RAM since InferDeck started (or `r`), with the time it was seen.
  - With `"unified_memory": true` the GTT row comes first and the reserved VRAM pool is named beside it; otherwise
    VRAM comes first and GTT beside it.
- **GPU.** The row names the GPU by its identifying part (`RTX 5060 Laptop`, `Radeon 8060S`; AMD GPUs come from
  libdrm's `amdgpu.ids` table when the host has it) and its power in watts. On an APU the reading is the whole SoC's,
  CPU included, and says `SoC`.
  - An NVIDIA GPU also shows the power limit its driver enforces right now, beside the draw:
    `64.5 / 65.8 W   RTX 5060 Laptop`. The limit is not fixed. On an RTX 5060 Laptop it read 75 W while the GPU
    idled and about 66 W while it decoded (see "NVIDIA GPU" below). A draw close to the limit says the GPU runs
    at it.
  - NVML averages the draw over a second and reports the limit of the moment, so the draw can read above the
    limit for a second (`66.9 / 64.5 W`). Both are shown as read.
  - A missing value reads `—` (`64.5 / — W`). A GPU that reports no limit shows the draw alone.
- **PID.** The rows of the GPU processes (two places per Linux host) show the PID and the model file the process
  loaded; a process that names no file shows its name. Without a process the PID row reads `—`; an unused second
  place stays blank. Two model sets can hold files of the same name, so the
  file keeps its folder.
- **Temperatures.** GPU and CPU temperatures are in the retro LED digits beside the slot throughput, which appear
  when space allows. A sensor the host has shown keeps its field (unlit) while the host sends no readings.
- **LED captions.** Each slot LED names its phase and slot (`DECODE`, `#0`), and `~tok/s` only while a rate is
  shown. The port appears in the caption only when a host shows the LEDs of more than one endpoint.
- **Stale hosts.** A host without fresh readings keeps every row in place, values as `—`.

Every endpoint has one status line: engine and port, state, slot occupancy, and the client check of `client_url`
(see above), e.g. `Gufo :18194   ready   1/4 busy   LAPTOP → 127.0.0.1:18194   HTTP 200   12 ms`. The names the
server answers to are added only where no `PID` row shows the model file its process loaded (a Windows host, an
engine whose process names no file). Under it a table with one row per slot:

```text
    slot  phase    context / 262'144             prefix    fresh      req
    #0    decode   █████░░░░░   132'217  50.4%  126'693    5'524     2270
    #1    idle     ░░░░░░░░░░         0   0.0%        0        0        —
```

- **Context.** It is the slot's occupied context against its `n_ctx`. When all slots share one `n_ctx`, it is
  named once, in the header.
- **Unified KV cache.** Every slot reports the whole pool as its `n_ctx`; the slot rows then show tokens only, and
  the shared-pool row compares the tokens all slots hold with the pool size.
- **Live rates.** The slot LEDs show them. A busy slot whose token counters have not moved for 3 s or more says
  for how long (`no observed token progress 15 s`); before that its phase (`assigned`) says enough.
- **IDs.** Each endpoint has its own slot tracker. Slot IDs refer to reusable engine slots; request IDs are scoped
  to that engine.

Below the slots the endpoint lists its last ten finished requests, newest first. The rows stay until newer
requests replace them, and the block keeps its height while it fills; every slot keeps its row and its LED field
(unlit while idle), so lines do not move when a request starts or ends. From about 100 columns the finished
requests form a table:

```text
    result    ended     req      dur  prompt    reuse   fresh  prefill  output  decode    TTFT   journal
           21:16:33  130266    4.6 s 126'462  95.4% M   5'860     2362     231   114.7   2.5 s
```

- **The first column** is empty for a normal end and names any other outcome (`length`, `limit`, `cancel`, …).
  An engine-reported `length` is preserved; a backend can also return it when a reasoning-loop guard fires.
- **Columns.**
  - `dur`: the engine-reported duration; `~` marks a duration observed by polling.
  - `prompt` and `reuse`: the input tokens, and the reused share with the prefill kind (`C` cold, `M` mixed,
    `W` warm, `?` unknown, as in the detail view).
  - `fresh`: the tokens processed anew.
  - `prefill` and `decode`: the rates in tokens per second. A prefill rate for fewer than 512 fresh tokens is in
    brackets: it measures start-up cost, not throughput.
  - `output`: a polled output count is a lower bound until a final count is available (`≥`). A zero observed
    before decode gives no final count.
  - `TTFT`: the time to the first token as the engine reports it. Client latency is a separate measurement.
- **The header** names where the rows come from (`log`, `metrics`, `poll`, `journal`, `strata`). Request numbers
  are plain digits; token counts keep their thousands separators.
- **Another process on the port.** When another process takes over the endpoint's port (the engine restarted, or
  another engine answers there) one grey line marks the place, e.g.
  `── 17:11:24 Gufo restarted, rows below are from before ──`. It takes one of the table's rows, and the probe
  must see the port's owning process for it.
- **Narrower terminals** get the same values under the same names, one or two lines per request, with the sources
  once above them (`recent requests   journal`). Reported repeat coverage is added when available.

Only a window too short for everything drops the least important rows, active slots and endpoint status last.

### Memory traffic and limit

Two rows stand under `decode` and `prefill`, on the same seconds. They show what the token rate is running
against: how much memory the host moves, and whether a power or temperature limit holds the chip. The frame
above is a request at the change from prefill to decode. While the prompt was read, the host read about 60 GB/s
and the slow power limit held the SoC the whole time (`limit` at 100 %). In the decode it reads three times as
much (186 GB/s, 77 % of the ceiling) for 33 tok/s, and the limit holds for a quarter of the second.

Only an AMD APU on a Linux host has these rows. InferDeck shows on each platform the readings that say most
there; the same rows on every host are not a goal. Why an NVIDIA host has neither row is below.

**AMD APU on a Linux host: `DRAM` and `limit`.** The probe reads amdgpu's `gpu_metrics` table (format 3.0, as a
Radeon 8060S reports it) without root.

- **`DRAM`** is the read bandwidth of the whole SoC's memory in GB/s. CPU and GPU share that memory, so both are
  in it. The firmware reports a one-second average.
  - Beside it: the share of the host's ceiling, the write bandwidth in GB/s, and `GB/tok` (below).
  - The ceiling is the host's measured memory bandwidth, set as `"dram_ceiling": 242` (GB/s) on the host in
    `infrastructure.json`. It is the graph's full height. Without it the row reads `peak N`, the highest value
    seen since InferDeck started, and the graph is scaled to that.
- **`limit`** is the share of each second in which the firmware held the SoC at a limit. Beside it stand the limit
  with the largest share and the clocks, in GHz: `GFX 2.88  MCLK 1.00  FCLK 1.69 GHz`.
  - `GFX` is the GPU's clock. `MCLK` is the memory clock (the table's `average_uclk_frequency`, the value the
    driver marks as current in `pp_dpm_mclk`), `FCLK` the fabric clock (`average_fclk_frequency`). All three come
    from the same table and are the reading of now, like the SoC's power; the share and the limit's name are the
    last second's.
  - `MCLK` says whether the memory runs at its highest level. On the reference host it read 1000 MHz, the highest
    of the three levels the driver lists (400, 800, 1000), in all 597 readings of one minute under inference load
    (2026-12-18, ten readings per second).
  - `FCLK` moved between 1645 and 1910 MHz in the same minute (median 1685) and did not reach the highest listed
    level, 2000 MHz. Whether it limits the memory bandwidth is not established.
  - A host whose table does not report the two shows `GFX` alone. Once reported, they keep their place and a
    missing value reads `—`.
  - `SoC power (SPL)`, `(sPPT)` and `(fPPT)` are the package power limits: sustained, slow average and fast
    average. `CPU`, `GPU` and `SoC temperature` and `PROCHOT` are the thermal ones. Without a limit the row
    reads `0%` and `no limit`.
  - A power limit at 100 % is the normal state of an APU under a long load, not a fault. Whether it costs token
    rate is what the rows above it show.
  - The SoC's power of the same second is in the `GPU` row.

**Unknown stays unknown.** The firmware's bandwidth value is 16 bit wide in MB/s, so it starts again from zero
every 65.5 GB/s. Inference passes that point two or three times. The probe therefore reads the table ten times
per second and follows the value from a known zero point: a second in which the GPU idled (2 % or less), when the
CPU alone moves less than 65.5 GB/s.

- Until the first such second after InferDeck started, `DRAM` reads `—` and
  `unknown: needs 1 s of GPU idle as zero point`.
- When a reading comes more than 0.25 s late, the passes in between were not seen. `DRAM` then reads `—` and
  `unknown: no reading for 0.42 s, needs 1 s of GPU idle` until the GPU idles again. The time is how long the host
  went without a reading when the chain broke; it tells a short stall of the probe from a long one. A reading that
  failed instead reads `unknown: a reading failed, needs 1 s of GPU idle`.
- Under a load without pauses this can last minutes. The value is never estimated, and the row keeps its place.
  - The GPU's activity is itself a filtered value (time constant one second). After a request ends it takes
    about 3.7 s to fall to 2 %, so the zero point comes about 4.7 s after the end of a request (median of 31
    request ends on the reference host, 4.6 to 4.8 s). Requests that follow each other without such a pause give
    none.
- `limit` does not depend on this: its counters only add up, so a late reading costs them nothing.

**Keeping the outages (optional).** How often the reading is lost, by how much, and how long it stays away is what
decides whether more can be done about it. A host key in `infrastructure.json` keeps that in a file:

```json
"dram_log": "dram-outages.jsonl"
```

- A relative path is taken beside `infrastructure.json`. Its folder must exist, or InferDeck does not start.
- InferDeck appends two lines per outage and none in between: one when the bandwidth is lost after it had been
  known, one when it is known again.

  ```json
  {"event": "lost", "host": "GPUBOX", "at": "2026-12-18T19:53:22+01:00", "why": "late reading", "gap_s": 0.42, "last_read_gbs": 151.2, "last_read_age_s": 1.0, "gpu_util": 98}
  {"event": "resumed", "host": "GPUBOX", "at": "2026-12-18T19:58:34+01:00", "lost_at": "2026-12-18T19:53:22+01:00", "after_s": 312.2}
  ```

  - `why` is `late reading` (with `gap_s`, the time without a reading), `failed reading`, `readings do not fit` or
    `no reading`.
  - `last_read_gbs` is the last known read bandwidth in GB/s and `last_read_age_s` its age.
  - `gpu_util` is the GPU's load in the second the outage was reported.
  - `after_s` is the time until the bandwidth was known again.
- When the probe ends before that (the SSH connection, or InferDeck itself), the second line reads
  `"event": "ended"` and says how. A bandwidth that is unknown from the start is no outage and writes nothing.
- Every value is one the overview already has; nothing is read for the log. The probe reports once per second and
  the times are those of the computer InferDeck runs on, so they are exact to about a second.
- The file is written on the computer InferDeck runs on, never on the host. Without the key InferDeck writes
  nothing, as before. The two example lines above are made up.

**NVIDIA GPU (NVML): neither row.** NVML reports no memory bandwidth without elevated rights, and InferDeck asks
for none. The readings NVML does give were tried as two rows under inference load (RTX 5060 Laptop, driver
617.71, 2026-12-17: 460 seconds, nine requests, NVML read five times per second beside it). They said too little
to stand beside `decode` and `prefill`:

- **Memory utilisation** is the share of time in which the GPU's own memory was read or written. It is not a
  bandwidth, and it says nothing about system RAM, where an engine may keep part of the model.
  - Only decode stood out: median 48 % during decode, 22 % during prefill at 98 % GPU load, and 23 % while the
    GPU idled at 0 % load.
  - The overview took one reading per second. Two instances showed different values for the same seconds:
    median 4 points apart, at most 35.
- **Time at a limit** has two sources in NVML, and they contradicted each other:

  | NVML source | idle | prefill | decode |
  | --- | ---: | ---: | ---: |
  | counters of time at the software power cap and the software thermal limit (field values 74 and 269), seconds per second | 1.00 | 0.12 | 0.01 |
  | throttle reasons naming the software power cap, share of readings | 0 % | 88 % | 91 % |

  - The counters ran while the GPU idled and nearly stood under load. The reasons said the opposite.
  - The power draw fits the reasons. A second run the same day (749 seconds, nine requests) read the enforced
    power limit with every reading. It was 75.0 W in every idle reading. During decode it was never 75 W: it
    moved around a median of 65.8 W (5th to 95th percentile 62.9 to 68.7 W), and the draw was a median 1.2 W
    below it. During prefill it mostly stood at 75.0 W, with the draw 0.6 W below.
  - So the GPU did run at a power limit under load, as the reasons say, and that limit moves. What the counters
    count is open, and so is what moves the limit. InferDeck therefore shows no limit share for an NVIDIA GPU.
    It shows the enforced limit itself, beside the draw in the `GPU` row.

What stays: every NVML sample still holds the memory utilisation. It comes with the call that returns the GPU
load, so it costs no call. The throttle reasons are read once per second as before and appear in the detail view
(`clocks limited: power cap`). The enforced power limit comes from that same sample (0.7.0 already read it for
the detail view), so showing it in the overview costs no call either.

**Reading `GB/tok`.** The figure is the memory the host read over the last five seconds, divided by the tokens
all decoding requests emitted in them. `(5 s)` beside it says so.

```text
  DRAM          153 GB/s  ▄▅▅▆▆▆▆▆▆▆▆▆▆▅▅▆    63% of 242   write  5.1    1.25 GB/tok (5 s, 2 decoding)
  DRAM           86 GB/s  ▁▁▁▁▂▃▅▆▆▆▆▆▆▆▄▃    36% of 242   write 24.6       — GB/tok (prefill)
```

- The values in the `now` column are the last second's, so `DRAM` divided by `decode` gives another number than
  `GB/tok`. One frame showed 152 GB/s and 132.6 tok/s beside `1.24 GB/tok`: the four seconds before had decoded
  more slowly (115 to 127 tok/s). Over the whole of those two requests the engine's own rate gave 1.23.
- The bandwidth is the host's. Everything that reads memory is in it, not only the engine: read the figure as an
  upper bound for inference.
- With one request decoding it reads `1.66 GB/tok (5 s)`. The figure depends on the model: the one in the frame at
  the top reads 5.53 GB per token.
- With several it names them: `1.25 GB/tok (5 s, 2 decoding)`. The figure is then per token of all of them together.
  It is lower than one request's, because the requests share each pass over the weights. It is not one request's
  cost and not comparable with the single-request figure.
- It is given only while nothing but decode ran for the whole five seconds. Otherwise it reads `— GB/tok` with
  the reason:
  - `(prefill)`: a request read its prompt in that time, and its memory traffic would be counted as decode's.
  - `(other request)`: a slot was busy in a phase InferDeck could not tell.
  - `(other GPU work)`: a second GPU process was working.
  - `(bandwidth unknown)`: see above.
  - No reason: nothing decodes, or a decode is in its first five seconds.

**Cost and check** (reference host, Radeon 8060S APU, 2026-12-17).

- The ten readings per second are the probe's largest cost. Almost all of it is kernel time spent waiting for the
  firmware's answer, and the firmware answers more slowly while the chip idles.
  - While the host idled, the probe used 2.9 % of one core (the 0.7.0 probe: 0.7 %), and the SoC drew about
    0.5 W more (5.2 W without the probe, 5.7 W with it; 100 samples).
  - During decode it used 2.1 % of one core.
- Token rates with and without the probe, in alternating order: decode 100.01 against 100.12 tok/s (16 requests of
  400 tokens, all eight pairs between −0.04 and −0.22 %); prefill of 3,800 fresh tokens 3,364 against 3,395 tok/s
  (8 requests, pairs between −1.7 and +1.3 %).
- Checked against an independent ten-per-second recording over 15 minutes of inference load: the row had a value
  in 900 of 902 seconds, none was off by a wrap (largest difference 6.6 GB/s), and no reading came late.
- `GB/tok` matched the same bytes divided by the engine's own token counter: median ratio 0.994 over 161 seconds.
- The rule that the CPU alone stays below one wrap was measured on this host: a copy test reached 60.7 GB/s.

Nothing is recorded: the values exist only while InferDeck runs. The one exception is the optional file of
outages above.

The rows appear once a host has reported the reading and then keep their place. A stale or reconnecting host
shows them with `—` and `no reading`. A host without this reading (an NVIDIA GPU, another GPU, an older APU)
shows neither row.

**Not shown.**

- **Energy per token (`J/tok`): a later extension.** Both inputs are on the screen, the SoC's power and the token
  rate, but their quotient in one frame is that second's only: one frame read 95.1 W and 33.9 tok/s (2.8 J/tok),
  and within one minute of the same load the power moved between 83 and 136 W. A figure for the screen needs the
  rules `GB/tok` has: only seconds in which nothing but decode ran, a stated window, and the number of decoding
  requests. The power is the SoC's as its firmware reports it, not the computer's at the wall.
- **Fan speed: deferred.** The reference host exposes none to an unprivileged reader (no hwmon device with a fan
  input, no ACPI fan device).

### Linux engine identity

The Gufo x86-64 bundle can appear under the name of its dynamic loader. Discovery checks the
executable mapping against the packaged Gufo file, including the device and inode. If that
evidence is unavailable, the loader alone does not identify an engine. A GPU process with a
recognised model argument or engine name and no associated endpoint shows “GPU · no endpoint match”.
The same rule applies after a restart. Completed rows from retired discoveries remain in Past
for the current session. Explicitly configured endpoints can still show offline.

### Storage on Linux hosts

The probe reads a Linux host's disks once per second. Three graph rows of the grid show them, right under
`CPU`: the I/O stall (`Engine I/O` above), then `NVMe read` and `NVMe write` (the example above).

- **Disk counters.** Throughput, IOPS, the mean time per completed operation (`await`) and the mean queue depth
  come from `/proc/diskstats`, summed over the whole physical disks (no partitions, LVM, loop or zram devices).
  - Each value is computed over the interval actually measured.
  - `await` reads `—` in a second without a completed operation.
  - `QD`, the queue depth, is the kernel's weighted I/O time divided by the interval: a mean over the second, not a
    snapshot.
  - The read and write graphs share one scale: the window's peak of both, at least 10 MiB/s.
- **I/O stall.** `Gufo I/O` and `Host I/O` are PSI `full` shares: the time in which all non-idle tasks of the
  group waited for I/O. The graph's scale is the window's peak, at least 10 %.
  - The first configured primary with an identified engine takes precedence. With automatic discovery,
    the probe requires one identifiable engine owner and excludes embedding-only llama-server processes.
    The passive gateway view uses its primary. When the owner changes, the stall graph starts afresh.
    With a readable cgroup, the graph shows its share (named after the engine, `Gufo I/O`, or `Engine I/O` where the name does not fit the column) and the whole machine's
    beside it (`Host I/O`). Without such a cgroup the row is `Host I/O`.
  - A high queue alone is no proof that inference was blocked; the stall share says whether the engine waited.
- **Temperature.** The NVMe Composite sensor is read only every ten seconds, because reading it sends the drive a
  command. The probe also reads the root file system's usage then; the overview does not show it.

Everything is read from `/proc` and sysfs without root. The rows appear once a host has reported storage. A stale or
reconnecting host keeps them greyed with `—`, and hosts without the probe (Windows) show none.

On the reference host the one-second sample (CPU, GPU load and storage) cost 0.47 ms of CPU, about 0.05 % of one core
(600 samples, 2026-12-14). Nothing is recorded: the values exist only while InferDeck runs.

A host's `led_ports` (a list of port numbers, optional) chooses which endpoints get the large slot LEDs and in which
order, for example `"led_ports": [18196, 18194]`. Embedding services and CPU helpers always use one status line,
even if their ports are listed. Their slots do not occupy the LED grid. Without a port list,
all other eligible slots get LEDs. The port list does not filter the status lines below.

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

- Each active inference endpoint lists its last ten finished requests. A short window first shrinks histories together to three rows. Two rows per table can preserve the last complete LED group in a tight multi-host view. Smaller windows drop whole LED groups. A shared alias prefix can appear as `…` so the distinguishing suffix stays visible.
  Rows do not expire. A discovered local server that stops keeps its block, marked "stopped HH:MM", with the
  requests it finished, until a new server on the same port takes them over; the last three stopped servers are kept.
- A Strata server (its /metrics is JSON) fills the history from its own request list: exact prompt, reused and output
  tokens, prefill and decode rates (source "strata"). Its "live" block gives the LED its phase and rate; Strata
  reports a prefill rate only after the first prompt block (32K tokens by default).
- Strata can serve a request outside its slots (`live.outside_slots`). `/slots` then reads idle. Every Strata block therefore has a fixed row `outside slots`: `—` while nothing runs there, otherwise state and phase, prompt (and reused) tokens, output against the limit and the live decode rate, or `reading` with the prompt read so far and the prefill rate. The rate also feeds the host's decode/prefill trend. The slot LEDs stay idle, because the slots are.
- When Strata's live block lists its slots (`live.slots`, with state, generated tokens and tok_s per slot), each busy slot takes its phase and decode rate from there, so every slot LED shows a rate with several requests in parallel. That per-slot tok_s is the mean since the request started (generated / elapsed), shown as an estimate (`~`). A reading slot gets the live prefill rate only while it is the only one reading.
- A remote endpoint with a busy slot is polled every second, an idle one every three seconds.

## Discovered servers in the overview

- A server with `--embedding` gets one line at the end of its host block, after `Past` when present, e.g. `Embeddings   llama.cpp   ready   0/2 busy   qwen3-embedding`,
  and once a request has run, its last one (time, duration, tokens). The line stays one line while requests run.
- A stopped server or one without `/slots` is its status line alone.
- Running test servers found by discovery get LEDs after the configured `led_ports` (not embedding or image
  servers) and a full block; once they end, block and LEDs go.
- So the height changes when an engine really starts or stops (or a profile is switched), never with prefill,
  decode or idle.

## Hybrid operation (optional)

This mode requires a Linux host running a Swift/Glimmer gateway, a Gufo primary and a
llama.cpp specialist. An ordinary OpenAI-compatible endpoint does not provide this telemetry.
Start with [infrastructure.hybrid.example.json](../infrastructure.hybrid.example.json).
Copy it to `infrastructure.json` or add its host to your inventory. Set `ssh` to your SSH alias
and use three distinct listening ports on the remote machine. In the example the gateway
listens on 8080, Swift on 8081 and Glimmer on 8082.

A hybrid host is passive. Its configured endpoints, client reach checks and automatic HTTP discovery
are disabled, including during an outage. The companion probe reads local files on that host.
Use the following command to also leave out this computer and every non-hybrid host.

```
python inferdeck.py --hybrid-only --once --collect 6 --width 120 --height 32
```

Omit `--once` for the live display. On Windows, `inferdeck-hybrid.cmd` starts the same view.
Use `--infrastructure FILE` to select an inventory. The default is the ignored `infrastructure.json`
beside the script. In the combined overview other hosts keep their ordinary polling behavior.
A combined start with `--no-server-log` suppresses hybrid logs as well. `--hybrid-only` requires
a hybrid host and log access enabled. It cannot be combined with `--local`, `--demo` or
`--no-server-log`. A missing file never enables HTTP as a fallback.

**Upgrading from a development build.** Keep the three port numbers. The previous delegation
table estimated phases between API polls. Job history now follows timestamps in the gateway
log. Physical slot occupancy and instantaneous token rates are unavailable in this mode.

### Files on the gateway host

The SSH user needs to see both listener owners in `ss -Hltnp` and be able to read the gateway
process's working directory through `/proc`. Paths below are relative to that directory.

| File | Evidence |
| --- | --- |
| `gateway.json` | `port`, `swift` and `glimmer` must match the inventory. `slots` must match the number of capacities. |
| `results/swift/ready.json` | `caps` lists context capacities in slot order. |
| `results/gateway.jsonl` | A `listening` event starts a run. Each job starts with `queued`, an integer `id` and `kind` of `swift` or `glimmer`. The clock is `ms` since the Unix epoch. |
| `results/swift/server.log` | Gufo `[http]` completion records for generation requests. |
| `results/glimmer-ID.log` | llama.cpp task and timing lines for the specialist job with that ID. |
| `results/node.jsonl` | Optional host samples for historical memory readings. The probe reads up to 16 MiB on attach. |

The first three files identify the run. Missing owner information, mismatched ports or unreadable
logs can leave the panel without a live run. A missing engine timing remains unknown. The host's
current memory counters can still be available.

### What the panel measures

- The probe resolves the configured gateway listener via `ss` and `/proc/PID/cwd`. Its
  `gateway.json` must specify the three configured ports. The configured Swift capacities come
  from `results/swift/ready.json`. They do not promise that both contexts can be filled at once.
  `Admitted` lists gateway jobs. Gufo's completion log does not identify the physical slot,
  its current fill or its live token rate. No job is assigned a slot by order.
- Queue order follows `queued`, `selected` and `rejected`. While pending the elapsed time is
  measured from the gateway's queued event on its own clock. Once selected, wait is the
  recorded `queuedMs`, including time behind a specialist. A queued cancellation has no
  selection or end record. Its wait to rejection is marked `~` and HTTP status stays unknown.
  Requests rejected before `queued`, including some queue limits, cannot be counted here.
- The current Swift freezer state comes from cgroup v2. Historical freeze is `frozen` to
  `thawed`. Resume ends at `recovered` after the gateway's reserve and idle checks.
  Loading runs from `spawn` to `ready`. Forwarding runs from `glimmer` to `unloading`.
  The specialist log marks task launch and decode progress. Its final prompt and generation
  timings are separate from forwarding. The gateway confirms complete process exit and port
  release with `reaped`. Unload duration ends there. A disappearing listener alone proves neither.
- The last load and last failed specialist are independent. The failure line names the last
  observed admission or execution stage and the logged reason. Only a recorded `shortfall`
  supports a RAM or GTT deficit against the run's actual limits. A 499 client disconnect
  remains a failed job even when cleanup succeeds.
- Current available memory, free swap, swap pages moved and memory PSI come from
  `/proc/meminfo`, `/proc/vmstat` and `/proc/pressure/memory`. Changes cover up to about
  ten seconds. The panel gives the measured interval. PSI some/full are percentages of
  elapsed time with some/all non-idle tasks stalled. Swap transfers use the host page size.
  Historical minima and changes use the samples inside the job's queue-to-end window in
  `results/node.jsonl`. It can rotate. Without a sample, gateway RAM readings at freeze,
  readiness and recovery may still be available. These readings describe the host.
  RAM and GTT can overlap on unified memory.

### History and attribution

Press **h** for jobs or **e** for Gufo completions. Press the same key again to return.
Use **[** for older pages and **]** for newer ones. **p** pauses the display and **q** quits.

Each job is keyed by the gateway's listening timestamp and its numeric job ID. On connection
the probe replays complete lines, then reads appended records every second. Short phases
can finish between screen updates. Their timestamps still reach the history. Stale or lost
observations clear the live state after three seconds or immediately on disconnect. A job may finish after a listener disappears.
The probe drains the old logs once more on replacement and merges replayed records.

- The panel keeps the latest 256 jobs and up to eight recent specialist jobs. To include an
  earlier run after restarting InferDeck, set `hybrid_history` on the host to one absolute
  run directory containing `gateway.json` and `results/`. Only finished jobs are imported.
  A star identifies earlier jobs in the overview. No automatic scan of other runs occurs.
- A Glimmer result comes from its job-specific `results/glimmer-ID.log`. Swift results
  come from the last 32 MiB of `results/swift/server.log` on attach. The log gives UTC
  seconds and elapsed milliseconds. Only a unique match in both directions is attached,
  allowing 100 ms around the recorded end second and between engine and forwarding duration.
  This remains an inference, marked `~`. Ambiguous Gufo results stay separate in **e**.
- `live`, `restore RAM` and `restore SSD` follow the engine's explicit `cache_reuse` value
  with positive cached tokens. `full prefill` requires `none`, zero cached tokens and
  prefill equal to the full input. A cache hit alone cannot establish live reuse.
  The next two Swift jobs after recovery can belong to different clients. Even a full
  prefill does not prove that a previous prefix was lost. Gufo queue and TTFT are engine
  measurements, separate from gateway wait and total latency.

## Engine profiles (optional)

Endpoints that replace each other on one host (one engine is stopped before the other starts) can share a
`group`. Each may name its `profiles`, a map from a profile name to the systemd user unit that runs it, e.g.
`"profiles": {"bulk": "strata-bulk.service"}`. The SSH probe reads each unit's state with
`systemctl --user is-active`. If a script switches between the profiles, two optional host keys describe it:
`profile_lock`, a lock file the switcher holds with `flock` while it switches (looked up in `/proc/locks`, never
taken), and `profile_log`, a log with `YYYY-MM-DD HH:MM:SS switch <profile>` lines. A target
requires a new entry since the previous scan, at most 15 seconds old on the host. It remains
valid only for that lock owner and applies to the group listing that profile. An already
held lock at startup gives no target. A missing log reading cannot make the last entry new.
Without systemd, units or a switcher the group is shown as configured.

- The chosen profile (its unit runs) is shown with its slots and LEDs, labelled `engine :port`, beside the engine's
  observed state. Engine and model file say what runs; the profile's own name is not repeated. Chosen but
  unreachable reads e.g. `Gufo :18194   API unreachable`.
- Profiles at rest are not shown: no line, no LEDs, no slot rows. Only a profile whose unit is in another state
  than inactive (e.g. `failed`) is named under the chosen one, `profile  Bulk :18300 (bulk failed)`.
- During a switch the endpoint shown before keeps its place, slots and LEDs and reads `switching to <target>`.
  Afterwards the chosen one takes the place; the LED area then follows its slot count. A profile switch is a
  configuration change, so this is the one case where the height follows the engine.
- An engine that answers is shown even when no configured unit runs, so a server started by hand is not hidden.
- No profile chosen (every unit read, none runs, no member answers, no switch under way): the group is not
  shown. Only when a unit failed does it get one line, `Inference  no profile running   Inference :18194 (coder
  failed)`. A host that then shows no endpoint at all reads `No inference endpoint observed`.
