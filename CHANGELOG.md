# Changelog

## 0.9.0 — 2026-12-31

### Monitoring

- Follow Crucible requests on Linux. Compare busy requests with observed decoders,
  separate restored prefix tokens from fresh prefill and see how the shared KV pool
  grows, shrinks and evicts pages. Expired or conflicting pool readings are withheld.
- Recognise packaged Gufo on Linux, including builds launched through their bundled
  loader. Track each slot independently. A tilde marks estimated context use and
  a lower bound marks output observed before the last poll.
- Discover Strata-family controllers and workers on Linux and Windows. Bind optional
  credentials to the configured host, port and verified process. Report draft,
  reuse and cache counters when the engine supplies them.

### Reliability and presentation

- Recheck listener ownership across engine changes and reconnects. Reject replies
  from replaced processes. Keep engine I/O separate from host pressure and
  clear the plot when its source changes.
- Retire decoder counts at request boundaries. Preserve original completion times
  when available and distinguish missing measurements from idle slots.
- Keep LED groups intact in small windows and distinguish aliases with long shared
  prefixes. Show up to three past results per host, retain ten in memory and place
  embeddings last. The overview now shows the existing `r` reset shortcut.

### Upgrading from 0.8.0

- Ports 8080 and 11434 remain defaults. Ports 8193 and 8194 now require process
  discovery or [explicit URLs](README.md#choose-a-server).
- Existing configurations still work. See [Linux monitoring over SSH](docs/host-overview.md#amd-strix-halo-over-ssh)
  for AMD Strix Halo counters, optional logs and DRAM calibration.

## 0.8.0 — 2026-12-20

Added

- [Passive hybrid monitoring](docs/host-overview.md#hybrid-operation-optional) for compatible
  Swift/Glimmer gateways. Follow queue waits, specialist loads, inference, process exit,
  Swift freeze and recovery, rejected jobs, available RAM, swap and pressure. Press `h` for
  gateway jobs and `e` for Gufo completions. `--hybrid-only` disables API traffic throughout
  the monitor. Windows users can also run `inferdeck-hybrid.cmd`.
- The gateway history distinguishes live prefix reuse, restores from RAM or SSD and fresh
  prefill when the engine records the evidence. An optional `hybrid_history` directory
  supplies results from an earlier run.
- Linux hosts retain recent completions from retired listeners. Gufo journal records arrive
  independently of slot polling and replayed records are deduplicated.
- On supported AMD APUs, the Linux host overview shows memory bandwidth, bytes read per
  token, clock speeds and the share of time spent at a power or thermal limit. The optional
  `dram_log` records gaps and recoveries on the computer running InferDeck.
- The NVIDIA power reading includes the enforced limit when NVML reports it.
- Windows recognises Basalt behind a Python listener and can show PolyStrata host memory
  notices. Repeated notices share one informational event.

Changed

- The host grid aligns bandwidth, limits, GPU activity and token rates on a common time
  axis. Missing rates and gaps in sensor data are marked as unknown.
- A `hybrid` inventory entry uses the gateway and engine logs. Existing development
  inventories can keep their three ports. Configured endpoints and client checks on that
  host stay disabled. The passive view separates slot capacities from admitted jobs.
- The distribution omits the old demonstration video. The README uses the built-in demo.

Fixed

- A profile switch requires a new event while the switcher holds its lock. An old event
  cannot trigger a change in another profile group.
- Failed slot reads clear busy counts and rates. The first valid sample after a task
  number reset survives. A Gufo journal follower can reattach after a listener returns.
- Explicit Linux URLs stay visible with discovery disabled or unavailable. A matching
  discovered listener and a direct URL share a collector. Direct URLs retain proxy paths.
- Direct server URLs and the capture utility reject unsupported schemes before connecting.
  An unrelated web page or HTTP 404 alone no longer identifies a llama.cpp server.
- Linux probes honour `--no-ollama`, `--no-gpu`, `--no-cpu-sensors` and `--no-server-log`.
  Missing or inaccessible Podman no longer interrupts Gufo API samples.
- The detail header keeps its keyboard hints at 80 columns.

See [Known limitations](docs/reference.md#known-limitations) for the remaining display,
discovery and attribution limits.

## 0.7.0 — 2026-12-14

Added

- Client check: an endpoint can carry `client_url`, the address its clients use. InferDeck checks it every five
  seconds from the computer it runs on (health route, no key, no inference request). The endpoint's status line
  shows the result, e.g. `LAPTOP → 127.0.0.1:18194   HTTP 200   26 ms`, or what failed (`connection refused`).
  Before, a remote endpoint could read `ready` while a client here could not reach it (a missing SSH tunnel).
- Linux hosts: storage, sampled once per second by the probe from `/proc` and sysfs, without root.
  - An I/O stall graph: the share of each second in which the engine's cgroup was stalled on I/O (PSI `full`),
    named after the engine (`Gufo I/O`), with the host's share beside it (`Host I/O`).
  - `NVMe read` and `NVMe write` graphs on one scale, with IOPS, `await` per operation, the mean queue depth
    (`QD`) and the NVMe temperature beside them.
- The overview's title shows the version. Between releases it ends in `-dev`.

Changed

- Host overview, one grid per host: name, value now, the last 10 to 24 seconds or a capacity bar, details.
  - GPU, CPU, decode, prefill, I/O stall and disk throughput are graphs in the same columns, one sample per second,
    so a decode drop can be read against the others. On Linux the probe reads CPU and GPU load once per second
    for this (about 0.47 ms of CPU per second on the reference host).
  - RAM, GTT and VRAM read `used / total`, `avail`, and for RAM `min` with the time it was seen.
  - GPU names keep their identifying part (`RTX 5060 Laptop`, `Radeon 8060S`); power is in watts, on an APU as
    `SoC`.
  - GPU process rows read `PID` and the model file with its folder (two model sets can hold files of the same
    name); the process name only when it names no file. An unused second place stays blank.
  - Temperatures are only in the LED digits. Slot LEDs read `#0` and `~tok/s` only with a rate; the port only when
    a host shows the LEDs of more than one endpoint.
- Endpoints: one status line with engine and port (`Gufo :18194`), state, slot occupancy (`1/4 busy`) and the
  client check. The configured name is not repeated; served names appear only where no `PID` row names the model
  file.
  - Slots form a table, one row per slot (`context / 262'144`, `prefix`, `fresh`, `req`); the detail rows and the
    `Last server` line are gone, live rates are in the LEDs. `no observed token progress` appears from 3 s on.
  - The recent table reads `result ended req dur prompt reuse fresh prefill output decode TTFT` and names its
    source once in the header (`journal`). The first column names only outcomes other than a normal end; request
    numbers are plain digits. Narrower terminals show the same names, one or two lines per request.
  - Embedding servers and servers without `/slots` (stopped, or no slot API) take one line, e.g.
    `Embeddings   llama.cpp   ready   0/2 busy   qwen3-embedding`.
- Text: the clock at the right end of the title row; host titles read `GPUBOX  Linux` and `SSH connected`; fields
  three spaces apart, a qualifier after a comma (`ready, metrics unavailable`); missing readings and unlit LED
  segments are fainter.
- Windows: `inferdeck.cmd` titles the window `InferDeck` instead of the shortcut's name and the command line.

Fixed

- Host overview: nothing old, and nothing from another server, reads as current.
  - `decode` and `prefill` read `—` instead of `0.0 tok/s` when no slot has a reading.
  - The recent table marks where another process took over the port: `── 17:11:24 Gufo restarted, rows below are
    from before ──`, or `another server answers here, rows below are from Gufo`. The line takes one of the
    table's rows.
  - GPU process rows of a host that sends no process list (disconnected, stale) are greyed and read `stale`.
  - An endpoint keeps its block, as `stale`, while the profile switcher's state is unknown.
- Host overview: rows keep their place. A host without fresh readings keeps its temperature fields (before, the
  slot LEDs reflowed) and its GTT/VRAM row; an LED field keeps its width when its caption changes; no value moves
  its graph (`134.0 tok/s` had moved the decode graph one column).
- Windows: the line under `No inference endpoint observed` says that servers on other ports are found by their
  process.
- A request PolyStrata reports as cancelled (`finish: cancel`) reads `cancel` in the recent table instead of the
  catch-all `ended`.

Documentation

- README: a new recording of 0.7.0 watching both machines, 256 seconds in real time. The 0.6.1 recording stays in
  `evidence/video`.
- `docs/host-overview.md` describes the grid, the status line and the tables, with a new frame
  (`evidence/frames/inferdeck-0.7.0-linux-four-requests-120x30.svg`). `probes/overview_frames.py` feeds the
  probe's one-second readings, so the frame's graphs fill.


## 0.6.1 — 2026-12-13

Documentation

- A 100-second recording of InferDeck watching two machines, at the top of the README
  (`evidence/video/inferdeck-live-demo.mp4`).
- The README is an entry page: what InferDeck is, a recording of it at work, the setup and a short engine
  table. The manual moved unchanged to `docs/` (host overview, screen, engines, reference).
- `AGENTS.md` tells an AI agent how to set InferDeck up for a user, how to check the result with one text
  frame and what it must leave alone. The README offers this as the first way to install.
- `bench/overhead.py` builds its prompt text from the README and `docs/`, so the prompt keeps its length.

## 0.6.0 — 2026-12-10

Added

- Linux: `python3 inferdeck.py` opens the host overview for this computer without an inventory and without
  SSH. The probe that serves SSH hosts is started locally, so Gufo with its request journal, llama.cpp,
  Ollama and NInfer listeners and the AMD GPU readings appear as they do for a remote host. With an
  `infrastructure.json` this computer is listed once, first; `--local` leaves the SSH hosts out. Quitting
  ends the local probe and its journal followers.

Documentation

- README: a frame of the Linux overview at the top with the Linux start below it; where each engine is found
  and what each endpoint reports, Windows local view beside Linux over SSH.
- DESIGN.md "Cost": what 0.5.0 uses on a laptop and on a monitored host, and that time to first token and
  decode rate did not change (`bench/overhead.py`, `evidence/bench/0.5.0-overhead.json`).

## 0.5.0 — 2026-12-08

Added

- Host overview: this computer and Linux hosts reached over SSH, side by side. A read-only probe
  (`host_probe.py`) is streamed over one SSH channel per host and runs in memory there; nothing is installed
  on the host. Configured by a local `infrastructure.json` (ignored by Git); see
  `infrastructure.example.json` and "Two hosts in four steps" in the README.
- Per host: CPU, RAM with its low mark, AMDGPU load, temperature, power, VRAM and GTT (unified memory first on
  APUs), a 16-second trend of GPU load and slot rates, and running GPU processes with their model argument
  and, when their own PID listens on it, the endpoint port.
- Endpoints on the host are found by their listeners (`llama-server`, Gufo, Ollama, NInfer) or configured
  by port, with an optional bearer token file that stays on the host.
- Gufo: slots and the container's request journal (`src journal`): exact input, cached, new and output tokens,
  server time, first-token time, prefill and decode rates, cancellations.
- Embedding servers (`llama-server --embedding`): compact slot rows and one `embed` row per input with tokens
  and latency, from the server log or the service journal. Gufo image servers: finished images from the journal.
- Strata: requests outside its slots get a fixed row; per-slot phase and rate from `live.slots`, so parallel
  prefill and decode are visible slot by slot.
- Engine profiles (optional): endpoints that replace each other share a place; the chosen one comes from
  systemd user units, a switch in progress from a switcher's lock file and log when configured.
- Options `--infrastructure [FILE]` and `--local`.

Changed

- The IPv6 listener table is read at the right offset, so servers listening only on IPv6 are found.

For existing users

- Nothing changes without an `infrastructure.json`: a plain start opens the local view as before, and all
  earlier options keep their meaning. With the file beside the script a plain start opens the overview;
  `--local` keeps to this computer.
- Measured and estimated values stay apart: journal and log rows are the engine's own numbers; LED and
  slot rates marked `~` are estimates from polling.

## 0.4.1 — 2026-12-01

Request state across readings, current errors.

## 0.4.0 — 2026-12-01

Engines, temperatures, PCIe.

## 0.3.1 — 2026-11-22

Retro LED digits for the token rate.

## 0.3.0 — 2026-11-22

First tagged release.
