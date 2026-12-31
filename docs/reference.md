# Reference

[← README](../README.md)

## Data sources and cadences

| Source | Interval | Notes |
| --- | --- | --- |
| [Passive hybrid](host-overview.md#hybrid-operation-optional) | 1 s | Gateway, Swift, Glimmer, freezer and memory counters. Replaces all endpoint polling for a hybrid host. |
| `/slots` | 500 ms (`--interval`) | one kept-alive HTTP connection per server |
| NInfer `/stats` | with `/slots` | only for NInfer |
| Strata `/metrics` | with direct slot polls after identification, or with Linux probe samples | live activity, cache and draft counters, recent requests |
| `/metrics` | 2 s | finished-request counters (llama.cpp) or per-request records (Basalt) |
| Crucible health, metrics and `/v1/crucible/kv-pool` | 1 s busy or 3 s idle after each probe | Aggregate gauges, request states, token capacity, allocated bytes and cumulative KV counters. Pool samples expire after 4 s and require a timestamp. |
| Crucible stderr | continuous follower sampled with endpoint polls | PID journal or verified redirected file with prefill, decode and turn events |
| `/props` | 60 s | model, quantisation, `n_ctx`, engine |
| PolyStrata run log on Windows | 2 s | Count new host RAM pressure notices, at most 128 KiB per read. See [RAM reports](engines.md#polystrata-ram-reports-on-windows). |
| llama.cpp server log | 1 s, appended bytes only | found from `--log-file` on the server's command line, or `--server-log` |
| NVML (temperature, power, enforced power limit, util, memory util, clocks, throttle reasons) | 1 s | NVIDIA only; memory util is read with util and not shown |
| amdgpu `gpu_metrics` (DRAM bandwidth, limit counters) | 100 ms, reported once per second | host overview, AMD APUs on Linux hosts; see [Host overview](host-overview.md) |
| NVML PCIe throughput | 1 s | two calls of about 30 ms; `--no-pcie` turns it off |
| CPU temperature and power | 1 s | Windows performance counters; `--no-cpu-sensors` turns it off |
| Windows memory, commit, CPU | 1 s | CPU load as in Task Manager (share of time) |
| WDDM GPU memory per process and adapter | 2 s | performance counters |
| server process memory | 2 s | working set, private bytes |
| listening ports → processes | 5 s | a new PID on a server port counts as a restart; a `llama-server` or `ninfer-serve` process, or a Python process with a Strata, PolyStrata or Basalt engine child, listening on any port is added as a server, and dropped again when it is gone |
| Ollama `/api/ps` | 2 s | |
| screen | 4 FPS (`--fps`) | only changed lines are written |

The direct collectors use the HTTP intervals above. The Linux probe polls ordinary endpoints
every second while busy and every three seconds while idle. Gufo journal completions arrive
independently of these polls. Failed reads clear current activity. Slot readings older than
15 seconds are stale. Offline direct servers are retried every 3 s (Ollama 5 s).

`--hybrid-only` limits the overview to SSH hosts with a `hybrid` entry. The probe reads the
[existing files](host-overview.md#files-on-the-gateway-host) once a second. The `--interval`
setting has no effect on this cadence. Hybrid live state expires after three seconds.
`--no-discover` alone still polls configured URLs, including the defaults. To limit a local run to a
single llama.cpp-compatible endpoint, use `--local --no-discover --no-ollama --llamacpp-url URL`.

Both direct URL options take `http://HOST[:PORT][/path]`. Each replaces its own list of defaults.
Paths are kept when appending API routes. Repeated identical URLs use one collector. HTTPS, credentials,
query strings and fragments are rejected before collection. This restriction does not change the separate
`client_url` reachability check in the inventory.

`--no-server-log` disables automatic log readers, including Gufo's container journal. A log file named
explicitly with `--server-log` is still read. `--no-ollama` skips Ollama URLs and automatic Ollama
discovery. A manually configured generic `openai` endpoint in an SSH inventory has no engine identity
in its configuration and remains an explicit target.

A poll or sampling task that raises does not stop InferDeck. While it keeps failing, the events panel
shows it in red on a row of its own with the time of the last failure and, after the first, how often
and since when; the footer names it (`! 1 failing: …`). The first good poll removes it and leaves one
event row (`…, working again`). InferDeck's own request numbers (NInfer, Strata, Basalt) continue across
reconnects, so rows already in the history are neither merged with nor repeated by later requests.

With `--pi-agent-dir`, the context line shows the configured default model's Pi window and
compaction threshold from 120 columns on. The reserve uses the model override, then the global
setting, then Pi's default of 16,384 tokens. InferDeck reads these files without changing them.

## Options

```
-h, --help                show available options and exit
--version                 print the version and exit
--llamacpp-url URL        repeatable, default http://127.0.0.1:8080
--ollama-url URL          repeatable, default http://127.0.0.1:11434
--no-ollama               skip Ollama URLs and discovered Ollama listeners
--no-gpu                  disable local and remote GPU telemetry
--no-discover             skip listener discovery, keep configured and default URLs
--infrastructure [FILE]   host overview, FILE defaults to infrastructure.json beside the script
--hybrid-only             passive hybrid hosts only, no model API requests or client reach checks
--local                   this computer only, even if infrastructure.json exists
--no-server-log           disable automatic engine logs, RAM notices and hybrid log reads
--server-log [PORT=]PATH  llama-server log (otherwise taken from the server's --log-file)
--pi-agent-dir DIR        show Pi's context window and compaction threshold (read-only)
--interval MS             /slots poll interval, 250..5000, default 500
--fps N                   screen refreshes per second, 1..10, default 4
--temp-warn C / --temp-alarm C            GPU levels from NVML by default, otherwise 80 / 85
--cpu-temp-warn C / --cpu-temp-alarm C    CPU levels, default 90 / 97
--cpu-temp-zone NAME      which ACPI thermal zone is the CPU when the machine has several
--no-cpu-sensors          skip CPU temperature and power, retain CPU load
--no-pcie                 skip NVML PCIe throughput sampling
--demo [--demo-at S]      synthetic data (S = virtual second shown by --once)
--once [--collect S] [--color] [--width W] [--height H]
```

`--once` defaults to 120 columns and 30 rows. Interactive mode uses the terminal size.
Use `--collect` to set the number of seconds to wait for samples before printing a single
frame and `--color` to keep terminal colours. `--width` and `--height` override the frame size.

## Requirements and limits

- Windows 10 1709 or later, Python 3.12 or later (tested with 3.12 and 3.13), a terminal with VT support
  (Windows Terminal, conhost, PowerShell, cmd). `--demo` and the server parts also run elsewhere.
- On Linux: Python 3.12 or later (tested with 3.14) for InferDeck itself, and on the same computer what the
  probe needs on a host (see the host overview point below); no SSH client.
- Local NVIDIA readings need the driver and NVML. Linux also reads AMDGPU sysfs. The WDDM memory counters are vendor-neutral; with several
  adapters the shared figure belongs to the adapter with the most dedicated use.
- InferDeck only sends GET requests and reads files; it never sends an inference request.
- [Remote Linux monitoring](host-overview.md#amd-strix-halo-over-ssh) uses an OpenSSH client on this computer.
  The basic remote probe needs `python3` 3.7 or later (tested with 3.14) and access to `/proc`.
  Automatic listener discovery uses `ss` (iproute2). To identify Gufo behind the bundled Linux loader,
  the probe also needs Python 3.9 or later for [`Path.readlink()`](https://docs.python.org/3.9/library/pathlib.html#pathlib.Path.readlink).
- The probe runs as the SSH user. GPU readings come from AMDGPU sysfs and GPU process data from DRM
  render-node fdinfo. Optional tools include `journalctl` for system journals, rootless `podman` for
  Gufo's container journal and `systemctl --user` for engine profiles.
- Across four rounds on one remote inference host, median time to first token was 1.99 s with monitoring off and
  2.00 s with the SSH overview active. Median decode throughput was 100.8 and 100.7 tok/s, respectively. See
  "Cost" in [DESIGN.md](../DESIGN.md) for the measurement and what it used on both machines.
- See [DESIGN.md](../DESIGN.md) for the design rationale, measurements and the list of data limitations.

## Known limitations

- Ordinary HTTP GET requests can affect server idle timers. Only `--hybrid-only` disables
  API polling across the whole application. It needs SSH and the [compatible gateway
  logs](host-overview.md#files-on-the-gateway-host). It cannot show physical slot activity
  or live per-slot rates. A queue rejection before the first logged event is invisible.
- A `~` marks a time-based association between a gateway job and a Gufo completion.
  Ambiguous records stay separate. Rotated logs can leave gaps in history and memory minima.
- Direct URLs support plain HTTP. For a protected service, use a trusted local tunnel.
  `--no-discover` keeps configured and default addresses. `--no-ollama` cannot identify an
  Ollama instance manually declared as a generic `openai` endpoint. An explicit
  `--server-log` stays active with `--no-server-log`.
- An explicit llama.cpp URL takes precedence over automatic discovery on the same port.
  Leave a Gufo listener to discovery if you need its automatic container journal.
  Without readable sensors, process information or journal tools, some readings are unavailable.
- Polled rates can lag on short requests. Terminal widths count characters, so wide glyphs
  in a model name can wrap a row. The inventory accepts host labels up to 63 characters.
  A longer Linux hostname can prevent startup. Set a shorter `local` label in the inventory
  and start with `--infrastructure FILE`.
- Driver coverage depends on the host. The optional AMD memory and limit rows require a
  supported `gpu_metrics` layout. A missing reading does not imply zero activity.

## Tests

```
python -B -X utf8 -m unittest discover -v
```

Tests cover fake llama.cpp/NInfer/Ollama servers on free localhost ports, replays of read-only
captures of llama.cpp b12588, llama.cpp b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(`tests/fixtures`), request numbering across reconnects, engine changes and `/metrics` failures,
layout checks at 100×25, 120×30, 160×40 and small sizes, and Windows API checks (skipped elsewhere).
`test_infrastructure` covers the inventory, the SSH probe's parsers (listeners, GPU processes, engine logs,
journals, profile state) and the overview's layout with fake hosts. Hybrid tests replay gateway,
engine and memory records, including a lost listener, partial writes, queue cancellation,
ambiguous completions and repeated job IDs across runs. They check that no API worker starts
on a passive host. Linux also tests the local probe and the shutdown of its followers.
Run the suite on both platforms with `python3` on Linux. It needs no SSH connection or model.
