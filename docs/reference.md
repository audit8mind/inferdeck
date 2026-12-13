# Reference

[← README](../README.md)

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
  "Cost" in [DESIGN.md](../DESIGN.md) for the measurement and what it used on both machines.
- See [DESIGN.md](../DESIGN.md) for the design rationale, measurements and the list of data limitations.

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
