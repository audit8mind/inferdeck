# InferDeck 0.9.0

**See what your local LLM inference servers are actually doing.**

Watch individual requests move from prefill to decode, track prompt cache reuse and
observe hardware utilisation across multiple inference engines and machines.

Windows and Linux. Python standard library. No permanent remote agent required.

[![InferDeck on Strix Halo. Three requests decode while a fourth processes a 65,536-token prompt. The display then shows four decoders.](evidence/frames/inferdeck-0.9.0.gif)](evidence/frames/inferdeck-0.9.0.mp4)

**[Watch the 26-second video in 1440p](evidence/frames/inferdeck-0.9.0.mp4)** · [Engine support](docs/engines.md) · [Strix Halo over SSH](docs/host-overview.md#amd-strix-halo-over-ssh) · [What's new](CHANGELOG.md)

Follow request 54 as it finishes prefill. Watch the decode rate and DRAM bandwidth
change as the other requests continue. This replay uses recorded Crucible counters and
hardware rows from AMD Strix Halo, rendered with InferDeck 0.9.0. Host, port and
model labels are anonymised.

## Quick start

Use Python 3.12 or later. InferDeck uses only the standard library. A local start needs no
configuration or SSH. Verify the ZIP against the SHA-256 digest supplied
with it. Extract to a new directory and leave your previous installation and configuration
in place. The default Git branch may contain a different version.

**Windows PowerShell**

```powershell
Get-FileHash .\inferdeck-0.9.0.zip -Algorithm SHA256
Expand-Archive .\inferdeck-0.9.0.zip -DestinationPath .
Set-Location .\inferdeck-0.9.0
python inferdeck.py --version
python inferdeck.py --demo --once --width 120 --height 48
```

**Linux**

```sh
sha256sum -c inferdeck-0.9.0.zip.sha256
python3 -m zipfile -e inferdeck-0.9.0.zip .
cd inferdeck-0.9.0
python3 inferdeck.py --version
python3 inferdeck.py --demo --once --width 120 --height 48
```

Expect `InferDeck 0.9.0`. The command-line demo uses synthetic data. Start it interactively with
`python3 inferdeck.py --demo` and press `q` to quit. On Windows use `python` in place of
`python3`. To use an existing configuration, review the [host setup](docs/host-overview.md)
and keep private files outside the distribution. To roll back, run the earlier directory's
copy with its own configuration.

Start live local monitoring with `python3 inferdeck.py` after checking the following caveat.

Ordinary monitoring uses HTTP GET requests. It never submits an inference job, but
status requests can affect an idle timer. For an idle-sensitive gateway, read
[Multi-host and passive monitoring](#multi-host-and-passive-monitoring) before starting.

## Let your AI agent do it

Use this prompt for a new checkout. If you already extracted the archive, ask your agent
to use that directory and skip cloning.

```
Clone https://github.com/audit8mind/inferdeck and set it up on this computer. Read AGENTS.md in the
repository first and follow it. Find the inference servers that are running here, make InferDeck show
them, and verify with one text frame that live telemetry works. Do not modify my existing inference
configuration.
```

[AGENTS.md](AGENTS.md) tells the agent how to find your servers, which start fits, how to check the result and
what it must leave alone.

## Supported engines

What InferDeck shows depends on what the engine reports. A value an engine does not report is left out or named
as not reported, never shown as idle or zero.

| Engine | Found by itself | What you see |
| --- | --- | --- |
| llama.cpp (`llama-server`) | yes | slots, cache reuse, context, live prefill and decode rates, each finished request |
| Gufo | yes, on Linux | slot progress, estimated context and polled history. A readable container journal adds final request timings and outcomes |
| Crucible | on Linux | busy requests, observed decoders, KV allocation and evictions, live rates and completed turns |
| Basalt | on Windows | live slots and rates, reuse, time to first token, expert hits, SSD and draft figures |
| Strata, PolyStrata | on Windows and Linux, including supported Python controllers | phase, progress, cache reuse and the engine's own record of each request |
| NInfer | yes | locally, prompt, cached prefix and phase as polled. Over SSH, model IDs and status |
| Ollama | yes (on Windows at its default port) | loaded models, their size and memory use |
| other OpenAI-compatible servers | no, you name the port on a Linux host | model IDs and endpoint status |

See [Engines](docs/engines.md) for the readings available in each view.

Local GPU readings come from NVML (NVIDIA) and, on Linux, AMDGPU sysfs. On other GPUs,
readings may be unavailable. See [Known limitations](docs/reference.md#known-limitations).

### Choose a server

InferDeck finds known processes when it can see their listening ports. On either system, name a
llama.cpp-compatible server or Ollama directly if the process is hidden, renamed or behind a proxy.
Use an `http://` base URL, including any path prefix. Direct URLs do not support HTTPS. Use `python3`
on Linux.

```
python inferdeck.py --local --llamacpp-url http://127.0.0.1:9080 --no-discover --no-ollama
python inferdeck.py --once --width 120 --height 30          # one plain-text frame, e.g. for a log
```

The first command polls just that server. Without explicit URLs, `--no-discover` keeps
the built-in addresses on ports 8080 and 11434. `--no-ollama` skips Ollama.

**Upgrading from 0.8.0.** Ports 8193 and 8194 are no longer probed by default. Recognized
processes on those ports are still discovered. For a custom proxy or a hidden process, pass
`--llamacpp-url http://127.0.0.1:PORT` once per endpoint, substituting the actual port.

The [host overview](docs/host-overview.md#following-experimental-profiles) explains
how to follow changing services, configure authenticated telemetry and read the draft
acceptance and cache counters. A process marked `unverified` has no inferred model or rate.
An idle slot requires a fresh reading from the service.

## Keyboard controls

Use `q` to quit, `p` to pause the display and `r` to reset peaks and graphs. Request
history is preserved. Press `+` or `-` to change the slot polling interval and `i`
to switch views when local detail is available. In the detail view, `h` toggles
recent requests, `e` toggles events and `?` shows help.

In an overview with a passive host, `h` opens gateway jobs and `e` opens Gufo completions.
Use `[` for older pages and `]` for newer ones. Press the same letter again to return.

## Multi-host and passive monitoring

**No server-side installation of InferDeck is required.** Monitor Linux hosts over SSH
with a temporary probe running in memory under Python 3. No permanent agent, root
access or additional open port is needed.

Use [Two hosts in four steps](docs/host-overview.md#two-hosts-in-four-steps) to add a
Linux machine over SSH. Start with [the example inventory](infrastructure.example.json).
In a combined overview, each ordinary host keeps its usual polling behaviour.

### Passive monitoring

For a Swift/Glimmer gateway with the [required log files](docs/host-overview.md#hybrid-operation-optional),
copy [the hybrid example](infrastructure.hybrid.example.json) to `infrastructure.json`.
Set the SSH alias and the three ports. Use `python3` on Linux.

```sh
python inferdeck.py --hybrid-only --once --collect 6 --width 120 --height 32
```

Omit `--once` to keep watching. On Windows, `inferdeck-hybrid.cmd` opens this view.
It reads files and system counters over SSH. It skips local discovery, API polling and
client reach checks even if the logs disappear. Configured slot capacities and admitted
jobs are separate readings. This view has no live per-slot rates.

## Documentation

- [Set up a Linux host or monitor several computers over SSH](docs/host-overview.md)
- [Read the detail view](docs/screen.md)
- [Check engine support](docs/engines.md)
- [Look up options, requirements and tests](docs/reference.md)
- [Review the design and measurements](DESIGN.md)
- [Read the changelog](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).

## Authorship

Authored by Audit8Mind.
