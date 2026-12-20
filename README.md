# InferDeck 0.8.0

InferDeck is a terminal monitor for local LLM inference on Linux and Windows. Watch prompt
processing, decode, context use and GPU load together. The request history shows how much
of each prompt the server reused and how long it took to produce the first token, where
the engine reports those figures.

![InferDeck demo showing live decode, prompt reuse, GPU and CPU readings, and six completed requests](evidence/frames/inferdeck-0.8.0-demo.svg)

*The built-in demo uses synthetic data. Here the server has reused 95.3% of the prompt
and is generating 15.2 tokens per second.*

## Quick start

You need Python 3.12 or later and its standard library. A local start needs no configuration
or SSH. Extract the ZIP and open a terminal in the directory containing `inferdeck.py`,
or clone the repository.

```sh
git clone https://github.com/audit8mind/inferdeck
cd inferdeck
```

Try the demo without connecting to a server, then start live monitoring. Use `python`
in place of `python3` on Windows.

```sh
python3 inferdeck.py --demo
python3 inferdeck.py
```

Press `q` to quit the demo. To print the same view as the screenshot in a single frame, run
`python3 inferdeck.py --demo --demo-at 38 --once --color --width 120 --height 25`.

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
| Gufo | yes, on Linux | the same, with Gufo's own record of each request from its journal |
| Basalt | on Windows | live slots and rates, reuse, time to first token, expert hits, SSD and draft figures |
| Strata, PolyStrata | on Windows, or by configured port on Linux | phase, progress, cache reuse and the engine's own record of each request |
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
the built-in addresses on ports 8080, 8193, 8194 and 11434. `--no-ollama` skips Ollama.

## Keyboard controls

Use `q` to quit and `p` to pause the display. In the detail view, `h` toggles recent requests
and `e` toggles events. Press `r` to reset peaks and graphs, `+` or `-` to change the slot
poll interval, `i` to switch views and `?` for help.

In an overview with a passive host, `h` opens gateway jobs and `e` opens Gufo completions.
Use `[` for older pages and `]` for newer ones. Press the same letter again to return.

## Multi-host and passive monitoring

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
