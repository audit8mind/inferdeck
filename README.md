# InferDeck 0.6.1

A compact terminal monitor for local LLM inference on Linux and Windows: what the inference server is doing
right now, how much of each prompt comes from the cache, how fast prefill and decode run, how full the
context is, and how hot the GPU and the CPU are while they share the work. It needs only Python's standard
library, and it only reads: it never sends an inference request.

https://github.com/user-attachments/assets/4f4349e8-0a6f-41be-9df7-008381bdb7dd

*Two machines, five inference slots, one terminal: a 64 GB Strix Halo host on Linux with four concurrent slots and
an RTX 5060 laptop (8 GB VRAM) on Windows running a local coding agent. 100 seconds at native speed, no sound
([the recording as a file](evidence/video/inferdeck-live-demo.mp4?raw=true)). The four server sessions are a
scripted, repeatable load in which speculative decoding accepts most tokens, so a single slot runs far above its
usual rate; the laptop works on a small prepared task. Rates vary with the workload.*

## Set it up

### Let your AI agent do it

Give your coding agent this prompt:

```
Clone https://github.com/audit8mind/inferdeck and set it up on this computer. Read AGENTS.md in the
repository first and follow it. Find the inference servers that are running here, make InferDeck show
them, and verify with one text frame that live telemetry works. Do not modify my existing inference
configuration.
```

[AGENTS.md](AGENTS.md) tells the agent how to find your servers, which start fits, how to check the result and
what it must leave alone.

### By hand

You need Python 3.12 or later. Nothing is installed.

Linux, for the computer you are on:

```
git clone https://github.com/audit8mind/inferdeck
cd inferdeck
python3 inferdeck.py
```

Windows:

```
git clone https://github.com/audit8mind/inferdeck
cd inferdeck
python inferdeck.py
```

Running servers are found by themselves, on whatever port they listen. On Windows a server that is not found
can be named with `--llamacpp-url`. On Linux the overview lists what discovery finds: `llama-server`, Gufo,
Ollama and NInfer. There is also a demo and a one-frame mode:

```
python inferdeck.py --llamacpp-url http://127.0.0.1:8080    # Windows: a llama.cpp-style server on a port you name
python inferdeck.py --demo                                  # synthetic server, GPU and machine data
python inferdeck.py --once --width 120 --height 30          # one plain-text frame, e.g. for a log
```

Several computers in one screen, over SSH: [Two hosts in four steps](docs/host-overview.md#two-hosts-in-four-steps).

Keys: `q` quit · `p` pause the display · `h` recent requests on/off · `e` events on/off ·
`r` reset peaks and graphs · `+`/`-` slot poll interval · `i` switch between overview and detail view · `?` help.

## Engines

What InferDeck shows depends on what the engine reports. A value an engine does not report is left out or named
as not reported, never shown as idle or zero.

| Engine | Found by itself | What you see |
| --- | --- | --- |
| llama.cpp (`llama-server`) | yes | slots, cache reuse, context, live prefill and decode rates, each finished request |
| Gufo | yes, on Linux | the same, with Gufo's own record of each request from its journal |
| Strata, PolyStrata | on Windows; on a Linux host you name the port | phase, progress, cache reuse and the engine's own record of each request |
| NInfer | yes | on Windows prompt, cached prefix and phase, as polled; on a Linux host model IDs and status |
| Ollama | yes (on Windows at its default port) | loaded models, their size and memory use; no per-request timings |
| other OpenAI-compatible servers | no, you name the port on a Linux host | model IDs and endpoint status |

Details per engine and view: [docs/engines.md](docs/engines.md).

GPU readings come from NVML on Windows (NVIDIA) and from AMDGPU sysfs on Linux; other GPUs appear without
readings.

## Documentation

- [Host overview](docs/host-overview.md): the Linux start, several hosts over SSH, engine profiles
- [What the screen shows](docs/screen.md): the detail view and what each number means
- [Engines](docs/engines.md): how each engine is recognised and what it reports
- [Reference](docs/reference.md): data sources, options, requirements and limits, tests
- [DESIGN.md](DESIGN.md): design rationale, measurements and the list of data limitations
- [CHANGELOG.md](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).

## Authorship

Authored by Audit8Mind.
