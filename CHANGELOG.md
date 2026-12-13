# Changelog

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
