# Instructions for AI agents

You are setting up InferDeck for a user, or working on its code. InferDeck is a terminal monitor for local LLM
inference servers. It is one Python program with no dependencies. It only reads: HTTP GET requests to the
servers, files and system counters.

## Setting it up for a user

### Rules

- Do not change anything that belongs to the user's inference setup: no stopping, restarting or reconfiguring of
  servers, services or containers, no edits to their files, no changes to ports or the firewall.
- Install nothing (no `pip`, no package manager) and do not use `sudo` or an elevated shell. InferDeck needs
  neither.
- Do not send chat, completion or embedding requests to a server to "test" it. Use GET requests only
  (`/health`, `/props`, `/v1/models`, Ollama's `/api/ps`).
- Do not read, print or copy API keys or tokens. If a server needs one, say so and stop there.
- Write only inside the clone. The one file you may create there is `infrastructure.json` (ignored by Git).
- Do not start the interactive screen in your own shell: it runs until someone presses `q`. Use `--once`,
  which prints one frame and exits. The user starts the interactive screen.

### Passive monitoring

For a server where a GET could wake a model or reset its idle timer, skip the ordinary discovery
steps below. With a compatible gateway, use [the passive setup](docs/host-overview.md#hybrid-operation-optional)
and the user's SSH alias and ports. Verify with `python inferdeck.py --hybrid-only --once --collect 6`
(`python3` on Linux). Keep this flag for the interactive command. If the logs cannot be read, report
the missing readings and leave the server alone.

### Steps

1. Check Python: `python3 --version` on Linux, `python --version` on Windows. InferDeck needs 3.12 or later.
   If it is older or missing, tell the user and stop.
2. Clone `https://github.com/audit8mind/inferdeck` into a folder the user named, or into `inferdeck` below the
   current directory. If a clone is already there, use it.
3. In the clone, print one frame (it collects for three seconds first):
   - Linux: `python3 inferdeck.py --once --width 120 --height 30`
   - Windows: `python inferdeck.py --once --width 120 --height 30`
4. Read the frame.
   - Linux prints the host overview. Each server found has a status line `<engine> :<port>   ready   <busy>/<slots>
     busy`, followed by a table with one row per slot; the `PID` row above names the model file it loaded.
     `No inference endpoint observed` means none was found.
   - Windows prints the detail view. Each server found has a block that starts with its model name, engine and
     address, and the events panel has a line such as `Strata 127.0.0.1:8195 online`.
     `no inference server reachable` means none was found.
   - Exit code 0 and at least one server shown as ready or online: live telemetry works.
5. If the user runs a server that the frame does not show, find out why before changing anything:
   - Look for the listener, read-only: `ss -Hltnp` on Linux; on Windows
     `Get-NetTCPConnection -State Listen` with the owning process.
   - Do not judge a listener by its process name alone. A port owned by `ssh` or a proxy can forward to an
     inference server on another computer: ask it with GET `/health`, `/props` or `/v1/models` before you
     rule it out. If it answers like a server, treat it as one.
   - On Windows and Linux, use `--llamacpp-url http://127.0.0.1:PORT` for a llama.cpp-style server
     or `--ollama-url` for Ollama. Include any HTTP proxy path. Direct HTTPS URLs are unsupported.
     `--no-discover` keeps explicit and default URLs. Add `--no-ollama` to skip Ollama.
     Print the frame again. `unrecognized API` means the replies did not identify a compatible server.
   - No server running at all: `--demo --once --width 120 --height 30` shows that InferDeck itself works.
6. Other computers appear in the same screen over SSH. Set this up only when the user asks for it, and follow
   [docs/host-overview.md](docs/host-overview.md): it needs an SSH alias that answers without a prompt, and an
   `infrastructure.json` made from `infrastructure.example.json`.

### What to tell the user

- The full path of the clone and the command that starts the interactive screen there: `python3 inferdeck.py`
  on Linux, `python inferdeck.py` on Windows, with any option you had to add. `q` quits.
- Which servers the frame showed: engine, address and model.
- What their engine does not report. Ollama, for example, shows loaded models and memory but no per-request
  timings. The table is in [docs/engines.md](docs/engines.md).
- Anything you found running that InferDeck does not show, and why.

## Working on the code

- Keep the public checkout independent of any particular machine. Use synthetic fixtures and
  explicit configuration. Keep personal inventories, credentials, launchers and recordings outside
  the release. Monitor services without controlling them or coordinating agents.
- Run `python -B -X utf8 -m unittest discover -v`. Tests need no inference server, GPU or SSH.
- Read "Guiding principle: a calm instrument" in [DESIGN.md](DESIGN.md) before changing the screen: rows keep
  their place, nothing appears or disappears with the data, a missing reading is `—` and never a zero.
- InferDeck must stay read-only towards the servers and free of dependencies outside the standard library.
  The one file it writes is optional and on the computer it runs on: the outage log a host's `dram_log` key
  names (docs/host-overview.md).
- Record a user-visible change in [CHANGELOG.md](CHANGELOG.md).
