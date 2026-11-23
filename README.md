# InferDeck 0.3.1

A compact terminal monitor for local LLM inference on Windows: what the llama.cpp server is doing
right now, how much of each prompt comes from the cache, how fast prefill and decode run, how full the
context is, and whether the laptop GPU, RAM and commit charge are holding up. One Python file,
standard library only.

```
inferdeck                         # or: python inferdeck.py
inferdeck --demo                  # synthetic server, GPU and machine data
inferdeck --once --width 120 --height 30      # one plain-text frame, e.g. for a log
```

Keys: `q` quit · `p` pause the display · `h` recent requests on/off · `e` events on/off ·
`r` reset peaks and graphs · `+`/`-` slot poll interval · `?` help.

## What the screen shows (120 × 30)

```
InferDeck 0.3.1  12:35:29  up 10:40                                       h history  e events  p pause  ? help  q quit
── example-model  IQ3_XXS ─────────────────────────────── llama.cpp 127.0.0.1:8194 · n_ctx 98'304 · pid 7348 · log on ──
  DECODE    task 5662  ·  request 52 s  ·  first token after 42 s  ·  decoding 10 s
       █ █▀▀  ▀▀█  decode    15.2 tok/s                      ██████████  request 15.4   last done 15.2
       █ ▀▀█  █▀▀  prefill      — tok/s  ███████████████████             request 61.6   last done 63.4
       ▀ ▀▀▀▄ ▀▀▀  DECODE tok/s · live
 input   55'750 tok = 53'150 cached (95.3%) + 2'600 new   output 159 / max 3'072 (2'913 left) · ~3:11 to limit
 context █████████████████░░░░░░░░░░░░░ 55'909 / 98'304 56.9%  free 42'395  at max output 58'822
 process llama-server.exe  WS 13.9 GiB  private 11.2 GiB (peak 11.2)   GPU dedicated 5.8 GiB  shared 0.2 GiB
── GPU 0 · NVIDIA GPU ──────────────────────────── ── System ──────────────────────────────────────────────────
 util  █████████████▃▃▃▃▃▃▃▃▃▃▃  27%  SM 2760 MHz            CPU    ▂▂▂▂▂▂▂▂▂▂▂▂▂▃▂▃▂▂▂▂▃▂▂▂  23%
 temp  62°C  peak 87°C 12:28:25  48 s ≥ 80°C                 RAM    ██████████░░ 26.4/31.3 GiB  avail 4.9  min 3.8
 power 44/85 W  peak 56 W                                    commit ██████░░░░░░ 39.2/79.3 GiB  free 40.1  pk 39.2
 VRAM  ██████████░░ 6.8/8.0 GiB  shared 0.2 GiB              InferDeck 0.01% CPU (all cores) · 22 MB private
── recent requests ───────────────────────────────────────── log/metrics = server-measured · slots = polled, ~ ±0.5 s ──
 task       done   input cached    new  prefill  tok/s output   decode  tok/s context status     src
 5602   12:34:31  52'741  97.3%  1'450     23 s   63.4    410     27 s   15.2  53'150 done       log
 …
 GPU 0 peak 87°C at 12:28:25   offline: :8193, :8080, Ollama :11434
```

Top to bottom: model and server · phase (PREFILL, DECODE, IDLE, BUSY = phase unknown, UNKNOWN =
slot data incomplete) with elapsed times · live decode and prefill rates with 30-second graphs, the
running request's average and the last completed request · input split into cached prefix and new
tokens, output against the request's limit · context occupancy and what is left, also at the maximum
output · server process memory · GPU and system · recent requests · events · warnings and offline
servers on the last line. On smaller terminals the least important rows are dropped; nothing wraps
or scrolls.

## What the numbers mean

| Field | Source and meaning |
| --- | --- |
| `input` | `n_prompt_tokens_cache` + `n_prompt_tokens_processed` once prefill is done. During prefill llama.cpp does not expose the request length: without the server log the line reads `≥ N so far` (cached + processed + the batch in flight); with the log it shows `task.n_tokens` and a real progress bar. |
| `output` | `next_token.n_decoded` against `n_predict`. When the line has room, a fresh decode with a finite output limit shows `~time to limit` (remaining tokens / smoothed live decode rate). EOS, stop sequences, cancellation or context exhaustion can end the request earlier. |
| `context` | `n_prompt_tokens`, which in llama.cpp is the slot's token count (prompt **and** output). It is not added to the output again. |
| `decode` / `prefill` live | Rate of the token counters over the last ~4–5 s of *counter changes*. Prompt batches (e.g. 256 tokens every 3.3 s) read as ~78 tok/s, not as alternating 0 and 512 tok/s. A stall pulls the rate down instead of freezing it. |
| LED digits (0.3.1) | The live rate of the current phase in retro seven-segment digits: green decode, yellow prefill, grey = last request while idle. They show the same smoothed number as the row beside them, so they stay as calm as the rows. In a terminal the unlit segments glow faintly as a ghost `888.8`; `--once` without `--color` prints only the lit segments. Shown from 100 × 24 characters on; smaller terminals keep the compact rows. |
| `request` | Average of the running request. |
| `last done` / history | Per completed request. `src log`: from the server log (exact). `src metrics`: from `/metrics` counter deltas, exact when one request ended in the 2-s scrape window. `src slots`: from polling, durations marked `~` (±0.5 s). |
| `first token after` | Prefill time of the running request (server log or `/metrics` when available, otherwise observed). |
| peaks | `peak`, `min`, `pk` are since InferDeck started (or `r`), shown next to the current value. Windows' own commit peak since boot is not used. |

## Data sources and cadences

| Source | Interval | Notes |
| --- | --- | --- |
| llama.cpp `/slots` | 500 ms (`--interval`) | one kept-alive HTTP connection per server |
| llama.cpp `/metrics` | 2 s | finished-request counters |
| llama.cpp `/props` | 60 s | model, quantisation, `n_ctx` |
| llama.cpp server log | 1 s, appended bytes only | found from `--log-file` on the server's command line, or `--server-log` |
| NVML (temperature, power, util, clocks, throttle reasons) | 1 s | NVIDIA only |
| Windows memory, commit, CPU | 1 s | |
| WDDM GPU memory per process and adapter | 2 s | performance counters |
| server process memory | 2 s | working set, private bytes |
| listening ports → processes | 5 s | a new PID on a server port counts as a restart |
| Ollama `/api/ps` | 2 s | |
| screen | 4 FPS (`--fps`) | only changed lines are written |

Offline servers are retried every 3 s (Ollama 5 s) without a second connect attempt.

With `--pi-agent-dir`, the context line shows the configured default model's Pi window and
compaction threshold from 120 columns on. The reserve uses the model override, then the global
setting, then Pi's default of 16,384 tokens. InferDeck reads these files without changing them.

## Options

```
--llamacpp-url URL        repeatable; default http://127.0.0.1:8080, :8193 and :8194
--ollama-url URL          repeatable; default http://127.0.0.1:11434
--no-ollama / --no-gpu
--server-log [PORT=]PATH  llama-server log (otherwise taken from the server's --log-file)
--pi-agent-dir DIR        show Pi's context window and compaction threshold (read-only)
--interval MS             /slots poll interval, 250..5000, default 500
--fps N                   screen refreshes per second, 1..10, default 4
--temp-warn C / --temp-alarm C    GPU temperature thresholds, default 80 / 85
--demo [--demo-at S]      synthetic data (S = virtual second shown by --once)
--once [--collect S] [--color] [--width W] [--height H]
```

## Requirements and limits

- Windows 10 1709 or later, Python 3.12 or later (tested with 3.13), a terminal with VT support
  (Windows Terminal, conhost, PowerShell, cmd). `--demo` and the llama.cpp/Ollama parts also run elsewhere.
- GPU telemetry needs an NVIDIA driver (NVML). The WDDM memory counters are vendor-neutral; with several
  adapters the shared figure belongs to the adapter with the most dedicated use.
- See [DESIGN.md](DESIGN.md) for the design rationale, measurements and the list of data limitations.

## Tests

```
python -m unittest -v test_inferdeck
```

Tests cover fake llama.cpp/Ollama servers on free localhost ports, a replay of a recorded read-only
capture of llama.cpp b12588 (`tests/fixtures`), layout checks at 100×25, 120×30, 160×40 and small
sizes, and Windows API checks (skipped elsewhere).

## License

MIT. See [LICENSE](LICENSE).

## Authorship

Authored by Audit8Mind.
