# InferDeck 0.4.1

A compact terminal monitor for local LLM inference on Windows: what the inference server is doing
right now, how much of each prompt comes from the cache, how fast prefill and decode run, how full the
context is, and how hot the GPU and the CPU are while they share the work. One Python file,
standard library only.

```
inferdeck                         # or: python inferdeck.py
inferdeck --llamacpp-url http://host:8080           # a server InferDeck cannot find by itself
inferdeck --demo                  # synthetic server, GPU and machine data
inferdeck --once --width 120 --height 30      # one plain-text frame, e.g. for a log
```

Running `llama-server` and `ninfer-serve` processes, and Strata or PolyStrata servers (a Python process
running `strata.exe` or `strata-poly.exe`), are found by themselves, on whatever port they listen; no
port has to be given.

Keys: `q` quit · `p` pause the display · `h` recent requests on/off · `e` events on/off ·
`r` reset peaks and graphs · `+`/`-` slot poll interval · `?` help.

## What the screen shows (120 × 30)

![InferDeck 0.4.1 watching PolyStrata at 120 × 30: decoding at 44.6 tok/s, GPU and CPU temperature as LED digits, input split, context, process memory, GPU, system, and nine recent requests with cold and mixed prefills](evidence/frames/inferdeck-0.4.1-live-polystrata-120x30.svg)

A live capture (`inferdeck --once --color --width 120 --height 30 --collect 165`): PolyStrata on a laptop with an
8 GB GPU, serving a chat workload of two conversations. Requests 11 and 16 are their cold first turns; request 20
is decoding. `inferdeck --demo` shows the same layout with synthetic data.

<details>
<summary>The same frame as text</summary>

```
InferDeck 0.4.1  20:51:38  up 2:45                                          h history  e events  p pause  ? help  q quit
── inkling2-mini ─────────────────────────────────────────────── PolyStrata 127.0.0.1:8194 · n_ctx 139'264 · pid 2440 ──
  DECODE    task 20  ·  mixed prefill  ·  request ~9.6 s  ·  first token after ~3.5 s  ·  decoding 6.0 s
     █ █ █ █  █▀▀  decode    44.6 tok/s                         █████  last done 36.8     █▀▀ ▀▀█ GPU°C    ▀▀█ █▀█ CPU°C
     ▀▀█ ▀▀█  █▀█  prefill      — tok/s                     ▅██        last done 201.5    █▀█ ▀▀█ pk 73      █ █▀█ pk 85
       ▀   ▀▄ ▀▀▀  DECODE tok/s · live   this request: decode 44.4  prefill 799.4         ▀▀▀ ▀▀▀  62 W      ▀ ▀▀▀  27 W
 input   15'893 tok = 13'057 cached (82.2%) + 2'836 new   output 250
 context ███░░░░░░░░░░░░░░░░░░░░░░░░░░░ 16'143 / 139'264 11.6%  free 123'121
 process strata-poly.exe  WS 8.3 GiB  private 9.0 GiB (peak 9.5)   GPU dedicated 6.7 GiB  shared 0.4 GiB
 experts 1'399 cached on the GPU (4.4 GiB)  ·  last request 89.7% of expert uses from VRAM
── GPU 0 · RTX 5060 Laptop GPU ──────────────────────────── ── System ──────────────────────────────────────────────────
 util  ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁█████████  97%  SM 2407 MHz            CPU    ▁▁▁▂▁▁▁▂▁▁▂▂▁▁▁▃▄▃▄▄▄▄▄▄  41%
 temp  63°C  peak 73°C 20:49:51  GPU limits 87/89            CPU    78°C  peak 85°C 20:49:40  27 W  peak 30 W
 power 62/65 W  peak 86 W  clocks limited: power cap         RAM    ██████████░░ 26.5/31.3 GiB  avail 4.8  min 4.1
 PCIe  RX 0.2 / TX 0.1 GB/s  at the GPU · 5 s mean           commit ███████░░░░░ 43.1/79.3 GiB  free 36.2  pk 43.9
 VRAM  ████████████ 7.7/8.0 GiB  shared 0.4 GiB pk 0.6       InferDeck 0.10% CPU (all cores) · 47 MB private
── recent requests ───────────────────────────────────────── log/metrics = server-measured · slots = polled, ~ ±0.5 s ──
 task       done   input   cached    new  prefill  tok/s output   decode  tok/s context status     src
 19     20:50:55  13'058  79.4% M  2'696     13 s  201.5    207    5.6 s   36.8  13'265 done       metrics
 18     20:50:36  10'363  75.9% M  2'497    6.8 s  366.1    194    4.2 s   46.5  10'557 done       metrics
 17     20:50:25   7'867  66.5% M  2'636    3.2 s  826.9    500     14 s   36.7   8'367 limit      metrics
 16     20:50:08   5'232   0.0% C  5'232    5.0 s   1042    226    4.9 s   46.6   5'458 done       metrics
 15     20:49:58  16'739  83.1% M  2'829    3.6 s  779.8    280    6.4 s   43.9  17'019 done       metrics
 14     20:49:48  13'911  79.5% M  2'856    3.5 s  807.6    158    3.5 s   44.8  14'069 done       metrics
 13     20:49:41  11'056  70.7% M  3'239    3.8 s  856.9    337    7.3 s   45.9  11'393 done       metrics
 12     20:49:30   7'818  64.0% M  2'817    3.3 s  847.6    455    9.7 s   46.8   8'273 done       metrics
 11     20:49:17   5'002   0.0% C  5'002    8.7 s  575.7    500     11 s   44.8   5'502 limit      metrics
── events ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
 20:48:53  Strata 127.0.0.1:8194 online
 no warnings
```

</details>

Top to bottom: model, engine and server · phase (PREFILL, DECODE, IDLE, BUSY = the server reports no
phase, UNKNOWN = slot data incomplete) with elapsed times · the headline: live token rate, decode and
prefill rows with graphs, and at the right the GPU and CPU temperature with session peak and watts ·
input split into cached prefix and new tokens, output against the request's limit where the engine
reports one · context occupancy and what is left · server process memory, and for Strata the experts held
on the GPU · GPU and system · recent requests · events · warnings and offline servers on the last line. On smaller terminals the least important rows are dropped; nothing
wraps or scrolls. The temperature fields need 118 columns; below that the temperatures are in the GPU
and System blocks only.

## Engines

InferDeck asks the server what it is and does not assume llama.cpp. What is shown depends on what the
engine reports; a value an engine does not report is left out or named as not reported, never shown
as idle or zero.

| Engine | Recognised by | Live | Per finished request |
| --- | --- | --- | --- |
| llama.cpp | `build_info` in `/props` | `/slots`: phase, cached, new, output | exact from `/metrics` counter deltas or the server log |
| NInfer | header `X-NInfer-Version` on every reply | `/slots` for input and cached prefix, `/stats` for phase and progress | polled (`~`); request numbers are InferDeck's own count |
| Strata, PolyStrata | `service: strata` in `/health` (older: `build_info`) | JSON `/metrics`: phase, progress, cached prefix, output; experts on the GPU. A poll without it (first poll after a reconnect, `/metrics` failed) shows the slot busy without progress and keeps the request number | exact from `/metrics` (`requests`): prompt and decode time, expert share from VRAM, drafts |
| other servers with a bare `/slots` | `build_info` | busy or idle, prompt size | start and end as polled |

Verified against llama.cpp b12588 and b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(engine 0.1.66) with read-only captures (`tests/fixtures`). For a Strata server the process line shows
the engine child (`strata-poly.exe`), which holds the model's memory, not the Python server in front of it.

## What the numbers mean

| Field | Source and meaning |
| --- | --- |
| `input` | llama.cpp: `n_prompt_tokens_cache` + `n_prompt_tokens_processed` once prefill is done. During prefill llama.cpp does not expose the request length. With the server log the line shows it: exactly where the log has `task.n_tokens` (up to b12588), and as `≈ N` where the log only has progress fractions (b12651), once those pin the length to 3 %; before that the logged fraction is shown as a bar. Without a log the line reads `≥ N so far`. NInfer states the request length and the cached prefix in `/slots` from the start. |
| prefill kind | `C` cold: nothing taken from the cache. `M` mixed: a cached prefix plus new tokens. `W` warm: the whole prompt from the cache. `?`: the cache split is not reported, or cached and new do not add up to the input. Shown in the history beside `cached`, after `last done` for the prefill rate, on the `last` line and on the status line of a running request. Cold describes the prompt, not the server: a server running for hours reads an unseen prompt cold. Cold and mixed prefill rates are not comparable. llama.cpp and Strata recompute at least one token, so `W` is rare there; a running prefill counts as warm only when the engine or the log states its length. |
| `output` | llama.cpp: `next_token.n_decoded` against `n_predict`, with `~time to limit` when there is room. NInfer: the server-wide decode counter since the request began, so only while one request runs; NInfer does not count control tokens there. |
| `context` | llama.cpp: `n_prompt_tokens`, the slot's token count (prompt **and** output); it is not added to the output again. NInfer: prompt plus the output counted so far; idle, the retained session. |
| `decode` / `prefill` live | Rate of the token counters over the last ~4–5 s of *counter changes*. Prompt batches read as their real rate, not as alternating 0 and 512 tok/s. A stall pulls the rate down instead of freezing it. |
| LED digits | The live rate of the current phase: green decode, yellow prefill, grey = last request while idle. Blue: a long, cold prefill (at least 16,384 new tokens and at least 98 % of the input new), the expensive case whose rate is not comparable with a cached one. The caption names the kind (`COLD PREFILL`, `MIXED PREFILL`, `WARM PREFILL`). |
| LED temperatures | GPU (NVML) and CPU temperature as read this second, large; below them the session peak (`pk`) and the power in watts. Green below the warning level, yellow from it, red from the alarm level. From 100 °C a narrow leading 1 lights up. |
| CPU temperature | An ACPI thermal zone from Windows' performance counters, no driver needed. Windows does not say what a zone measures. On the development laptop the single zone followed a CPU-only load step from 43 to 100 °C within 12 s while the GPU idled, and fell back within seconds (see DESIGN.md §10). With several zones none is shown until `--cpu-temp-zone` names one. |
| CPU power | Windows' `Energy Meter` counter for the CPU, in watts. |
| GPU limits | Warning and alarm level default to the GPU's own regulation target and maximum operating temperature from NVML (87 and 89 °C on the RTX 5060 Laptop), unless set by option. A temperature episode starts after 5 s at or above the warning level and ends after 15 s below it; all episodes of a sensor share one event row. |
| `PCIe RX / TX` | Throughput as the GPU sees it: RX is host to GPU. NVML measures 20 ms per call, so single values scatter widely; shown is the mean of the last five seconds. |
| `shared` | WDDM shared GPU memory, as a plain number. For llama.cpp growth here means VRAM spill; NInfer keeps its expert weights there on purpose (pinned host memory). InferDeck does not judge it. |
| `request` | Average of the running request. Beside the temperature fields it moves to the legend row (`this request: …`). |
| `last done` / history | Per completed request. `src log`: from the server log (exact). `src metrics`: from `/metrics` counter deltas, exact when one request ended in the 2-s scrape window. `src slots`: from polling, durations marked `~`. A prefill rate in brackets, e.g. `(56.1)`, belongs to a prefill of fewer than 512 new tokens: that is start-up cost, not throughput, and `last done` skips it. |
| `first token after` | Prefill time of the running request (server log or `/metrics` when available, otherwise observed). |
| `N waiting` | Requests queued behind the running ones (`requests_deferred`, or NInfer's `requests.waiting`). |
| peaks | `peak`, `min`, `pk` are since InferDeck started (or `r`), shown next to the current value. |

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
- GPU telemetry needs an NVIDIA driver (NVML). The WDDM memory counters are vendor-neutral; with several
  adapters the shared figure belongs to the adapter with the most dedicated use.
- InferDeck only sends GET requests and reads files; it never sends an inference request.
- See [DESIGN.md](DESIGN.md) for the design rationale, measurements and the list of data limitations.

## Tests

```
python -m unittest -v test_inferdeck
```

Tests cover fake llama.cpp/NInfer/Ollama servers on free localhost ports, replays of read-only
captures of llama.cpp b12588, llama.cpp b12651, NInfer 2026-11-25.3 and PolyStrata v0.2.20-poly.5
(`tests/fixtures`), request numbering across reconnects, engine changes and `/metrics` failures,
layout checks at 100×25, 120×30, 160×40 and small sizes, and Windows API checks (skipped elsewhere).

## License

MIT. See [LICENSE](LICENSE).

## Authorship

Authored by Audit8Mind.
