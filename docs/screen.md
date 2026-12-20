# What the screen shows

[← README](../README.md)

The [passive hybrid overview](host-overview.md#hybrid-operation-optional) has separate job
and completion tables. Press `h` for gateway jobs, `e` for Gufo completions and the same key
again to return. A `~` on a Swift result marks an inferred match. A blank busy count or a
dash means that the monitor has no current reading.

## The detail view at 120 × 30

![InferDeck 0.4.1 watching PolyStrata at 120 × 30: decoding at 44.6 tok/s, GPU and CPU temperature as LED digits, input split, context, process memory, GPU, system, and nine recent requests with cold and mixed prefills](../evidence/frames/inferdeck-0.4.1-live-polystrata-120x30.svg)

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
