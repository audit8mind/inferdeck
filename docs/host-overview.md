# Host overview

[← README](../README.md)

![InferDeck 0.7.0 on Linux, host overview at 120 × 30 for the computer it runs on: four requests decoding at once at 35 to 41 tok/s each on a four-slot Gufo server, 153 tok/s together, the GPU at 97 % and 85 W, the last 16 seconds of GPU, CPU, decode and prefill as graphs in the same columns, and three finished requests from Gufo's journal with their reused share](../evidence/frames/inferdeck-0.7.0-linux-four-requests-120x30.svg)

*Four requests decoding in parallel on Strix Halo. Each green readout shows the estimated decode rate for one slot
in tokens per second. Synthetic example based on measurements from a real run.*

## On Linux: this computer

```
git clone https://github.com/audit8mind/inferdeck
cd inferdeck
python3 inferdeck.py
```

On Linux a plain start opens the host overview for this computer. It needs no inventory and no SSH: InferDeck
starts its probe (`host_probe.py`, the one it runs on SSH hosts) directly and reads its output. Running
`llama-server`, Gufo, Ollama and NInfer listeners are found by their process; Gufo requests appear as
`src journal` rows when the user may read the container's journal; CPU, RAM and AMD GPU readings (load,
temperature, power, VRAM, GTT, GPU processes) come from `/proc` and sysfs. With an `infrastructure.json` this
computer comes first, once, followed by the SSH hosts; `--local` leaves those out. `q` ends the probe and the
journal followers it started. `i` switches to the detail view, which is built for Windows and shows less here.
See [Requirements and limits](reference.md#requirements-and-limits) for what the probe needs.

The frame at the top is drawn from a synthetic probe stream (`probes/overview_frames.py`). Its figures follow
what a 64 GB Strix Halo computer with Gufo measured: four requests at once about 38 tok/s each; in the recent
table, one request alone about 100 tok/s, the first token after 2.0 s for 5.9K new tokens and after 0.3 s for
a follow-up that reuses its prefix.

## Two hosts in four steps

1. Clone the repository and start InferDeck: `python inferdeck.py`. Without an `infrastructure.json`
   it opens the local view, as before.
2. Check that `ssh <alias> python3 --version` answers without a password prompt or a host-key
   question: an entry for the host in `~/.ssh/config` (the alias may use letters, digits, `.`, `_`
   and `-`), a key the host accepts, and its host key in `known_hosts`.
3. Copy `infrastructure.example.json` to `infrastructure.json` (ignored by Git). Set `name` to a short
   host name, `ssh` to the alias and the endpoint's `port` to the port of your server on that host,
   or remove `endpoints`: running `llama-server`, Gufo, Ollama and NInfer listeners are found by
   themselves.
4. `python inferdeck.py` now opens the overview with this computer and the host. `i` switches to the
   local detail view; `--local` starts without the inventory.

On Windows an ordinary start registers the current computer and opens the detail view. Press
`i` for its overview. This needs no inventory, SSH connection or remote service.
When an `infrastructure.json` lies beside the script, an ordinary start loads it and
opens the overview instead; `--local` keeps to this computer. `--infrastructure` opens
the overview in any case. An explicit filename selects a different inventory. Local and remote collectors publish the same host, endpoint
and slot records to this view.
[infrastructure.example.json](../infrastructure.example.json) shows the format: a host has a
`name` and an SSH config alias (`ssh`); `local` names this computer and defaults to its host name.
The endpoints list is optional. Each configured endpoint selects its own
`port`, `name`, `adapter` and optional `key_file` on that host. The `openai` adapter
lists model IDs. The `llama.cpp` adapter also reads health, slots and metrics; the
`gufo` adapter reads the same llama.cpp-style endpoints from a Gufo server. When a Gufo process owns the
port, the remote probe follows that container's request journal (`podman logs -f`) and the recent table lists
Gufo's own per-request record (`src journal`, cancellations as `cancel`). These rows are Gufo's measurements; the
live slot LEDs and every rate marked `~` remain estimates from polling.

On a registered Linux host the sampler uses `ss -Hltnp` to find loopback-accessible
listeners owned by visible `llama-server`, `gufo` (Nix: `.gufo-wrapped`), `ollama` and
`ninfer-serve` processes. The last two use the model-listing adapter. Newly discovered listeners are polled
without credentials. Configured ports keep their own adapter and key. A listener
that disappears on a successful scan stays as `offline` with its last slot rows; the
next new listener on that host takes its place (the same port first), so the blocks
below do not move. A new owner starts a fresh slot history. A failed scan leaves the last inventory in place and flags the discovery
failure. `--no-discover` keeps explicitly configured endpoint probes. Linux local
collection also uses procfs, AMDGPU sysfs and the listener list when the host
modules are present. The Windows detail view keeps its existing native collectors.

The local computer needs an OpenSSH client (`ssh` on the PATH; on Windows the built-in one). InferDeck
runs it with `BatchMode=yes` and `StrictHostKeyChecking=yes`, so the host must accept a key or agent
without a prompt and its host key must already be known. The remote Linux host needs `python3` (3.7 or
later) and read access to its kernel counters and the configured key file; see
[Requirements and limits](reference.md#requirements-and-limits) for the optional tools. A single SSH channel per host carries the sampler on stdin. The
sampler runs in memory, reads each endpoint over remote loopback and returns counters.
The bearer token stays on the host. Hardware and endpoint sampling run independently
at three-second intervals after each read. Disconnects retry after five seconds.

On monitored Linux hosts, the hardware rows also show processes with a readable
DRM render-node file descriptor. This includes standalone CLI benchmarks. `device open`
means a client was observed, and `active` means its GPU engine counter advanced between
samples. The model file is shown with its folder when supplied through a recognized model argument, so two
model sets with equal file names can be told apart.
Throughput and slot data require a separate endpoint measurement. Processes that start
and finish between samples or belong to inaccessible users can be missed. Each such host
has two fixed process rows that show only running processes: a process keeps its row while
it runs; once its PID ends the row reads `—` (the height stays) until a new process needs
it, and `+N more` counts running processes without a row. When the process's own PID listens
on an endpoint port (configured or discovered), the row names that port, e.g. `:18196`;
otherwise, as for an engine behind a separate HTTP process, the field stays empty. While the host sends no
process list (disconnected, readings stale) the rows keep their place, greyed, and read `stale`.

An endpoint that becomes unreachable keeps the slot rows it last reported, marked
`offline` and without values, so its block and LED fields keep their place.

Everything under a remote host is measured on that host, which is what `SSH connected` in its title says.
Whether a client on this computer reaches the same API is a separate question: a tunnel, a proxy or a firewall
can sit in between. For that, an endpoint can carry the URL its clients use, for example
`"client_url": "http://127.0.0.1:18194/v1/chat/completions"`. InferDeck then asks that address every five
seconds from this computer for the endpoint's health route (`/health` for `llama.cpp` and `gufo`, `/v1/models`
for `openai`, on the part of the URL before `/v1`), without a key and without a proxy from the environment,
and shows the result in the endpoint's status line, e.g. `LAPTOP → 127.0.0.1:18194   HTTP 200   26 ms` or
`LAPTOP → 127.0.0.1:18194   connection refused`. Any HTTP answer below 500 counts as reached (401 and 403
read `no key sent`); a 5xx, a refused connection, a timeout or a name that does not resolve is shown as it
was observed, without a guess at the cause. The URL stays on this computer; the probe on the host does not
receive it. The check does not send a chat request, so it cannot show whether a client's key or its route
works.

Every host has one grid of readings below its LED digits. Each row has the same columns: the name, the value now,
the last N seconds (24, 16 or 10, by width) or a capacity bar, then details:

```text
                     now  last 16 s
  GPU                97%  ████████████████   SoC 85.1 W   Radeon 8060S
  CPU                 6%  ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
  decode      55.1 tok/s  ████ ▇▇▇▇▇ ██▇▇▄
  prefill      0.0 tok/s
  Gufo I/O          2.8%  ▁▁▁▁▂▁▁▁▁▁▂▂▁▁▁▃   Host I/O 2.9%
  NVMe read    131 MiB/s  ▁▁▁▁▂▁▁▁▁▃▃▁▁▁▁█     1'385 IOPS   await  0.38 ms   QD   0.6    55°C
  NVMe write  29.4 MiB/s      ▇    ▁█    ▂       509 IOPS   await  0.16 ms
  RAM           54.6 GiB  ███████████████░   / 59.2 GiB   avail 4.6 GiB   min 4.6 GiB 21:47
  GTT           44.8 GiB  █████████████░░░   / 56.0 GiB   VRAM 0.2/2.0 GiB
  PID             549268  qwen4-35b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

- **Graphs.** All graphs show one sample per second in the same columns, so a drop in decode can be read against
  GPU, CPU and I/O stalls of the same seconds. The value column holds the widest value the grid shows
  (`134.0 tok/s`, `12345 tok/s`), so no value moves a graph.
  - The value now is the graph's newest sample.
  - On a Linux host the probe reads CPU and GPU load once per second for this, beside its three-second hardware
    sample.
  - `decode` and `prefill` are the summed live rates of the busy slots; they read `—` when no slot has a reading.
- **Capacity bars.** RAM, GTT and VRAM show the used share as `used / total`; `avail` gives what is left.
  - Available RAM turns yellow below 4 GiB and red below 2 GiB. On a unified-memory host this is also what a
    growing context can still take.
  - `min` gives the lowest available RAM since InferDeck started (or `r`), with the time it was seen.
  - With `"unified_memory": true` the GTT row comes first and the reserved VRAM pool is named beside it; otherwise
    VRAM comes first and GTT beside it.
- **GPU.** The row names the GPU by its identifying part (`RTX 5060 Laptop`, `Radeon 8060S`; AMD GPUs come from
  libdrm's `amdgpu.ids` table when the host has it) and its power in watts. On an APU the reading is the whole SoC's,
  CPU included, and says `SoC`.
- **PID.** The rows of the GPU processes (two places per Linux host) show the PID and the model file the process
  loaded; a process that names no file shows its name. Without a process the PID row reads `—`; an unused second
  place stays blank. Two model sets can hold files of the same name, so the
  file keeps its folder.
- **Temperatures.** GPU and CPU temperatures are in the retro LED digits beside the slot throughput, which appear
  when space allows. A sensor the host has shown keeps its field (unlit) while the host sends no readings.
- **LED captions.** Each slot LED names its phase and slot (`DECODE`, `#0`), and `~tok/s` only while a rate is
  shown. The port appears in the caption only when a host shows the LEDs of more than one endpoint.
- **Stale hosts.** A host without fresh readings keeps every row in place, values as `—`.

Every endpoint has one status line: engine and port, state, slot occupancy, and the client check of `client_url`
(see above), e.g. `Gufo :18194   ready   1/4 busy   LAPTOP → 127.0.0.1:18194   HTTP 200   12 ms`. The names the
server answers to are added only where no `PID` row shows the model file its process loaded (a Windows host, an
engine whose process names no file). Under it a table with one row per slot:

```text
    slot  phase    context / 262'144             prefix    fresh      req
    #0    decode   █████░░░░░   132'217  50.4%  126'693    5'524     2270
    #1    idle     ░░░░░░░░░░         0   0.0%        0        0        —
```

- **Context.** It is the slot's occupied context against its `n_ctx`. When all slots share one `n_ctx`, it is
  named once, in the header.
- **Unified KV cache.** Every slot reports the whole pool as its `n_ctx`; the slot rows then show tokens only, and
  the shared-pool row compares the tokens all slots hold with the pool size.
- **Live rates.** The slot LEDs show them. A busy slot whose token counters have not moved for 3 s or more says
  for how long (`no observed token progress 15 s`); before that its phase (`assigned`) says enough.
- **IDs.** Each endpoint has its own slot tracker. Slot IDs refer to reusable engine slots; request IDs are scoped
  to that engine.

Below the slots the endpoint lists its last ten finished requests, newest first. The rows stay until newer
requests replace them, and the block keeps its height while it fills; every slot keeps its row and its LED field
(unlit while idle), so lines do not move when a request starts or ends. From about 100 columns the finished
requests form a table:

```text
    result    ended     req      dur  prompt    reuse   fresh  prefill  output  decode    TTFT   journal
           21:16:33  130266    4.6 s 126'462  95.4% M   5'860     2362     231   114.7   2.5 s
```

- **The first column** is empty for a normal end and names any other outcome (`length`, `limit`, `cancel`, …).
  An engine-reported `length` is preserved; a backend can also return it when a reasoning-loop guard fires.
- **Columns.**
  - `dur`: the engine-reported duration; `~` marks a duration observed by polling.
  - `prompt` and `reuse`: the input tokens, and the reused share with the prefill kind (`C` cold, `M` mixed,
    `W` warm, `?` unknown, as in the detail view).
  - `fresh`: the tokens processed anew.
  - `prefill` and `decode`: the rates in tokens per second. A prefill rate for fewer than 512 fresh tokens is in
    brackets: it measures start-up cost, not throughput.
  - `output`: a polled output count is a lower bound until a final count is available (`≥`). A zero observed
    before decode gives no final count.
  - `TTFT`: the time to the first token as the engine reports it. Client latency is a separate measurement.
- **The header** names where the rows come from (`log`, `metrics`, `poll`, `journal`, `strata`). Request numbers
  are plain digits; token counts keep their thousands separators.
- **Another process on the port.** When another process takes over the endpoint's port (the engine restarted, or
  another engine answers there) one grey line marks the place, e.g.
  `── 17:11:24 Gufo restarted, rows below are from before ──`. It takes one of the table's rows, and the probe
  must see the port's owning process for it.
- **Narrower terminals** get the same values under the same names, one or two lines per request, with the sources
  once above them (`recent requests   journal`). Reported repeat coverage is added when available.

Only a window too short for everything drops the least important rows, active slots and endpoint status last.

### Storage on Linux hosts

The probe reads a Linux host's disks once per second. Three graph rows of the grid show them, right under the
other graphs: the I/O stall (`Gufo I/O` above), then `NVMe read` and `NVMe write` (the example above).

- **Disk counters.** Throughput, IOPS, the mean time per completed operation (`await`) and the mean queue depth
  come from `/proc/diskstats`, summed over the whole physical disks (no partitions, LVM, loop or zram devices).
  - Each value is computed over the interval actually measured.
  - `await` reads `—` in a second without a completed operation.
  - `QD`, the queue depth, is the kernel's weighted I/O time divided by the interval: a mean over the second, not a
    snapshot.
  - The read and write graphs share one scale: the window's peak of both, at least 10 MiB/s.
- **I/O stall.** `Gufo I/O` and `Host I/O` are PSI `full` shares: the time in which all non-idle tasks of the
  group waited for I/O. The graph's scale is the window's peak, at least 10 %.
  - With a readable cgroup for the process behind the first endpoint, the graph shows that process's share (named
    after its engine, `Gufo I/O`) and the whole machine's beside it (`Host I/O`). Without such a cgroup the row is
    `Host I/O`.
  - A high queue alone is no proof that inference was blocked; the stall share says whether the engine waited.
- **Temperature.** The NVMe Composite sensor is read only every ten seconds, because reading it sends the drive a
  command. The probe also reads the root file system's usage then; the overview does not show it.

Everything is read from `/proc` and sysfs without root. The rows appear once a host has reported storage. A stale or
reconnecting host keeps them greyed with `—`, and hosts without the probe (Windows) show none.

On the reference host the one-second sample (CPU, GPU load and storage) cost 0.47 ms of CPU, about 0.05 % of one core
(600 samples, 2026-12-14). Nothing is recorded: the values exist only while InferDeck runs.

A host's `led_ports` (a list of port numbers, optional) chooses which endpoints get the large slot LEDs and in which
order, for example `"led_ports": [18196, 18194]`. Without it every endpoint's slots get LEDs. The slot tables below
the LEDs always list every endpoint.

Configured llama.cpp endpoints can opt into `engine_log`. A host can opt its
discovered llama.cpp listeners into the same reader with `discover_engine_logs`.
The SSH probe uses `ss`
to identify the listening process and follows its open regular log file (stdout,
stderr or `--log-file`). It recognises a startup record in the last 8 MiB, then
forwards only numeric events appended after attachment. These include short requests
that complete between polls. A confirmed unified KV pool and its global capacity
appear once at endpoint level. Pipes, journal-only output or an unrecognised log
leave the monitor on API and polling data.
Disconnected hosts and samples older than 15 seconds suppress their live values.
Press `i` to return to the local detail screen, or `q` to close the monitor.

## History and Strata endpoints

- Each endpoint lists its last ten finished requests. A window too short for everything first shrinks every history, row by row, down to three; only then are LED displays dropped (wrapped LED rows first).
  Rows do not expire. A discovered local server that stops keeps its block, marked "stopped HH:MM", with the
  requests it finished, until a new server on the same port takes them over; the last three stopped servers are kept.
- A Strata server (its /metrics is JSON) fills the history from its own request list: exact prompt, reused and output
  tokens, prefill and decode rates (source "strata"). Its "live" block gives the LED its phase and rate; Strata
  reports a prefill rate only after the first prompt block (32K tokens by default).
- Strata can serve a request outside its slots (`live.outside_slots`). `/slots` then reads idle. Every Strata block therefore has a fixed row `outside slots`: `—` while nothing runs there, otherwise state and phase, prompt (and reused) tokens, output against the limit and the live decode rate, or `reading` with the prompt read so far and the prefill rate. The rate also feeds the host's decode/prefill trend. The slot LEDs stay idle, because the slots are.
- When Strata's live block lists its slots (`live.slots`, with state, generated tokens and tok_s per slot), each busy slot takes its phase and decode rate from there, so every slot LED shows a rate with several requests in parallel. That per-slot tok_s is the mean since the request started (generated / elapsed), shown as an estimate (`~`). A reading slot gets the live prefill rate only while it is the only one reading.
- A remote endpoint with a busy slot is polled every second, an idle one every three seconds.

## Discovered servers in the overview

- A server with `--embedding` gets one fixed line, e.g. `Embeddings   llama.cpp   ready   0/2 busy   qwen3-embedding`,
  and once a request has run, its last one (time, duration, tokens). The line stays one line while requests run.
- A stopped server or one without `/slots` is its status line alone.
- Running test servers found by discovery get LEDs after the configured `led_ports` (not embedding or image
  servers) and a full block; once they end, block and LEDs go.
- So the height changes when an engine really starts or stops (or a profile is switched), never with prefill,
  decode or idle.

## Engine profiles (optional)

Endpoints that replace each other on one host (one engine is stopped before the other starts) can share a
`group`. Each may name its `profiles`, a map from a profile name to the systemd user unit that runs it, e.g.
`"profiles": {"bulk": "strata-bulk.service"}`. The SSH probe reads each unit's state with
`systemctl --user is-active`. If a script switches between the profiles, two optional host keys describe it:
`profile_lock`, a lock file the switcher holds with `flock` while it switches (looked up in `/proc/locks`, never
taken), and `profile_log`, a log whose last `YYYY-MM-DD HH:MM:SS switch <profile>` line names the target. InferDeck
changes nothing. Without systemd, units or a switcher the group is shown as configured.

- The chosen profile (its unit runs) is shown with its slots and LEDs, labelled `engine :port`, beside the engine's
  observed state. Engine and model file say what runs; the profile's own name is not repeated. Chosen but
  unreachable reads e.g. `Gufo :18194   API unreachable`.
- Profiles at rest are not shown: no line, no LEDs, no slot rows. Only a profile whose unit is in another state
  than inactive (e.g. `failed`) is named under the chosen one, `profile  Bulk :18300 (bulk failed)`.
- During a switch the endpoint shown before keeps its place, slots and LEDs and reads `switching to <target>`.
  Afterwards the chosen one takes the place; the LED area then follows its slot count. A profile switch is a
  configuration change, so this is the one case where the height follows the engine.
- An engine that answers is shown even when no configured unit runs, so a server started by hand is not hidden.
- No profile chosen (every unit read, none runs, no member answers, no switch under way): the group is not
  shown. Only when a unit failed does it get one line, `Inference  no profile running   Inference :18194 (coder
  failed)`. A host that then shows no endpoint at all reads `No inference endpoint observed`.
