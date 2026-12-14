"""Draw a frame of the Linux host overview from a synthetic probe stream: no host and no server needed.

    python probes/overview_frames.py [OUT_DIR]            # default: evidence/frames

The stream has the shape of a recording of the local probe on a 64 GB Strix Halo computer that runs Gufo with
four slots (2026-12-10). Names are neutral and the figures are set to what was measured there: one request
alone about 100 tok/s, four at once about 38 tok/s each, about 2,800 tok/s for fresh prompt tokens, the first
token after 2.0 to 2.6 s for 5.9K new tokens and after 0.3 s for a follow-up that reuses its prefix; under load
the GPU at 97 to 99 %, 60 to 62 degrees and 85 to 100 W. The frame shows what the screen looks like with such
numbers. It is not a measurement: those are in DESIGN.md ("Cost") and `evidence/bench`.

Writes an .ans (colour), a .txt and an .svg file per entry in FRAMES.
"""
import datetime
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'probes')]
import ansi2svg                # noqa: E402
import inferdeck as deck       # noqa: E402
import infrastructure as infra  # noqa: E402

WALL = datetime.datetime(2026, 12, 10, 14, 2, 0).timestamp()        # the clock the frames show at second 0
WIDTH, HEIGHT = 120, 30
KEY = [18194, '127.0.0.1', 'gufo', 4242]
GIB = 2**30
# (second the request is sent, prompt tokens, tokens reused, seconds to the first token, output limit,
#  tokens per second for each second of decoding by the number of requests decoding at that moment)
RATES = {1: (101, 99, 102, 100), 2: (49, 47, 48, 50), 3: (34, 31, 33, 35), 4: (39, 36, 38, 40)}
SHARE = (1.07, 0.96, 0.92, 1.04)        # the slots do not run at exactly the same rate
EARLIER = [   # finished before the frames: a cold request, a follow-up on its prefix, a mixed one
    dict(sent=4.0, prompt=5861, cached=0, ttft=1.99, out=400, tps=100.8, finish='length'),
    dict(sent=14.0, prompt=6312, cached=6261, ttft=0.31, out=310, tps=98.4, finish='stop'),
    dict(sent=24.0, prompt=9480, cached=6622, ttft=1.12, out=512, tps=97.1, finish='length'),
]
RUN = [dict(sent=40.0, prompt=5949, limit=2198), dict(sent=50.0, prompt=5948, limit=993),
       dict(sent=54.0, prompt=5949, limit=725), dict(sent=58.0, prompt=5946, limit=400)]
FRAMES = {'four-requests': 69.0}                # name -> second at which the frame is drawn (49.0: one request alone)
PREFILL_TPS = 2800


def stamp(second):
    return datetime.datetime.fromtimestamp(WALL + second).astimezone().isoformat(timespec='microseconds')


def journal(number, request, batch=1):
    new = request['prompt'] - request['cached']
    return dict(request=f'r{number}', completed=stamp(request['sent'] + request['ttft'] + request['out'] / request['tps']),
                status=200, outcome='completed', finish=request['finish'],
                duration_ms=round(1000 * (request['ttft'] + request['out'] / request['tps']), 1),
                prompt_tokens=request['prompt'], prefill_tokens=new, cached_tokens=request['cached'],
                cache='memory' if request['cached'] else 'miss', queue_ms=8.0, ttft_ms=round(1000 * request['ttft'], 1),
                prefill_tps=round(new / request['ttft'], 1), decode_tps=request['tps'],
                generated_tokens=request['out'], batch_width=batch, acceptance_pct=66.0)


def hardware(second, busy):
    load = {0: (0.0, 37.0, 8.1, 0.4, 38.0), 1: (98.0, 60.0, 100.2, 3.8, 60.0)}.get(busy, (98.0, 61.0, 85.1, 5.0, 61.0))
    return dict(ram_total=63845294080, ram_available=int(5.7 * GIB), cpu=load[3] + 0.1 * (int(second) % 3),
                gpus=[dict(vram_total=2.0 * GIB, vram_used=0.18 * GIB, gtt_total=56.0 * GIB, gtt_used=44.9 * GIB,
                           device='0000:c5:00.0', util=load[0] - int(second) % 2, name='AMD Radeon 8060S Graphics',
                           temp=load[1], watts=load[2])],
                cpu_thermal=dict(temp=load[4], sensor='Tctl', driver='k10temp'),
                gpu_processes=[dict(pid=4242, name='gufo', model_arg='Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
                                    activity='device open', ports=[18194])])


def idle_slot(index):
    return dict(id=index, id_task=-1, n_ctx=262144, is_processing=False, n_prompt_tokens=0,
                n_prompt_tokens_processed=0, n_prompt_tokens_cache=0, next_token=[dict(n_decoded=0, n_remain=-1)])


def slots_at(second, decoded):
    """The four slots at a whole second; `decoded` carries each running request's output count along."""
    slots, started = [], [r for r in RUN if r['sent'] <= second]
    decoding = sum(1 for r in started if second - r['sent'] >= 3)
    for index, request in enumerate(RUN):
        age = second - request['sent']
        if age < 0:
            slots.append(idle_slot(index))
            continue
        if age >= 3:                                                   # two seconds of prefill, then decoding
            share = SHARE[index] if decoding > 1 else 1.0
            decoded[index] = decoded.get(index, 0) + round(RATES[decoding][int(second) % 4] * share)
        processed = request['prompt'] if age >= 2 else min(request['prompt'], int(PREFILL_TPS * max(age, 0)))
        done = min(decoded.get(index, 0), request['limit'])
        slots.append(dict(id=index, id_task=600 + index, n_ctx=262144, is_processing=True,
                          n_prompt_tokens=request['prompt'], n_prompt_tokens_processed=processed, n_prompt_tokens_cache=0,
                          next_token=[dict(n_decoded=done, n_remain=request['limit'] - done)]))
    return slots, len(started)


def endpoint(slots, records, busy):
    metrics = '\n'.join(f'llamacpp:{name} {value}' for name, value in (
        ('prompt_tokens_total', 2265186), ('prompt_tokens_cached_total', 45528513), ('tokens_predicted_total', 438522),
        ('requests_processing', busy), ('requests_deferred', 0)))
    return dict(model_status=200, models=['qwen4-35b-a3b-q4km'], health_status=200, health='ok', slots_status=200,
                slots=slots, metrics_status=200, metrics=metrics, engine='gufo', journal=records)


def frames():
    options = deck.parse_options(['--no-gpu', '--no-ollama'])
    options.local_probe, options.inventory = True, dict(local='gpubox', hosts=[])
    monitor = deck.Monitor(options)
    monitor.wall_offset = lambda: WALL
    host = monitor.hosts[0]
    clock, decoded, drawn = [0.0], {}, {}
    earlier = [(r['sent'] + r['ttft'] + r['out'] / r['tps'], journal(303100 + n, r)) for n, r in enumerate(EARLIER)]
    with patch.object(infra.time, 'time', lambda: WALL + clock[0]):
        host.ingest('!discovery', dict(available=True, listeners=[[KEY, dict(port=18194, address='127.0.0.1',
                                                                         name='gufo :18194', adapter='gufo')]]), 0.0)
        for second in range(0, int(max(FRAMES.values())) + 1):
            clock[0] = float(second)
            slots, busy = slots_at(second, decoded)
            records = [record for end, record in earlier if second - 1 < end <= second]
            sample = hardware(second, busy)      # the probe's one-second reading for the graphs (since 0.7.0)
            host.ingest('!second', dict(cpu=sample['cpu'], gpu_util=[g['util'] for g in sample['gpus']]), clock[0])
            if second % 3 == 0 or busy:
                host.ingest(None, hardware(second, busy), clock[0])
                host.ingest(KEY, endpoint(slots, records, busy), clock[0])
            elif records:
                host.ingest(KEY, endpoint(slots, records, busy), clock[0])
            monitor.snapshot(clock[0])           # the screen refreshes every second; its graphs keep one sample each
            for name, at in FRAMES.items():
                if second == at:
                    snap = monitor.snapshot(clock[0])
                    drawn[name] = deck.render(snap, WIDTH, HEIGHT, dict(history=True, events=True))
    return drawn


def main(out_dir=None):
    out = Path(out_dir) if out_dir else ROOT / 'evidence' / 'frames'
    out.mkdir(parents=True, exist_ok=True)
    titles = {'four-requests': f'InferDeck {deck.VERSION} on Linux: four requests decoding at once on a four-slot Gufo server'}
    for name, lines in frames().items():
        base = str(out / f'inferdeck-{deck.VERSION}-linux-{name}-{WIDTH}x{HEIGHT}')
        Path(base + '.ans').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
        ansi2svg.main(base + '.ans', base + '.svg', titles.get(name, f'InferDeck {deck.VERSION} on Linux'))
        ansi2svg.main(base + '.ans', base + '.txt')
        print(base + '.svg')


if __name__ == '__main__':
    main(*sys.argv[1:2])
