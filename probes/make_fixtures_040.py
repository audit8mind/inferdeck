"""Build the 0.4.0 test fixtures from read-only captures of 2026-11-25 (llama.cpp b12651 and NInfer).

    python make_fixtures_040.py ENGINE_CAPTURE.jsonl NINFER_STATS.jsonl LLAMA_SERVER.log NINFER_STDERR.log OUT_DIR

The captures were made with GET requests only. The fixtures keep counters and timings; they hold
no prompt or response text, no paths and no command lines.
"""
import datetime
import json
import os
import re
import sys

SLOT_KEYS = ('id', 'n_ctx', 'is_processing', 'id_task', 'n_prompt_tokens', 'n_prompt_tokens_processed',
             'n_prompt_tokens_cache', 'retained', 'speculative')
METRIC_KEYS = ('llamacpp:prompt_tokens_total', 'llamacpp:prompt_tokens_cached_total', 'llamacpp:prompt_seconds_total',
               'llamacpp:tokens_predicted_total', 'llamacpp:tokens_predicted_seconds_total',
               'llamacpp:requests_processing', 'llamacpp:requests_deferred')
NINFER_WINDOW = ('17:32:05', '17:34:20')          # requests 38..43: cached follow-ups, a 1000-token decode, a cold 33K prefill
LLAMA_TASKS = (4716, 5158, 5234)


def slim_slot(slot):
    out = {key: slot[key] for key in SLOT_KEYS if key in slot}
    if isinstance(slot.get('params'), dict):
        out['params'] = dict(n_predict=slot['params'].get('n_predict'))
    if isinstance(slot.get('next_token'), list) and slot['next_token']:
        head = slot['next_token'][0]
        out['next_token'] = [dict(n_decoded=head.get('n_decoded'), n_remain=head.get('n_remain'))]
    return out


def epoch(day, text):
    return datetime.datetime.strptime(f'{day} {text}', '%Y-%m-%d %H:%M:%S').timestamp()


def main(capture_path, stats_path, llama_log, ninfer_log, out_dir):
    owners, samples = {}, []
    for line in open(capture_path, encoding='utf-8'):
        record = json.loads(line)
        if record['kind'] == 'owner' and record.get('pid'):
            owners[record['pid']] = record.get('name') or ''
        elif record['kind'] == 'sample':
            samples.append(record)
    day = datetime.datetime.fromtimestamp(samples[0]['t0']).strftime('%Y-%m-%d')

    # 1. llama.cpp b12651: /slots and /metrics as polled
    llama = [s for s in samples if 'llama' in owners.get(s.get('pid'), '') and s.get('slots_status') == 200]
    base = llama[0]['t0']
    with open(os.path.join(out_dir, 'b12651-slots.jsonl'), 'w', encoding='utf-8', newline='\n') as out:
        for sample in llama:
            row = dict(t=round(sample['t0']-base, 3), slot=slim_slot(sample['slots'][0]))
            if sample.get('metrics'):
                row['metrics'] = {key: sample['metrics'][key] for key in METRIC_KEYS if key in sample['metrics']}
            out.write(json.dumps(row)+'\n')

    # 2. llama.cpp b12651: the slot lines of three requests from the server log
    wanted = re.compile(r'\| task (%s) \|' % '|'.join(map(str, LLAMA_TASKS)))
    with open(llama_log, encoding='utf-8', errors='replace') as source, \
            open(os.path.join(out_dir, 'b12651-server.log'), 'w', encoding='utf-8', newline='\n') as out:
        for line in source:
            if ' I slot ' in line and wanted.search(line):
                out.write(line.rstrip('\r\n')+'\n')

    # 3. NInfer: /slots joined with the /stats sample nearest in time
    stats = [json.loads(line) for line in open(stats_path, encoding='utf-8')]
    stats = [s for s in stats if s.get('status') == 200]
    begin, end = epoch(day, NINFER_WINDOW[0]), epoch(day, NINFER_WINDOW[1])
    ninfer = [s for s in samples if 'ninfer' in owners.get(s.get('pid'), '') and s.get('slots_status') == 200 and begin <= s['t0'] <= end]
    with open(os.path.join(out_dir, 'ninfer-20261125.jsonl'), 'w', encoding='utf-8', newline='\n') as out:
        for sample in ninfer:
            near = min(stats, key=lambda s: abs(s['t0']-sample['t0']))
            if abs(near['t0']-sample['t0']) > 0.6:
                continue
            row = dict(t=round(sample['t0']-begin, 3), slot=slim_slot(sample['slots'][0]),
                       stats=dict(counters={k: near['counters'][k] for k in ('computed_prefill_tokens', 'committed_decode_tokens', 'reused_prompt_tokens')},
                                  scheduler={k: near['scheduler'].get(k) for k in ('running', 'prefilling', 'decode_ready', 'waiting')},
                                  requests={k: near['requests'].get(k) for k in ('running', 'waiting')}))
            if sample.get('metrics'):
                row['metrics'] = {key: sample['metrics'][key] for key in METRIC_KEYS if key in sample['metrics']}
            out.write(json.dumps(row)+'\n')

    # 4. NInfer's own figures for the requests inside that window
    start_line = re.compile(r'^\S+ (\d\d:\d\d:\d\d)\.(\d+)\s+INFO\s+req#(\d+) started')
    done_line = re.compile(r'^\S+ (\d\d:\d\d:\d\d)\.(\d+)\s+INFO\s+req#(\d+) done \| (.*)')

    def number(pattern, text, scale=1.0):
        match = re.search(pattern, text)
        if not match:
            return None
        value = float(match.group(1).replace(',', '').rstrip('k'))*(1000 if match.group(1).endswith('k') else 1)
        return value*scale

    starts, truth = {}, []
    for line in open(ninfer_log, encoding='utf-8', errors='replace'):
        match = start_line.match(line)
        if match:
            starts[int(match.group(3))] = epoch(day, match.group(1))+float('0.'+match.group(2))
        match = done_line.match(line)
        if match and int(match.group(3)) in starts:
            began, ended, text = starts[int(match.group(3))], epoch(day, match.group(1))+float('0.'+match.group(2)), match.group(4)
            if began < begin or ended > end:
                continue
            truth.append(dict(request=int(match.group(3)), start=round(began-begin, 3), end=round(ended-begin, 3),
                              prompt=int(number(r'prompt ([\d,]+)', text)), cache=int(number(r'cache ([\d,]+)', text)),
                              output=int(number(r'output ([\d,]+)', text)),
                              prefill_rate=number(r'prefill ([\d.]+k?) tok/s', text), decode_rate=number(r'decode ([\d.]+) tok/s', text)))
    with open(os.path.join(out_dir, 'ninfer-20261125-truth.json'), 'w', encoding='utf-8', newline='\n') as out:
        json.dump(truth, out, indent=1)
    print(f'b12651: {len(llama)} samples; NInfer: {len(ninfer)} samples, {len(truth)} requests')
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
