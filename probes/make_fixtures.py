"""Extract replay fixtures from the read-only live capture and the server log (counts and timings only).

    python make_fixtures.py CAPTURE.jsonl SERVER.log OUT_DIR

Writes b12588-slots.jsonl (time offset, /slots entry, /metrics counters) for tasks 23264..23665 and
b12588-server.log with the info-level slot lines of the same tasks. No prompt or output text is
copied: /slots in this build carries none, and only slot timing/count lines are taken from the log.
"""
import json
import os
import re
import sys

TASKS = {23264, 23665}
KEEP = ('llamacpp:prompt_tokens_total', 'llamacpp:prompt_seconds_total', 'llamacpp:prompt_tokens_cached_total',
        'llamacpp:tokens_predicted_total', 'llamacpp:tokens_predicted_seconds_total', 'llamacpp:requests_processing')
LINE = re.compile(r'^\d+\.\d\d\.\d\d\d\.\d\d\d I slot +[^:]+: id +\d+ \| task (\d+) \| (new prompt|cached n_tokens|prompt processing|'
                  r'init sampler|prompt eval time| +eval time|stop processing)')


def main(capture, log, out):
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(line) for line in open(capture, encoding='utf-8')]
    t0 = None
    with open(os.path.join(out, 'b12588-slots.jsonl'), 'w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            slot = (row.get('slots') or [None])[0]
            if not slot or slot.get('id_task') not in TASKS | {22799}:
                continue
            t0 = row['t1'] if t0 is None else t0
            record = dict(t=round(row['t1']-t0, 3), slot=slot)
            if row.get('metrics'):
                record['metrics'] = {k: row['metrics'][k] for k in KEEP if k in row['metrics']}
            handle.write(json.dumps(record)+'\n')
    count = 0
    with open(log, 'rb') as source, open(os.path.join(out, 'b12588-server.log'), 'w', encoding='utf-8', newline='\n') as handle:
        source.seek(max(0, os.path.getsize(log)-48*1024*1024))
        for raw in source:
            line = raw.decode('utf-8', 'replace').rstrip('\r\n')
            match = LINE.match(line)
            if match and int(match.group(1)) in TASKS:
                handle.write(line+'\n')
                count += 1
    print('slot samples', sum(1 for _ in open(os.path.join(out, 'b12588-slots.jsonl'))), 'log lines', count)
    return 0 if count else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
