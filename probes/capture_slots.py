"""Read-only capture of llama.cpp /slots and /metrics for replay tests and semantics checks.

Polls GET /slots every --interval seconds (and /metrics every 2 s) and writes one JSON line per
sample with the request start, the response time and the compact slot fields. No inference request
is sent. Usage:  python capture_slots.py URL OUT.jsonl SECONDS [--interval 0.25]
"""
import argparse
import http.client
import json
import sys
import time
import urllib.parse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('url')
    parser.add_argument('out')
    parser.add_argument('seconds', type=float)
    parser.add_argument('--interval', type=float, default=0.25)
    args = parser.parse_args()
    try:
        parts = urllib.parse.urlsplit(args.url)
        port = parts.port
    except ValueError:
        parser.error('invalid server address or port')
    if (parts.scheme != 'http' or not parts.hostname or parts.username is not None
            or port == 0 or parts.netloc.endswith(':') or '?' in args.url or '#' in args.url
            or not parts.path.isascii() or any(c.isspace() or not c.isprintable() for c in args.url)):
        parser.error('use http://HOST[:PORT][/path] without credentials, query or fragment')
    base = parts.path.rstrip('/')
    connection = http.client.HTTPConnection(parts.hostname, port or 80, timeout=30)
    end = time.time()+args.seconds
    next_metrics = 0.0
    with open(args.out, 'w', encoding='utf-8') as out:
        while time.time() < end:
            began = time.time()
            record = dict(t0=round(began, 3))
            try:
                connection.request('GET', base + '/slots')
                response = connection.getresponse()
                body = response.read()
                record.update(t1=round(time.time(), 3), status=response.status, bytes=len(body))
                slots = json.loads(body)
                record['slots'] = [dict(id=s.get('id'), n_ctx=s.get('n_ctx'), is_processing=s.get('is_processing'),
                    id_task=s.get('id_task'), n_prompt_tokens=s.get('n_prompt_tokens'),
                    n_prompt_tokens_processed=s.get('n_prompt_tokens_processed'),
                    n_prompt_tokens_cache=s.get('n_prompt_tokens_cache'),
                    n_predict=(s.get('params') or {}).get('n_predict'),
                    next_token=s.get('next_token')) for s in slots]
                if began >= next_metrics:
                    connection.request('GET', base + '/metrics')
                    response = connection.getresponse()
                    text = response.read().decode()
                    record['metrics'] = {line.split()[0]: float(line.split()[1]) for line in text.splitlines()
                                         if line and not line.startswith('#')}
                    record['t2'] = round(time.time(), 3)
                    next_metrics = began+2.0
            except Exception as error:          # recorded, then the capture continues on a new connection
                record['error'] = repr(error)
                connection.close()
                connection = http.client.HTTPConnection(parts.hostname, port or 80, timeout=30)
            out.write(json.dumps(record)+'\n')
            out.flush()
            time.sleep(max(0.0, args.interval-(time.time()-began)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
