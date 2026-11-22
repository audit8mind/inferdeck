"""Turn colour frames from `inferdeck --once --color` into one HTML page (a terminal "screenshot").

    python ansi2html.py OUT.html TITLE1=frame1.ans [TITLE2=frame2.ans ...]
"""
import html
import re
import sys

COLOURS = {'31': '#e06c75', '32': '#98c379', '33': '#e5c07b', '34': '#61afef', '35': '#c678dd', '36': '#56b6c2',
           '90': '#7f848e', '97': '#ffffff'}
SGR = re.compile(r'\x1b\[([0-9;]*)m')


def convert(text):
    out, state = [], dict(fg=None, bold=False, dim=False, reverse=False)
    pos = 0

    def span(chunk):
        if not chunk:
            return
        fg = COLOURS.get(state['fg'], '#d7dae0')
        style = f'color:{fg}'
        if state['reverse']:
            style = f'color:#1e2127;background:{fg}'
        if state['bold']:
            style += ';font-weight:bold'
        if state['dim']:
            style += ';opacity:.7'
        out.append(f'<span style="{style}">{html.escape(chunk)}</span>')

    for match in SGR.finditer(text):
        span(text[pos:match.start()])
        pos = match.end()
        for code in (match.group(1) or '0').split(';'):
            if code == '0':
                state.update(fg=None, bold=False, dim=False, reverse=False)
            elif code == '1':
                state['bold'] = True
            elif code == '2':
                state['dim'] = True
            elif code == '7':
                state['reverse'] = True
            elif code in COLOURS:
                state['fg'] = code
    span(text[pos:])
    return ''.join(out)


def main(out_path, *frames):
    parts = []
    for spec in frames:
        title, path = spec.split('=', 1)
        with open(path, encoding='utf-8') as handle:
            parts.append(f'<h2>{html.escape(title)}</h2><pre>{convert(handle.read())}</pre>')
    page = ('<!doctype html><meta charset="utf-8"><title>InferDeck frames</title>'
            '<style>body{background:#16181d;color:#d7dae0;font-family:Segoe UI,sans-serif;margin:16px}'
            'pre{background:#1e2127;padding:8px;font:13px/1.25 "Cascadia Mono",Consolas,monospace;display:inline-block;'
            'white-space:pre;overflow-x:auto;max-width:100%}h2{font-size:14px;font-weight:600;margin:18px 0 6px}</style>'
            + ''.join(parts))
    with open(out_path, 'w', encoding='utf-8') as handle:
        handle.write(page)
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
