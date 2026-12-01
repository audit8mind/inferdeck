"""Turn one colour frame from `inferdeck --once --color` into an SVG picture (a terminal "screenshot").

    python ansi2svg.py FRAME.ans OUT.svg [TITLE]
    python ansi2svg.py FRAME.ans OUT.txt          # the same frame as plain text

An SVG scales to the width it is shown at, so a 120-column frame stays whole where a text block would be
cut off. Every character sits on a fixed grid whatever font the viewer has; block and line characters are
drawn as rectangles so that bars and LED digits stay exact.
"""
import re
import sys
from xml.sax.saxutils import escape, quoteattr

CELL_W, CELL_H, PAD = 8, 17, 12
BASELINE, FONT_SIZE = 13, 13.4
BACKGROUND, FOREGROUND = '#0c0c0c', '#cccccc'
# Windows Terminal's default scheme (Campbell): colours 0-7 and 8-15.
BASE = ['#0c0c0c', '#c50f1f', '#13a10e', '#c19c00', '#0037da', '#881798', '#3a96dd', '#cccccc',
        '#767676', '#e74856', '#16c60c', '#f9f1a5', '#3b78ff', '#b4009e', '#61d6d6', '#f2f2f2']
SGR = re.compile(r'\x1b\[([0-9;]*)m')
# Fraction of the cell covered: (top, height). Lower blocks U+2581..U+2588 grow from the bottom.
BLOCKS = {'▀': (0.0, 0.5)}
BLOCKS.update({chr(0x2580+n): (1-n/8, n/8) for n in range(1, 9)})
SHADE, RULE = '░', '─'


def colour256(n):
    if n < 16:
        return BASE[n]
    if n < 232:
        n -= 16
        return '#%02x%02x%02x' % tuple(0 if v == 0 else 55+40*v for v in (n//36, n//6 % 6, n % 6))
    return '#%02x%02x%02x' % ((8+10*(n-232),)*3)


def parse(text):
    """Rows of cells (char, foreground, background, bold, dim) with colours resolved."""
    rows = []
    for line in text.splitlines():
        cells, state, pos = [], dict(fg=None, bg=None, bold=False, dim=False, reverse=False), 0

        def emit(chunk):
            fg, bg = state['fg'] or FOREGROUND, state['bg']
            if state['reverse']:
                fg, bg = bg or BACKGROUND, fg
            cells.extend((ch, fg, bg, state['bold'], state['dim']) for ch in chunk)

        for match in SGR.finditer(line):
            emit(line[pos:match.start()])
            pos = match.end()
            codes = [int(c) for c in (match.group(1) or '0').split(';') if c != '']
            while codes:
                code = codes.pop(0)
                if code == 0:
                    state.update(fg=None, bg=None, bold=False, dim=False, reverse=False)
                elif code == 1:
                    state['bold'] = True
                elif code == 2:
                    state['dim'] = True
                elif code == 22:
                    state['bold'] = state['dim'] = False
                elif code == 7:
                    state['reverse'] = True
                elif code == 27:
                    state['reverse'] = False
                elif code in (38, 48) and codes[:1] == [5] and len(codes) >= 2:
                    state['fg' if code == 38 else 'bg'] = colour256(codes[1])
                    del codes[:2]
                elif code in (38, 48) and codes[:1] == [2] and len(codes) >= 4:
                    state['fg' if code == 38 else 'bg'] = '#%02x%02x%02x' % tuple(codes[1:4])
                    del codes[:4]
                elif 30 <= code <= 37 or 90 <= code <= 97:
                    state['fg'] = BASE[code-30 if code < 90 else code-90+8]
                elif 40 <= code <= 47 or 100 <= code <= 107:
                    state['bg'] = BASE[code-40 if code < 100 else code-100+8]
                elif code == 39:
                    state['fg'] = None
                elif code == 49:
                    state['bg'] = None
        emit(line[pos:])
        rows.append(cells)
    return rows


def runs(cells, key):
    """(first column, cells) for each stretch of neighbouring cells with the same key; key None skips a cell."""
    start = 0
    while start < len(cells):
        value, end = key(cells[start]), start+1
        while end < len(cells) and key(cells[end]) == value:
            end += 1
        if value is not None:
            yield start, cells[start:end]
        start = end


def number(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def render(rows, title):
    width = max((len(row) for row in rows), default=0)
    rects, rules, texts = [], [], []
    for index, cells in enumerate(rows):
        top = PAD+index*CELL_H
        for col, run in runs(cells, lambda cell: cell[2]):
            rects.append(f'<rect x="{PAD+col*CELL_W}" y="{top}" width="{len(run)*CELL_W}" height="{CELL_H}" '
                         f'fill="{run[0][2]}"/>')
        drawn = lambda cell: (cell[0], cell[1]) if cell[0] in BLOCKS or cell[0] in (SHADE, RULE) else None
        for col, run in runs(cells, drawn):
            ch, fg = run[0][0], run[0][1]
            x, span = PAD+col*CELL_W, len(run)*CELL_W
            if ch == RULE:
                # Not pixel-snapped like the blocks: a snapped hairline disappears when the picture is shown smaller.
                rules.append(f'<rect x="{x}" y="{number(top+CELL_H/2-1)}" width="{span}" height="2" fill="{fg}"/>')
            elif ch == SHADE:
                rects.append(f'<rect x="{x}" y="{top}" width="{span}" height="{CELL_H}" fill="{fg}" '
                             f'fill-opacity="0.3"/>')
            else:
                offset, share = BLOCKS[ch]
                rects.append(f'<rect x="{x}" y="{number(top+offset*CELL_H)}" width="{span}" '
                             f'height="{number(share*CELL_H)}" fill="{fg}"/>')
        written = lambda cell: None if cell[0] == ' ' or drawn(cell) else (cell[1], cell[3], cell[4])
        for col, run in runs(cells, written):
            _, fg, _, bold, dim = run[0]
            centres = ' '.join(number(PAD+(col+i+0.5)*CELL_W) for i in range(len(run)))
            style = f' fill="{fg}"' if fg != FOREGROUND else ''
            style += ' font-weight="bold"' if bold else ''
            style += ' fill-opacity="0.6"' if dim else ''
            texts.append(f'<text x="{centres}" y="{top+BASELINE}"{style}>{escape("".join(c[0] for c in run))}</text>')
    full_w, full_h = 2*PAD+width*CELL_W, 2*PAD+len(rows)*CELL_H
    return '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {full_w} {full_h}" width="{full_w}" height="{full_h}" '
        f'role="img" aria-label={quoteattr(title)}>',
        f'<title>{escape(title)}</title>',
        f'<rect width="{full_w}" height="{full_h}" rx="6" fill="{BACKGROUND}"/>',
        '<g shape-rendering="crispEdges">', *rects, '</g>',
        '<g>', *rules, '</g>',
        f'<g font-family="\'Cascadia Mono\',Consolas,Menlo,\'DejaVu Sans Mono\',\'Liberation Mono\',monospace" '
        f'font-size="{FONT_SIZE}" text-anchor="middle" fill="{FOREGROUND}">', *texts, '</g>',
        '</svg>', ''])


def plain(rows):
    """The frame as `--once` prints it without --color: unlit LED segments (colour 235) are blank there."""
    ghost = colour256(235)
    return ''.join(''.join(' ' if fg == ghost else ch for ch, fg, *_ in cells).rstrip()+'\n' for cells in rows)


def main(frame_path, out_path, title='InferDeck terminal frame'):
    with open(frame_path, encoding='utf-8') as handle:
        rows = parse(handle.read())
    with open(out_path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(plain(rows) if out_path.lower().endswith('.txt') else render(rows, title))
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
