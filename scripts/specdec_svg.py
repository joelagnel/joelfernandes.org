from html import escape

INK, TEAL, LIGHT, BG = '#23394a', '#397674', '#d6ebe9', '#f1f5f7'
GREEN, GREEN_L = '#2e7d4f', '#d4efdf'
BLUE, BLUE_L = '#2f6fb3', '#dbe8f7'
RED, GREY = '#b5452f', '#8a97a3'

DEFS = ('<defs>'
        + ''.join(f'<marker id="a{n}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                  f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                  for n, c in (('i', INK), ('r', RED), ('g', GREEN), ('b', BLUE), ('t', TEAL), ('y', GREY)))
        + '</defs>')
MARK = {INK: 'i', RED: 'r', GREEN: 'g', BLUE: 'b', TEAL: 't', GREY: 'y'}


def text(x, y, s, size=14, anchor='middle', weight='normal', fill=INK, italic=False):
    st = ' font-style="italic"' if italic else ''
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}"{st}>{escape(s)}</text>')


def box(x, y, w, h, label='', fill='#fff', stroke=INK, size=14, dash=False, weight='normal', fill_text=INK):
    d = ' stroke-dasharray="5 4"' if dash else ''
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{d}/>'
    if label:
        lines = label.split('\n')
        y0 = y + h / 2 - (len(lines) - 1) * size * 0.6 + size * 0.35
        for i, ln in enumerate(lines):
            s += text(x + w / 2, y0 + i * size * 1.2, ln, size, weight=weight, fill=fill_text)
    return s


def arrow(x1, y1, x2, y2, color=INK, width=1.5, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ''
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d} '
            f'marker-end="url(#a{MARK[color]})"/>')


def path(d, color=INK, width=1.5, dash=False, end=True):
    da = ' stroke-dasharray="5 4"' if dash else ''
    m = f' marker-end="url(#a{MARK[color]})"' if end else ''
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da}{m}/>'


def bars(x, y, w, h, values, hi=None, color=TEAL, hi_color=None):
    n = len(values)
    bw = w / n
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fff" stroke="{GREY}" stroke-width="1"/>'
    for i, v in enumerate(values):
        c = (hi_color or RED) if i == hi else color
        bh = v * (h - 4)
        s += f'<rect x="{x + i * bw + 1.5:.1f}" y="{y + h - 2 - bh:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{c}"/>'
    return s


def write_svg(dest, w, h, title, body):
    dest.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="sans-serif"><title>{escape(title)}</title>{DEFS}'
        f'<rect width="{w}" height="{h}" rx="8" fill="{BG}"/>{body}</svg>\n')
