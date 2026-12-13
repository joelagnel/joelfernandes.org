import math
from pathlib import Path

from specdec_svg import *

out = Path(__file__).resolve().parents[1] / 'images/info-surprise'
out.mkdir(parents=True, exist_ok=True)
AMBER = '#c27c0e'


def svg(name, w, h, title, body):
    write_svg(out / name, w, h, title, body)


def face(cx, cy, r, s):
    """Cartoon network head; s in [0, 1] goes from calm to shocked."""
    g = ''
    for dx in (-0.55, 0, 0.55):
        nx, ny = cx + dx * r, cy - r * 1.35
        g += f'<line x1="{cx + dx * r * 0.5:.1f}" y1="{cy - r * 0.85:.1f}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{TEAL}" stroke-width="2"/>'
        g += f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{r * 0.13:.1f}" fill="{LIGHT}" stroke="{TEAL}" stroke-width="2"/>'
    g += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="{TEAL}" stroke-width="2.5"/>'
    er = r * (0.09 + 0.09 * s)
    for side in (-1, 1):
        ex, ey = cx + side * r * 0.36, cy - r * 0.15
        g += f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{er:.1f}" fill="{INK}"/>'
        by = ey - r * (0.25 + 0.2 * s)
        tilt = -side * r * 0.1 * s
        g += (f'<line x1="{ex - r * 0.17:.1f}" y1="{by + tilt:.1f}" x2="{ex + r * 0.17:.1f}" y2="{by - tilt:.1f}" '
              f'stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>')
    my = cy + r * 0.42
    if s < 0.5:
        bend = r * 0.25 * (1 - 2 * s)
        g += (f'<path d="M{cx - r * 0.3:.1f},{my:.1f} Q{cx:.1f},{my + bend:.1f} {cx + r * 0.3:.1f},{my:.1f}" '
              f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-linecap="round"/>')
    else:
        g += f'<ellipse cx="{cx}" cy="{my:.1f}" rx="{r * 0.12 * (0.6 + s):.1f}" ry="{r * 0.18 * s:.1f}" fill="{INK}"/>'
    return g


def cat(cx, cy, r):
    g = ''
    for side in (-1, 1):
        g += (f'<polygon points="{cx + side * r * 0.85:.1f},{cy - r * 0.35:.1f} {cx + side * r * 0.75:.1f},{cy - r * 1.25:.1f} '
              f'{cx + side * r * 0.2:.1f},{cy - r * 0.85:.1f}" fill="#f4c98b" stroke="{INK}" stroke-width="2"/>')
    g += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#f4c98b" stroke="{INK}" stroke-width="2"/>'
    for side in (-1, 1):
        g += f'<ellipse cx="{cx + side * r * 0.38:.1f}" cy="{cy - r * 0.1:.1f}" rx="{r * 0.1:.1f}" ry="{r * 0.17:.1f}" fill="{INK}"/>'
        for k in (-1, 1):
            g += (f'<line x1="{cx + side * r * 0.25:.1f}" y1="{cy + r * 0.3:.1f}" x2="{cx + side * r * 1.15:.1f}" '
                  f'y2="{cy + r * (0.3 + 0.15 * k):.1f}" stroke="{INK}" stroke-width="1.5"/>')
    g += f'<polygon points="{cx - r * 0.1:.1f},{cy + r * 0.15:.1f} {cx + r * 0.1:.1f},{cy + r * 0.15:.1f} {cx:.1f},{cy + r * 0.28:.1f}" fill="#d2637a"/>'
    g += (f'<path d="M{cx - r * 0.2:.1f},{cy + r * 0.42:.1f} Q{cx - r * 0.1:.1f},{cy + r * 0.52:.1f} {cx:.1f},{cy + r * 0.38:.1f} '
          f'Q{cx + r * 0.1:.1f},{cy + r * 0.52:.1f} {cx + r * 0.2:.1f},{cy + r * 0.42:.1f}" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    return g


# 1. Information, entropy and compression.
rows = [('A', .50, '0'), ('B', .25, '10'), ('C', .25, '11')]
b = text(380, 30, 'Likely symbols carry less information and get shorter codes', 17, weight='bold')
for x, lab in ((40, 'symbol'), (110, 'probability'), (390, 'information −log₂ P'), (600, 'code')):
    b += text(x, 66, lab, 13, anchor='start', fill=TEAL, weight='bold')
for i, (sym, p, code) in enumerate(rows):
    y = 84 + i * 62
    bits = -math.log2(p)
    b += box(40, y, 46, 40, sym, fill=LIGHT, weight='bold', size=18)
    b += f'<rect x="110" y="{y + 8}" width="{p * 400:.0f}" height="24" rx="4" fill="{TEAL}"/>'
    b += text(110 + p * 400 + 8, y + 26, f'{p:.0%}', 14, anchor='start')
    b += text(390, y + 26, f'−log₂ {p} = {bits:.0f} bit{"s" if bits > 1 else ""}', 14, anchor='start')
    for k, ch in enumerate(code):
        b += box(600 + k * 44, y + 2, 40, 36, ch, fill=BLUE_L, stroke=BLUE, size=18, weight='bold', fill_text=BLUE)
    b += text(600 + len(code) * 44 + 8, y + 26, f'{len(code)} bit{"s" if len(code) > 1 else ""}', 13, anchor='start', fill=GREY)
b += box(40, 286, 680, 64, '', fill='#fff', stroke=TEAL)
b += text(380, 312, 'Average information per symbol (entropy):', 14, fill=TEAL, weight='bold')
b += text(380, 337, '0.5 × 1 + 0.25 × 2 + 0.25 × 2 = 1.5 bits per symbol', 16, weight='bold')
svg('1-entropy.svg', 760, 370, 'Information, entropy and compression for symbols A, B and C', b)

# 2. Two models, different surprise.
models = [('Model A', (.90, .07, .03), 0.0), ('Model B', (.05, .90, .05), 1.0)]
b = text(380, 30, 'Same cat, two networks, two levels of surprise', 17, weight='bold')
b += cat(380, 105, 42)
b += text(380, 172, 'correct answer: Cat', 13, fill=GREEN, weight='bold')
for i, (name, ps, s) in enumerate(models):
    x0 = 30 + i * 380
    b += arrow(380 + (-1 if i == 0 else 1) * 50, 120, x0 + (240 if i == 0 else 110), 205, GREY, 1.5)
    b += box(x0, 200, 320, 250, '', fill='#fff', stroke=TEAL)
    b += text(x0 + 160, 224, name, 15, weight='bold', fill=TEAL)
    b += face(x0 + 62, 315, 38, s)
    base = 405
    for j, (lab, p) in enumerate(zip(('Cat', 'Dog', 'Bird'), ps)):
        bx = x0 + 135 + j * 60
        c = GREEN if j == 0 else GREY
        b += f'<rect x="{bx}" y="{base - p * 140:.1f}" width="44" height="{p * 140:.1f}" fill="{c}" rx="3"/>'
        b += text(bx + 22, base - p * 140 - 6, f'{p:.0%}', 12)
        b += text(bx + 22, base + 16, lab, 12, weight='bold' if j == 0 else 'normal')
    b += f'<line x1="{x0 + 128}" y1="{base}" x2="{x0 + 310}" y2="{base}" stroke="{INK}"/>'
    loss = -math.log2(ps[0])
    col = GREEN if loss < 1 else RED
    b += text(x0 + 160, 442, f'loss = −log₂({ps[0]}) = {loss:.2f} bits', 14, fill=col, weight='bold')
svg('2-two-models.svg', 760, 470, 'Model A is barely surprised by the cat, Model B is very surprised', b)
print('wrote', sorted(p.name for p in out.iterdir()))
