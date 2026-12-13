from html import escape
from pathlib import Path

out = Path(__file__).resolve().parents[1] / 'images/specdec-verify'
out.mkdir(parents=True, exist_ok=True)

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


def svg(name, w, h, title, body):
    (out / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="sans-serif"><title>{escape(title)}</title>{DEFS}'
        f'<rect width="{w}" height="{h}" rx="8" fill="{BG}"/>{body}</svg>\n')


# 1. Normal autoregressive decoding: three dependent passes.
b = text(380, 28, 'Normal decoding: one target forward pass per token', 17, weight='bold')
steps = [('of', 'France'), ('France', 'is'), ('is', 'Paris')]
for i, (inp, outp) in enumerate(steps):
    x = 40 + i * 245
    b += text(x + 90, 60, f'Pass {i + 1}', 14, weight='bold', fill=TEAL)
    b += box(x + 40, 72, 100, 32, outp, fill=LIGHT, weight='bold')
    b += arrow(x + 90, 140, x + 90, 106)
    b += box(x + 15, 140, 150, 34, 'unembed + softmax\n+ sample', size=12)
    b += arrow(x + 90, 200, x + 90, 176)
    b += text(x + 84, 193, f'"{inp}" residual', 11, anchor='end', fill=GREY, italic=True)
    b += box(x, 200, 180, 70, 'Target transformer\n(all layers)', fill='#fff', stroke=TEAL)
    b += arrow(x + 90, 316, x + 90, 272)
    b += box(x + 40, 316, 100, 32, inp, weight='bold')
    if i < 2:
        nx = x + 245
        b += path(f'M{x + 142},{88} C{x + 215},{88} {x + 200},{332} {nx + 38},{332}', RED, 2)
b += text(380, 382, 'Red arrows: each pass must wait for the token sampled by the previous pass', 13, fill=RED)
svg('1-autoregressive.svg', 760, 400, 'Normal decoding needs one forward pass per token', b)

# 2. "of" is generated but not yet processed.
b = text(380, 28, 'Previous target pass: "of" is sampled but not processed', 17, weight='bold')
b += text(110, 64, 'KV cache', 14, weight='bold', fill=TEAL)
b += box(40, 74, 65, 34, 'The', fill=LIGHT)
b += box(115, 74, 65, 34, 'capital', fill=LIGHT, size=13, dash=True)
b += text(72, 126, 'cached earlier', 11, fill=GREY, italic=True)
b += text(147, 126, 'written now', 11, fill=GREY, italic=True)
b += path('M72,134 C72,225 180,232 258,232', TEAL, 1.5, dash=True)
b += text(70, 212, 'attention reads', 11, anchor='start', fill=TEAL)
b += path('M300,195 C280,120 230,91 182,91', TEAL, 1.5)
b += text(238, 120, 'writes KV', 11, anchor='end', fill=TEAL)
b += box(260, 195, 200, 70, 'Target transformer\n(all layers)', stroke=TEAL)
b += arrow(360, 316, 360, 267)
b += box(310, 316, 100, 32, 'capital', weight='bold')
b += text(360, 370, 'input of this pass', 12, fill=GREY, italic=True)
b += arrow(360, 195, 360, 150)
b += box(285, 114, 150, 34, 'unembed + softmax\n+ sample', size=12)
b += arrow(437, 131, 545, 131)
b += box(548, 100, 170, 140, '', fill='#fff', stroke=RED, dash=True)
b += box(583, 114, 100, 34, 'of', fill=LIGHT, weight='bold')
b += text(633, 178, 'Generated but', 13, fill=RED, weight='bold')
b += text(633, 196, 'not yet processed', 13, fill=RED, weight='bold')
b += text(633, 220, 'no residual stream, no KV', 11, fill=GREY, italic=True)
svg('2-not-yet-processed.svg', 760, 390, '"of" has been sampled but has not passed through the target model', b)

# 3. One parallel verification pass.
toks = ['of', 'France', 'is', 'Paris']
dists = [[.08, .70, .06, .05, .04, .07], [.05, .06, .62, .10, .08, .09],
         [.06, .05, .07, .66, .09, .07], [.07, .06, .05, .08, .64, .10]]
xs = [110 + i * 140 for i in range(4)]
b = text(380, 28, 'Verification: four positions in one target forward pass', 17, weight='bold')
for i, (t, x) in enumerate(zip(toks, xs)):
    b += box(x - 50, 545, 100, 32, t, fill=LIGHT if i else '#fff', weight='bold')
    b += arrow(x, 545, x, 512)
    b += arrow(x, 350, x, 318)
    b += f'<rect x="{x - 14}" y="264" width="28" height="52" rx="3" fill="{BLUE_L}" stroke="{BLUE}"/>'
    b += text(x, 295, 'h' + str(i + 1), 12, fill=BLUE, weight='bold')
    b += arrow(x, 264, x, 230, BLUE)
    b += arrow(x, 194, x, 146, BLUE)
    b += bars(x - 50, 84, 100, 60, dists[i])
    b += text(x, 74, f'at "{t}"', 12, fill=GREY, italic=True)
b += box(40, 350, 560, 160, '', stroke=TEAL)
b += text(320, 374, 'Target transformer (all layers, one shared set of weights)', 14, fill=TEAL, weight='bold')
b += text(320, 396, 'causal attention: each position reads itself and earlier positions only', 12, fill=TEAL)
for j in range(4):
    for i in range(j):
        b += path(f'M{xs[i] + 8},494 Q{(xs[i] + xs[j]) / 2},{494 - 34 * (j - i)} {xs[j] - 8},494', TEAL, 1.2)
b += box(50, 196, 540, 32, 'same unembedding matrix: [4,096 × 128,000]', fill=BLUE_L, stroke=BLUE, size=13, fill_text=BLUE)
for y, s in ((100, 'four next-token'), (116, 'distributions'), (132, '[4 × 128,000]')):
    b += text(618, y, s, 13, anchor='start', fill=BLUE)
for y, s in ((274, 'h1 to h4: final'), (290, 'residual streams'), (306, '[4 × 4,096]')):
    b += text(618, y, s, 13, anchor='start', fill=BLUE)
b += f'<rect x="618" y="548" width="16" height="14" rx="3" fill="{LIGHT}" stroke="{INK}"/>' + text(640, 560, 'draft token', 12, anchor='start')
svg('3-parallel-pass.svg', 760, 600, 'One verification pass produces four next-token distributions', b)

# 4. The one-token offset.
rows = [('of', 'France', '80%', '60%', 'accept with 0.60 / 0.80 = 75%'),
        ('France', 'is', '90%', '95%', 'accept with probability 1'),
        ('is', 'Paris', '70%', '85%', 'accept with probability 1')]
b = text(380, 28, 'Each position\'s distribution checks the next draft token', 17, weight='bold')
b += text(120, 62, 'distribution at position', 13, fill=TEAL, weight='bold')
b += text(300, 62, 'draft token checked', 13, fill=TEAL, weight='bold')
b += text(560, 62, 'draft prob. vs target prob.', 13, fill=TEAL, weight='bold')
for i, (src, dst, q, p, verdict) in enumerate(rows):
    y = 80 + i * 70
    b += box(70, y, 100, 32, src, weight='bold')
    b += box(250, y + 35, 100, 32, dst, fill=LIGHT, weight='bold')
    b += arrow(172, y + 16, 248, y + 50, RED, 2)
    b += text(560, y + 50, f'{dst}: draft {q}, target {p}', 13)
    b += text(560, y + 67, verdict, 12, fill=GREEN, weight='bold')
b += box(70, 290, 100, 32, 'Paris', weight='bold')
b += arrow(172, 306, 248, 340, GREY, 2, dash=True)
b += box(250, 325, 100, 32, '(none)', fill='#fff', stroke=GREY, dash=True, fill_text=GREY)
b += text(560, 345, 'no draft token left to check: see the bonus token', 12, fill=GREY, italic=True)
svg('4-offset.svg', 760, 380, 'The one-token offset between a position and the token it verifies', b)

# 5. The bonus token.
b = text(380, 28, 'All drafts accepted: the distribution at "Paris" gives a bonus token', 17, weight='bold')
b += text(60, 72, 'this pass', 13, anchor='start', fill=TEAL, weight='bold')
for i, t in enumerate(toks):
    x = 60 + i * 130
    acc = i > 0
    b += box(x, 84, 110, 34, t, fill=GREEN_L if acc else '#fff', stroke=GREEN if acc else INK, weight='bold')
    if acc:
        b += text(x + 55, 136, 'accepted', 12, fill=GREEN, weight='bold')
b += text(115, 136, 'processed input', 12, fill=GREY, italic=True)
b += arrow(562, 101, 598, 101, BLUE, 2)
b += bars(600, 72, 100, 56, [.07, .06, .05, .08, .64, .10], hi=4, hi_color=BLUE)
b += text(650, 64, 'distribution at "Paris"', 11, fill=GREY, italic=True)
b += arrow(650, 130, 650, 166, BLUE, 2)
b += text(658, 153, 'sample', 12, anchor='start', fill=BLUE)
b += box(600, 168, 100, 34, '"."', fill=BLUE_L, stroke=BLUE, size=20, weight='bold', fill_text=BLUE)
b += text(650, 220, 'bonus token', 12, fill=BLUE, weight='bold')
b += text(60, 326, 'next verification pass', 13, anchor='start', fill=TEAL, weight='bold')
nxt = ['.', 'draft 1', 'draft 2', 'draft 3']
for i, t in enumerate(nxt):
    x = 60 + i * 130
    if i == 0:
        b += box(x, 270, 110, 34, '"."', fill=BLUE_L, stroke=BLUE, size=20, weight='bold', fill_text=BLUE)
    else:
        b += box(x, 270, 110, 34, t, fill=LIGHT, dash=True)
b += path('M598,190 C400,190 200,215 172,266', BLUE, 2)
b += text(60, 362, 'Four new tokens from one target pass: France, is, Paris, and the bonus "."', 13, anchor='start')
svg('5-bonus.svg', 760, 382, 'The bonus token becomes the first input of the next verification pass', b)

# 6. Timeline comparison (illustrative widths).
b = text(380, 28, 'Time to produce four tokens (illustrative, not measured)', 17, weight='bold')
b += text(40, 66, 'Normal decoding', 14, anchor='start', weight='bold')
for i in range(4):
    x = 40 + i * 165
    b += box(x, 78, 155, 44, f'target pass {i + 1}\nreads all weights', fill='#fff', stroke=TEAL, size=12)
b += text(40, 146, '4 passes, weights read 4 times, 1 token each', 12, anchor='start', fill=GREY, italic=True)
b += text(40, 186, 'Speculative decoding', 14, anchor='start', weight='bold')
for i in range(3):
    x = 40 + i * 52
    b += box(x, 198, 46, 44, f'd{i + 1}', fill=LIGHT, size=12)
b += box(196, 198, 190, 44, 'verification pass\nreads weights once', fill=BLUE_L, stroke=BLUE, size=12, fill_text=BLUE)
b += text(40, 266, 'd1 to d3: small draft model passes', 12, anchor='start', fill=GREY, italic=True)
b += text(400, 216, 'weights reused for 4 positions,', 12, anchor='start', fill=BLUE)
b += text(400, 234, 'up to 4 tokens', 12, anchor='start', fill=BLUE)
b += f'<line x1="386" y1="190" x2="386" y2="300" stroke="{GREEN}" stroke-width="1.5" stroke-dasharray="4 4"/>'
b += f'<line x1="700" y1="70" x2="700" y2="300" stroke="{RED}" stroke-width="1.5" stroke-dasharray="4 4"/>'
b += arrow(392, 316, 694, 316, GREEN, 2)
b += text(543, 336, 'time saved if all drafts are accepted', 13, fill=GREEN, weight='bold')
svg('6-timeline.svg', 760, 360, 'Four sequential target passes versus draft passes plus one verification pass', b)
print('wrote', sorted(p.name for p in out.iterdir()))
