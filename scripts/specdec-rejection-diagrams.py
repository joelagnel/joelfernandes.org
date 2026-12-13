from pathlib import Path

from specdec_svg import *

out = Path(__file__).resolve().parents[1] / 'images/specdec-rejection'
out.mkdir(parents=True, exist_ok=True)


def svg(name, w, h, title, body):
    write_svg(out / name, w, h, title, body)


def bar(x, base, h, w, fill, stroke=None, dash=False):
    st = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ''
    d = ' stroke-dasharray="4 3"' if dash else ''
    return f'<rect x="{x}" y="{base - h}" width="{w}" height="{h}" fill="{fill}"{st}{d}/>'


# 1. Decision flow for one draft token.
b = text(380, 28, 'Checking one draft token x', 17, weight='bold')
b += box(250, 48, 260, 40, 'draft model samples x from q', fill=LIGHT, size=13)
b += arrow(380, 88, 380, 108)
b += box(200, 110, 360, 44, 'r = min(1, p(x) / q(x))\ndraw u uniformly from 0 to 1', size=13)
b += arrow(380, 154, 380, 176)
b += f'<polygon points="380,178 470,212 380,246 290,212" fill="#fff" stroke="{INK}" stroke-width="1.5"/>'
b += text(380, 217, 'u < r ?', 14, weight='bold')
b += arrow(290, 212, 196, 212, GREEN, 2)
b += text(243, 204, 'yes', 13, fill=GREEN, weight='bold')
b += box(30, 186, 164, 52, 'accept x\ncheck next draft token', fill=GREEN_L, stroke=GREEN, size=13, fill_text=GREEN)
b += arrow(470, 212, 564, 212, RED, 2)
b += text(517, 204, 'no', 13, fill=RED, weight='bold')
b += box(566, 180, 170, 64, 'reject x', fill='#f6dcd5', stroke=RED, size=14, weight='bold', fill_text=RED)
b += arrow(651, 244, 651, 274, RED)
b += box(520, 276, 230, 58, 'sample replacement from\nmax(0, p − q), normalized\ndiscard later draft tokens', size=12)
b += text(112, 262, 'all drafts accepted:', 12, fill=GREY, italic=True)
b += text(112, 278, 'sample a bonus token', 12, fill=GREY, italic=True)
svg('1-flow.svg', 760, 350, 'Accept or reject one draft token', b)

# 2. Where probability goes in the three-token example.
toks = [('France', .8, .6), ('Germany', .1, .3), ('Spain', .1, .1)]
S, BASE, W = 300, 330, 52
b = text(380, 28, 'Rejected probability moves to under-proposed tokens', 17, weight='bold')
for i, (t, q, p) in enumerate(toks):
    x0 = 50 + i * 240
    kept = min(p, q)
    b += bar(x0, BASE, q * S, W, '#fff', GREY, dash=True)
    b += bar(x0, BASE, kept * S, W, GREEN_L, GREEN)
    if q > p:
        b += bar(x0, BASE - kept * S, (q - p) * S, W, '#f6dcd5', RED, dash=True)
        b += text(x0 + W / 2, BASE - q * S + 26, 'rejected', 10, fill=RED, weight='bold')
        b += text(x0 + W / 2, BASE - q * S + 42, f'{q - p:.1f}', 11, fill=RED, weight='bold')
    b += text(x0 + W / 2, BASE - q * S - 8, f'q {q:.1f}', 12, fill=GREY)
    b += bar(x0 + 56, BASE, p * S, W, LIGHT, TEAL)
    b += text(x0 + 56 + W / 2, BASE - p * S - 8, f'p {p:.1f}', 12, fill=TEAL)
    b += bar(x0 + 112, BASE, kept * S, W, GREEN_L, GREEN)
    if p > q:
        b += bar(x0 + 112, BASE - kept * S, (p - q) * S, W, BLUE_L, BLUE)
    b += text(x0 + 112 + W / 2, BASE - p * S - 8, f'out {p:.1f}', 12, weight='bold')
    b += f'<line x1="{x0 - 8}" y1="{BASE}" x2="{x0 + 166}" y2="{BASE}" stroke="{INK}"/>'
    b += text(x0 + 79, BASE + 22, t, 14, weight='bold')
    for dx, lab in ((0, 'draft'), (56, 'target'), (112, 'output')):
        b += text(x0 + dx + W / 2, BASE + 40, lab, 11, fill=GREY)
b += path(f'M{50 + W},{BASE - 0.72 * S} C300,40 540,120 {290 + 112 + W + 2},{BASE - 0.2 * S}', RED, 2)
legend = [(GREEN_L, GREEN, 'kept: proposed and accepted'), ('#f6dcd5', RED, 'rejected'), (BLUE_L, BLUE, 'replacement from the residual')]
for i, (f, s, lab) in enumerate(legend):
    lx = 60 + i * 230
    b += f'<rect x="{lx}" y="398" width="16" height="14" fill="{f}" stroke="{s}"/>' + text(lx + 22, 410, lab, 12, anchor='start')
svg('2-mass.svg', 760, 430, 'Rejected probability from France becomes Germany replacements', b)

# 3. Greedy vs top-2 vs full sampling for a near tie.
modes = [('Greedy (k = 1)', (0, 1, 0), '0%'),
         ('Top-2', (.45 / .95, .50 / .95, 0), '≈ 59%'),
         ('Full sampling', (.45, .50, .05), '≈ 56%')]
names = ['France', 'Germany', 'Spain']
S, BASE, W = 170, 270, 48
b = text(380, 28, 'Target distribution and acceptance of draft token France (q = 0.8)', 16, weight='bold')
for i, (mode, ps, acc) in enumerate(modes):
    x0 = 40 + i * 245
    b += text(x0 + 87, 60, mode, 14, weight='bold', fill=TEAL)
    for j, (n, pv) in enumerate(zip(names, ps)):
        bx = x0 + j * 62
        fill, stroke = (BLUE_L, BLUE) if j == 0 else (LIGHT, TEAL)
        if pv:
            b += bar(bx, BASE, pv * S, W, fill, stroke)
        b += text(bx + W / 2, BASE - pv * S - 6, f'{pv:.2f}', 11, fill=INK)
        b += text(bx + W / 2, BASE + 18, n, 11)
    b += f'<line x1="{x0 - 6}" y1="{BASE}" x2="{x0 + 180}" y2="{BASE}" stroke="{INK}"/>'
    b += box(x0 + 12, BASE + 32, 150, 32, f'France accepted {acc}', fill=GREEN_L if acc != '0%' else '#f6dcd5',
             stroke=GREEN if acc != '0%' else RED, size=12, weight='bold', fill_text=GREEN if acc != '0%' else RED)
svg('3-topk.svg', 760, 350, 'Acceptance of a near-tie draft token under greedy, top-2 and full sampling', b)
print('wrote', sorted(p.name for p in out.iterdir()))
