from pathlib import Path
from html import escape
out=Path(__file__).resolve().parents[1]/'images/two-speed-columns'
rows=[('Weights (W₁, W₂)','Speed contribution'),('(0, 0)','0 + 0 = 0'),('(1, −1.61)','80.5 − 80.5 = 0'),('(−100, 161)','−8050 + 8050 = 0')]
def txt(x,y,s,size,anchor='start'):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(s)}</text>'
body=txt(173,23,'One crash: 50 mph, or 80.5 km/h',17,'middle')
for i,(left,right) in enumerate(rows):
    y=35+i*30
    body+=f'<rect x="6" y="{y}" width="334" height="28" rx="4" fill="{["#d6ebe9","#fff"][i%2]}"/>'
    body+=txt(17,y+20,left,15)+txt(157,y+20,right,15)
(out/'speed.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="346" height="159" viewBox="0 0 346 159" font-family="sans-serif" fill="#23394a"><title>Three coefficient pairs give zero contribution from speed</title><rect width="346" height="159" rx="6" fill="#f1f5f7"/>'+body+'</svg>')
