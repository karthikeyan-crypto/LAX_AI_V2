import os, re, random, shutil, sys
import xml.dom.minidom
path = sys.argv[1] if len(sys.argv) > 1 else 'README.md'
if not os.path.isfile(path):
    sys.exit('README.md not found. Run this from your project folder.')
raw = open(path, encoding='utf-8', newline='').read()
nl = '\r\n' if '\r\n' in raw else '\n'
BLOCK = r'<!-- fx -->.*?<!-- /fx -->(?:\r?\n){2}'
orig = re.sub(BLOCK, '', raw, flags=re.S)  # safe to run twice
art = os.path.join(os.path.dirname(os.path.abspath(path)), 'assets', 'readme')
os.makedirs(art, exist_ok=True)
MONO = "'Cascadia Code','JetBrains Mono',Consolas,Menlo,monospace"
random.seed(7)

def bars(x0, y, n, gap, hmax, w):
    s = ''
    for i in range(n):
        h = random.randint(hmax//4, hmax)
        s += (f'<rect class="bar" x="{x0+i*gap}" y="{y-h/2}" width="{w}" height="{h}" rx="2" '
              f'style="animation-delay:-{random.random()*2:.2f}s"/>')
    return s

grid = ''.join(f'<line x1="600" y1="230" x2="{x}" y2="360"/>' for x in range(-600, 1801, 120))
grid += ''.join(f'<line x1="0" y1="{y}" x2="1200" y2="{y}"/>' for y in (250, 264, 283, 309, 343))

banner = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 360" role="img" aria-label="LAX V2 - Local AI eXperience. Local Voice. Cloud Intelligence.">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d0221"/><stop offset="1" stop-color="#2a0536"/></linearGradient>
<pattern id="scan" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="1" fill="#fff" opacity=".05"/></pattern>
<filter id="glow" x="-30%" y="-50%" width="160%" height="200%"><feGaussianBlur stdDeviation="7" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>
<style>
text{{font-family:{MONO};text-anchor:middle}}
.t{{font-size:112px;font-weight:800;letter-spacing:12px}}
.bar{{fill:#ff2bd6;transform-box:fill-box;transform-origin:center;animation:eq 1.4s ease-in-out infinite alternate}}
.c{{fill:#2de2e6;opacity:.8;animation:gl 3.6s steps(1) infinite}}
.m{{fill:#ff2bd6;opacity:.8;animation:gl 3.6s steps(1) infinite reverse}}
.frame{{stroke-dasharray:180 90;animation:run 6s linear infinite}}
@keyframes eq{{from{{transform:scaleY(.25)}}to{{transform:scaleY(1)}}}}
@keyframes gl{{0%,100%{{transform:translate(-3px,0)}}88%{{transform:translate(-14px,3px)}}92%{{transform:translate(10px,-3px)}}96%{{transform:translate(-3px,0)}}}}
@keyframes run{{to{{stroke-dashoffset:-540}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>
<rect width="1200" height="360" rx="14" fill="url(#bg)"/>
<g stroke="#ff2bd6" stroke-width="1" opacity=".35">{grid}</g>
<g filter="url(#glow)">
<text class="t c" x="600" y="142">LAX V2</text>
<text class="t m" x="606" y="142">LAX V2</text>
<text class="t" x="603" y="142" fill="#ffe6fa">LAX V2</text>
</g>
<text x="600" y="190" font-size="30" fill="#ff8be6" letter-spacing="5">Local AI eXperience</text>
<text x="600" y="330" font-size="22" fill="#fff" letter-spacing="3">Local Voice. Cloud Intelligence.</text>
<g filter="url(#glow)">{bars(60,120,14,16,100,6)}{bars(925,120,14,16,100,6)}</g>
<rect width="1200" height="360" rx="14" fill="url(#scan)"/>
<rect class="frame" x="8" y="8" width="1184" height="344" rx="10" fill="none" stroke="#ff2bd6" stroke-width="3" filter="url(#glow)"/>
</svg>'''

divider = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 24">
<style>.p{stroke-dasharray:120 1080;animation:r 4s linear infinite}@keyframes r{to{stroke-dashoffset:-1200}}@media (prefers-reduced-motion:reduce){.p{animation:none}}</style>
<path d="M0 12H470l12-7 14 14 16-18 18 22 16-20 14 14 12-5H730l20 0H1200" fill="none" stroke="#ff2bd6" stroke-width="2" opacity=".55"/>
<path class="p" pathLength="1200" d="M0 12H470l12-7 14 14 16-18 18 22 16-20 14 14 12-5H1200" fill="none" stroke="#ff2bd6" stroke-width="4" stroke-linecap="round"/>
</svg>'''

footer = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 90">
<style>.bar{{fill:#ff2bd6;transform-box:fill-box;transform-origin:center;animation:eq 1.2s ease-in-out infinite alternate}}@keyframes eq{{from{{transform:scaleY(.2)}}to{{transform:scaleY(1)}}}}@media (prefers-reduced-motion:reduce){{.bar{{animation:none}}}}</style>
<rect width="1200" height="90" rx="12" fill="#0d0221"/>{bars(30,45,72,16,66,7)}
</svg>'''

for name, svg in (('banner',banner),('divider',divider),('footer',footer)):
    xml.dom.minidom.parseString(svg)
    open(f'{art}/{name}.svg','w',encoding='utf-8').write(svg)

def fx(html): return f'<!-- fx -->{nl}{html}{nl}<!-- /fx -->{nl}{nl}'
def img(n, alt=''): return f'<p align="center"><img src="assets/readme/{n}.svg" alt="{alt}" width="100%"></p>'

lines, res, fence, n = orig.splitlines(keepends=True), [], False, 0
res.append(fx(img('banner','LAX V2 cyberpunk banner')))
for line in lines:
    if line.startswith('```'): fence = not fence
    if not fence and line.startswith('## '):
        res.append(fx(img('divider'))); n += 1
    res.append(line)
new = ''.join(res)
if not new.endswith(nl): new += nl
new += fx(img('footer'))
if re.sub(BLOCK, '', new, flags=re.S) not in (orig, orig + nl):
    sys.exit('Stopped: text would change, README.md left untouched.')
if not os.path.exists(path + '.bak'):
    shutil.copy(path, path + '.bak')
open(path, 'w', encoding='utf-8', newline='').write(new)
print(f'Done: banner, {n} dividers, footer. Original saved as {path}.bak')
