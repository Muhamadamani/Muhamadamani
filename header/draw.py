"""Draws the optimised wings as an animated dragonfly (light and dark SVG).

The animation replays the optimiser: each frame is a later iteration.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label, zoom
from skimage.measure import find_contours
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely import affinity
from optimise_wing import outline, FRAMES
W, H = 1200, 500
# one gradient from body to wing tip; stiffer material is slightly stronger in tone
THEMES = {
 "dark":  dict(stops=("#8b5cff","#b08cff","#bcb6ff","#9fe3ee","#7dffd6"), body="#c9b3ff", toward="#0d1117", film=.13),
 "light": dict(stops=("#5a1fe0","#7c4dff","#7a7cf0","#2fa9c4","#06b48c"), body="#4a17c4", toward="#ffffff", film=.10),
}
TONE = dict(soft=.07, mid=.04, stiff=0)       # how far each material fades to the background
def blend(a, b, t):
    h = lambda c: np.array([int(c[i:i+2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple(np.round(h(a)*(1-t) + h(b)*t).astype(int))
def contour(f, origin, cell, level=.5):
    d = []
    for c in find_contours(f, level):
        c = np.array(LineString(c).simplify(.3).coords) if len(c) > 3 else c
        if len(c) < 4 or Polygon(c).area < 34: continue
        q = np.array(origin) + ((c+.5)/3 - 2.5+.5)*cell
        d.append("M"+"L".join(f"{a:.1f} {b:.1f}" for a, b in q[:-1])+"Z")
    return "".join(d)
frames = [[] for _ in FRAMES]
for name in ("fore", "hind"):
    z = np.load(name+".npz")
    for k, (r, a, b) in enumerate(z["frames"]):
        # material fields are only meaningful inside solid: weight by density
        g = lambda f: zoom(gaussian_filter(f, .8), 3, order=3, grid_mode=True, mode="grid-constant")
        w = gaussian_filter(r, 1.2)+1e-3; A = gaussian_filter(r*a, 1.2)/w; Bm = gaussian_filter(r*a*b, 1.2)/w
        root = int(14/float(z['cell'])); A[:root] = Bm[:root] = 1   # clamped cells carry no strain
        R, A, Bm = g(r), g(A), g(Bm)
        if k == len(FRAMES)-1:                     # drop specks not connected to the wing
            lab, _ = label(R > .46); R = np.where(lab == np.bincount(lab[lab > 0]).argmax(), R, np.minimum(R, .2))
        o, c = z["origin"], float(z["cell"])
        frames[k].append((contour(R,o,c,.46), contour(np.minimum(R,A),o,c), contour(np.minimum(R,Bm),o,c)))
def ln(ring): return "M"+"L".join(f"{x:.1f} {y:.1f}" for x, y in ring.simplify(.15).coords[:-1])+"Z"
def rings(g, gap=3.3):
    out, k = [], 0
    while True:
        q = g.buffer(-.8-k*gap)
        if q.is_empty: return "".join(out)
        for p in getattr(q, "geoms", [q]):
            out += [ln(r) for r in (p.exterior, *p.interiors) if r.length > 5]
        k += 1
E = lambda x, y, rx, ry, a=0: affinity.rotate(affinity.scale(Point(x, y).buffer(1, 32), rx, ry), a)
thorax = unary_union([E(600,162,19,27), E(600,196,17,25)]).buffer(3).buffer(-3)
parts = [thorax, E(589,124,12.5,15,28), E(611,124,12.5,15,-28)]
y, ang = 224., 0.
for k, (h, r) in enumerate(zip((19,23,26,27,27,25,22,19,15), (11,9,8,7.8,8.2,9.4,10.8,10,7))):
    cx = 600 + .0011*(y-224)**2 * -.55
    seg = Polygon([(cx-r*.8,y),(cx+r*.8,y),(cx+r,y+h-2),(cx-r,y+h-2)]).buffer(-1.5).buffer(1.5)
    parts.append(affinity.rotate(seg, .0011*(y-224)*1.1*57.3*.5)); y += h
body = "".join(f'<path class="b" pathLength="1" style="animation-delay:{.1+k*.09:.2f}s" d="{rings(p)}"/>' for k, p in enumerate(parts))
films = "".join(f'<path d="{ln(outline(n).exterior)}"/>' for n in ("fore", "hind"))
T0, DT = 1.0, .62
def make(th):
    c = THEMES[th]; defs = ""
    for k, t in TONE.items():
        stops = "".join(f'<stop offset="{o}" stop-color="{blend(q, c["toward"], t)}"/>' for o, q in zip((0, .25, .5, .76, 1), c["stops"]))
        defs += f'<radialGradient id="{k}" gradientUnits="userSpaceOnUse" cx="600" cy="190" r="575">{stops}</radialGradient>'
    fr = ""
    for k, f in enumerate(frames):
        last = k == len(frames)-1
        st = f"animation-delay:{T0+k*DT:.2f}s"
        fr += f'<g class="{"z" if last else "k"}" style="{st}">' + "".join(
            f'<path fill="url(#{m})" d="{"".join(w[i] for w in f)}"/>' for i, m in enumerate(("soft","mid","stiff"))) + "</g>"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">Dragonfly</title><desc id="d">A dragonfly whose wing veins are the result of a multimaterial topology optimisation.</desc>
<style>
.k{{opacity:0;animation:k {DT*1.5:.2f}s linear}}@keyframes k{{0%{{opacity:0}}33%,67%{{opacity:1}}to{{opacity:0}}}}
.z{{animation:z .5s ease-out backwards}}@keyframes z{{from{{opacity:0}}}}
.b{{stroke-dasharray:1 1;animation:b 1.1s ease-in-out backwards}}@keyframes b{{from{{stroke-dashoffset:1;opacity:0}}1%{{opacity:1}}}}
.m{{animation:m 9s ease-in-out 5s infinite}}@keyframes m{{0%,to{{fill-opacity:{c["film"]}}}50%{{fill-opacity:{c["film"]*2.2:.2f}}}}}
@media (prefers-reduced-motion:reduce){{.k,.z,.b,.m{{animation:none}}}}
</style>
<defs>{defs}<g id="w" fill-rule="evenodd"><g class="m" fill="url(#soft)" fill-opacity="{c["film"]}">{films}</g>{fr}</g></defs>
<g transform="translate(0 38) rotate(-6 600 200) translate(600 200) scale(1.0) translate(-600 -200)">
<use href="#w"/><g transform="matrix(-1 0 0 1 {W} 0)"><use href="#w"/></g>
<g fill="none" stroke="{c["body"]}" stroke-width="1.7" stroke-linejoin="round">{body}</g></g></svg>'''
for th in THEMES:
    s = make(th); open(f"header-{th}.svg", "w").write(s)
print(len(s)//1024, "kB")
