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
T0, DT = 1.0, .62

# flight, as (share of the loop, x, y, bank): hover, dart out of the top, return from below, rest
LOOP, FLY0, UP, DOWN = 16, 6, .10, .80
ROUTE = [(0,0,0,0), (.10,0,0,0), (.17,-20,-16,-4), (.28,-95,14,-11), (.40,85,-18,12), (.50,20,26,3), (.60,45,-600,7),
         (.6001,-45,640,7), (.70,0,-20,-3), (.76,-8,8,2), (.80,0,0,0), (1,0,0,0)]
def flight():
    k = "@keyframes fly{" + "".join(f"{100*t:.4g}%{{transform:translate({x}px,{y}px) rotate({a}deg)}}" for t, x, y, a in ROUTE) + "}"
    n = 2*round((DOWN-UP)*LOOP*4.5/2)*2          # half beats, 4.5 beats per second
    for name, odd in (("fore", 1), ("hind", 0)):   # the wing pairs beat out of phase
        k += f"@keyframes {name}{{0%{{transform:none}}"
        for i in range(n+1):
            v = 1 if i in (0, n) else (.66 if i % 2 == odd else 1.02)
            k += f"{100*(UP+(DOWN-UP)*i/n):.2f}%{{transform:scaleX({v})}}"
        k += "to{transform:none}}"
    return k
def make(th):
    c = THEMES[th]; defs = ""
    for k, t in TONE.items():
        stops = "".join(f'<stop offset="{o}" stop-color="{blend(q, c["toward"], t)}"/>' for o, q in zip((0, .25, .5, .76, 1), c["stops"]))
        defs += f'<radialGradient id="{k}" gradientUnits="userSpaceOnUse" cx="600" cy="190" r="575">{stops}</radialGradient>'
    wings = ""
    for w, name in enumerate(("fore", "hind")):
        fr = ""
        for k, f in enumerate(frames):
            fr += f'<g class="{"z" if k == len(frames)-1 else "k"}" style="animation-delay:{T0+k*DT:.2f}s">' + "".join(
                f'<path fill="url(#{m})" d="{f[w][i]}"/>' for i, m in enumerate(("soft","mid","stiff"))) + "</g>"
        film = ln(outline(name).exterior)
        defs += f'<g id="{name}" fill-rule="evenodd"><path class="m" fill="url(#soft)" fill-opacity="{c["film"]}" d="{film}"/>{fr}</g>'
        u = f'<use href="#{name}"/>'
        wings += f'<g class="w {name}">{u}<g transform="matrix(-1 0 0 1 {W} 0)">{u}</g></g>'
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">Dragonfly</title><desc id="d">A dragonfly whose wing veins are the result of a multimaterial topology optimisation.</desc>
<style>
.k{{opacity:0;animation:k {DT*1.5:.2f}s linear}}@keyframes k{{0%{{opacity:0}}33%,67%{{opacity:1}}to{{opacity:0}}}}
.z{{animation:z .5s ease-out backwards}}@keyframes z{{from{{opacity:0}}}}
.b{{stroke-dasharray:1 1;animation:b 1.1s ease-in-out backwards}}@keyframes b{{from{{stroke-dashoffset:1;opacity:0}}1%{{opacity:1}}}}
.m{{animation:m 9s ease-in-out 5s infinite}}@keyframes m{{0%,to{{fill-opacity:{c["film"]}}}50%{{fill-opacity:{c["film"]*2.2:.2f}}}}}
{flight()}
.fly{{transform-origin:600px 240px;animation:fly {LOOP}s cubic-bezier(.45,0,.4,1) {FLY0}s infinite}}
.w{{transform-origin:600px 0}}
.fore{{animation:fore {LOOP}s ease-in-out {FLY0}s infinite}}.hind{{animation:hind {LOOP}s ease-in-out {FLY0}s infinite}}
@media (prefers-reduced-motion:reduce){{.k,.z,.b,.m,.w,.fly{{animation:none}}}}
</style>
<defs>{defs}</defs>
<g class="fly"><g transform="translate(0 38) rotate(-6 600 200) translate(600 200) scale(.94) translate(-600 -200)">
{wings}
<g fill="none" stroke="{c["body"]}" stroke-width="1.7" stroke-linejoin="round">{body}</g></g></g></svg>'''
for th in THEMES:
    s = make(th); open(f"header-{th}.svg", "w").write(s)
print(len(s)//1024, "kB")
