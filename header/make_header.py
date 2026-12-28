"""Generates the profile header.

The name is the load. A 2D topology optimisation (SIMP, minimum compliance)
grows the stiffest structure, for a fixed amount of material, that carries the weight of the letters to
the ground. The result is drawn as continuous fibres that follow the principal
stress directions: one colour in compression, the other in tension.

    pip install numpy scipy shapely fonttools matplotlib
    python make_header.py
"""
import os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
from shapely import affinity

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "/System/Library/Fonts/Supplemental/Arial Black.ttf"
NAME = "Mo Amani"
W, H = 1200, 430                 # canvas, px
BASE, GROUND = 178, 412          # baseline of the name, ground line
X0, X1 = 30, 1170                # design domain
SUPPORTS = [(568, 632)]            # the whole name balances on one foot
CELL = 3.5                       # element size, px
VOLFRAC, RMIN, ITERS = 0.35, 1.7, 60
FIBRE_GAP, FIBRE_W = 4.2, 2.1
THEMES = {
    "dark":  dict(name="#f0f6fc", comp="#e9b44c", tens="#3fc1b0", pulse="#fff6dc", ground="#6e7681"),
    "light": dict(name="#1f2328", comp="#b9770e", tens="#0b7f74", pulse="#ffd98a", ground="#8c959f"),
}


def letters(width=860):
    """One shapely shape per glyph, sitting on the baseline."""
    fp, shapes, pen = FontProperties(fname=FONT), [], 0.0
    for i, ch in enumerate(NAME):
        adv = TextPath((0, 0), NAME[:i + 1] + ".", size=100, prop=fp).get_extents().x1
        if ch != " ":
            geom = None
            for ring in TextPath((pen, 0), ch, size=100, prop=fp).to_polygons():
                p = Polygon(ring).buffer(0)
                geom = p if geom is None else geom.symmetric_difference(p)
            shapes.append(geom)
        dot = TextPath((0, 0), ".", size=100, prop=fp).get_extents().x1
        pen = adv - dot
    x0, _, x1, _ = unary_union(shapes).bounds
    s = width / (x1 - x0)
    dx = W / 2 - s * (x0 + x1) / 2
    return [affinity.affine_transform(g, [s, 0, 0, -s, dx, BASE]) for g in shapes]


def optimise(glyphs):
    nx, ny = int((X1 - X0) / CELL), int((GROUND - BASE) / CELL)
    nid = lambda i, j: i * (ny + 1) + j           # j counts downwards
    ndof = 2 * (nx + 1) * (ny + 1)
    nu = 0.3
    # Q4 plane stress stiffness, integrated numerically
    C = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)

    def bmat(r, s):
        dr = np.array([-(1-s), (1-s), (1+s), -(1+s)]) / 2
        ds = np.array([-(1-r), -(1+r), (1+r), (1-r)]) / 2
        B = np.zeros((3, 8))
        B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = dr, ds, ds, dr
        return B
    g = 1 / np.sqrt(3)
    KE = sum(bmat(r, s).T @ C @ bmat(r, s) for r in (-g, g) for s in (-g, g)) / 4

    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    I, J = I.ravel(), J.ravel()
    n = np.stack([nid(I, J), nid(I+1, J), nid(I+1, J+1), nid(I, J+1)], 1)
    edof = np.stack([2*n, 2*n+1], 2).reshape(len(n), 8)
    iK, jK = np.repeat(edof, 8, 1).ravel(), np.tile(edof, (1, 8)).ravel()

    # each letter pushes down with its own weight (area) through its feet
    F, xs = np.zeros(ndof), X0 + CELL * np.arange(nx + 1)
    for geom in glyphs:
        feet = geom.intersection(box(0, BASE - 5, W, BASE + 9))
        w = np.array([feet.intersection(box(x-CELL/2, 0, x+CELL/2, H)).area for x in xs])
        F[2 * nid(np.arange(nx+1), 0) + 1] += geom.area * w / w.sum()
    F /= F.sum()

    fixed = [2*nid(i, ny)+k for i, x in enumerate(xs) for a, b in SUPPORTS if a <= x <= b for k in (0, 1)]
    free = np.setdiff1d(np.arange(ndof), fixed)

    pts = np.stack([I, J], 1).astype(float)
    D = cKDTree(pts).sparse_distance_matrix(cKDTree(pts), RMIN, output_type="coo_matrix")
    Hf = sp.csr_matrix((RMIN - D.data, (D.row, D.col)), D.shape)
    Hs = np.asarray(Hf.sum(1)).ravel()

    x = np.full(nx * ny, VOLFRAC)
    phys = x.copy()
    for it in range(ITERS):
        p = min(3.0, 1 + it * 0.08)
        E = 1e-6 + phys**p
        K = sp.csc_matrix((np.outer(E, KE.ravel()).ravel(), (iK, jK)), (ndof, ndof))[free][:, free]
        u = np.zeros(ndof)
        u[free] = splu(K).solve(F[free])
        ue = u[edof]
        ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
        dc = Hf @ (-p * phys**(p-1) * ce / Hs)
        dv = Hf @ (1 / Hs)
        lo, hi = 0.0, 1e9
        while (hi - lo) / (hi + lo + 1e-30) > 1e-4:
            mid = (lo + hi) / 2
            new = np.clip(x * np.sqrt(-dc / dv / mid), np.maximum(x-.2, 0), np.minimum(x+.2, 1))
            phys = Hf @ new / Hs
            lo, hi = (mid, hi) if phys.mean() > VOLFRAC else (lo, mid)
        x = new
    print("compliance", float((E * ce).sum()), "volume", phys.mean())
    sig = ue @ (C @ bmat(0, 0)).T
    return phys.reshape(nx, ny), sig.reshape(nx, ny, 3)


def trace(rho, sig):
    """Evenly spaced streamlines of the dominant principal stress."""
    sx, sy, t = sig[..., 0], sig[..., 1], sig[..., 2]
    mean, rad = (sx + sy) / 2, np.hypot((sx - sy) / 2, t) + 1e-30
    sign = np.where(mean >= 0, 1.0, -1.0)         # tension / compression dominates
    c2, s2 = sign * (sx - sy) / 2 / rad, sign * t / rad

    def at(f, q):
        return map_coordinates(f, [[(q[0]-X0)/CELL-.5], [(q[1]-BASE)/CELL-.5]], order=1, mode="nearest")[0]

    def direction(q):
        a = np.arctan2(at(s2 * rho, q), at(c2 * rho, q)) / 2
        return np.array([np.cos(a), np.sin(a)])

    yy, xx = np.mgrid[0:H, 0:W]
    near, taken = np.zeros((H, W), bool), np.zeros((H, W), bool)

    def stamp(mask, q, r):
        y0, y1, x0, x1 = int(q[1]-r), int(q[1]+r+2), int(q[0]-r), int(q[0]+r+2)
        y0, x0 = max(y0, 0), max(x0, 0)
        mask[y0:y1, x0:x1] |= (xx[y0:y1, x0:x1]-q[0])**2 + (yy[y0:y1, x0:x1]-q[1])**2 < r*r

    ok = lambda q: X0 < q[0] < X1 and BASE + 1 < q[1] < GROUND and at(rho, q) > .42

    def walk(q, d):
        out, step = [], 1.5
        while len(out) < 900:
            k = direction(q)
            k = k if k @ d > 0 else -k
            m = direction(q + k * step / 2)
            m = m if m @ k > 0 else -m
            if m @ d < .6:
                break
            q, d = q + m * step, m
            if not ok(q) or near[int(q[1]), int(q[0])]:
                break
            out.append(q)
        return out

    # start from the most heavily loaded, densest material
    seeds = [np.array([X0 + (i+.5)*CELL, BASE + (j+.5)*CELL]) for i, j in np.ndindex(rho.shape)]
    order = np.argsort(-(rho**3 * rad).ravel())
    lines = []
    for k in order:
        q = seeds[k]
        if not ok(q) or taken[int(q[1]), int(q[0])]:
            continue
        d = direction(q)
        line = np.array(walk(q, -d)[::-1] + [q] + walk(q, d))
        if len(line) < 24:
            continue
        for q in line:
            stamp(near, q, FIBRE_GAP * .72)
            stamp(taken, q, FIBRE_GAP)
        if line[0][1] < line[-1][1]:
            line = line[::-1]                     # fibres are laid from the ground up
        s = np.mean([at(sign * rho, q) for q in line[::4]])
        lines.append((line, "t" if s > 0 else "c"))
    return lines


def path(pts, closed=False):
    """Smooth, compact path through simplified points (Catmull-Rom)."""
    from shapely.geometry import LineString
    p = np.array(LineString(pts).simplify(.25).coords)
    if closed:
        return "M" + "L".join(f"{a:.1f} {b:.1f}" for a, b in p[:-1]) + "Z"
    q = np.vstack([p[0], p, p[-1]])
    d = f"M{p[0][0]:.1f} {p[0][1]:.1f}"
    for i in range(1, len(p)):
        a, b = q[i] + (q[i+1]-q[i-1])/6, q[i+1] - (q[i+2]-q[i])/6
        d += "C" + " ".join(f"{v:.1f}" for v in (*a, *b, *q[i+1]))
    return d


def toolpaths(geom, gap=4.3):
    """Concentric perimeters, the way a slicer fills a part."""
    out, k = [], 0
    while True:
        g = geom.buffer(-(1.6 + k * gap), join_style=1)
        if g.is_empty:
            return out
        for poly in getattr(g, "geoms", [g]):
            for ring in [poly.exterior, *poly.interiors]:
                if ring.length > 8:
                    out.append((np.array(ring.coords), k))
        k += 1


def svg(theme, glyphs, fibres):
    c, body = THEMES[theme], []
    grow = 3.4                                     # s, time to grow the structure
    for cls, tag in (("c", "comp"), ("t", "tens")):
        body.append(f'<g stroke="{c[tag]}" stroke-width="{FIBRE_W}">')
        for line, kind in fibres:
            if kind == cls:
                t0 = .2 + grow * (GROUND - line[0][1]) / (GROUND - BASE)
                dur = max(.35, len(line) * 1.5 / 130)
                body.append(f'<path class="f" pathLength="1" style="animation-delay:{t0:.2f}s;animation-duration:{dur:.2f}s" d="{path(line)}"/>')
        body.append("</g>")
    body.append(f'<g stroke="{c["name"]}" stroke-width="3.2">')
    for i, g in enumerate(glyphs):
        for ring, k in toolpaths(g):
            body.append(f'<path class="f" pathLength="1" style="animation-delay:{2.7+i*.2+k*.22:.2f}s;animation-duration:1.3s" d="{path(ring, True)}"/>')
    body.append("</g>")
    # load travelling from the letters to the ground
    longest = sorted((f for f in fibres if f[1] == "c"), key=lambda f: -len(f[0]))[:34]
    body.append(f'<g stroke="{c["pulse"]}" stroke-width="{FIBRE_W}">')
    for i, (line, _) in enumerate(longest):
        L = len(line) * 1.5
        body.append(f'<path class="p" pathLength="{L:.0f}" style="--l:{-L-20:.0f}px;stroke-dasharray:14 {L+40:.0f};animation-delay:{6.2+(i*7%34)*.19:.2f}s" d="{path(line[::-1])}"/>')
    body.append("</g>")
    ground = "".join(f'M{a-8} {GROUND+2}H{b+8}' for a, b in SUPPORTS)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">{NAME}</title>
<desc id="d">The name {NAME} carried by a topology-optimised structure, drawn as fibres that follow the principal stresses.</desc>
<style>
.f{{stroke-dasharray:1 1;animation:lay 1s cubic-bezier(.4,0,.3,1) backwards}}
@keyframes lay{{0%{{stroke-dashoffset:1;opacity:0}}1%{{opacity:1}}to{{stroke-dashoffset:0;opacity:1}}}}
.p{{opacity:0;animation:load 6.5s linear infinite}}
@keyframes load{{0%{{stroke-dashoffset:14px;opacity:.9}}32%{{stroke-dashoffset:var(--l);opacity:.9}}33%,to{{stroke-dashoffset:var(--l);opacity:0}}}}
@media (prefers-reduced-motion:reduce){{.f,.p{{animation:none}}}}
</style>
<g fill="none" stroke-linecap="round" stroke-linejoin="round">
<path stroke="{c["ground"]}" stroke-width="4" d="{ground}"/>
{chr(10).join(body)}
</g>
</svg>
'''


if __name__ == "__main__":
    glyphs = letters()
    fibres = trace(*optimise(glyphs))
    print(len(fibres), "fibres,", sum(k == "t" for _, k in fibres), "in tension")
    for theme in THEMES:
        out = os.path.join(HERE, f"header-{theme}.svg")
        with open(out, "w") as f:
            f.write(svg(theme, glyphs, fibres))
        print(out, os.path.getsize(out) // 1024, "kB")
