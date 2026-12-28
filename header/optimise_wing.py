"""Multimaterial topology optimisation of a dragonfly wing.

Minimum compliance, three materials plus void. The wing is clamped at the body
and carries lift, drag and spanwise pull. A volume limit in every neighbourhood
(not one global limit) spreads the material into a network of veins; global
limits on the two stiffer materials decide where they are worth their cost.

    python optimise_wing.py fore|hind
"""
import sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import make_interp_spline
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon

CELL = 1.8
E_SOFT, E_MID, E_STIFF = .12, .4, 1.0
V_LOCAL, V_MID, V_STIFF = .43, .55, .2      # local solid share; share of solid that is >=mid, stiff
R_FILTER, R_LOCAL, ITERS = 1.7, 8.5, 110
FRAMES = (14, 20, 27, 36, 50, 110)

def curve(p):
    p = np.array(p, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return make_interp_spline(d/d[-1], p, k=3)
EDGES = {
 "fore": ([(616,150),(760,110),(930,76),(1090,64),(1168,92)], [(616,172),(720,204),(900,212),(1080,180),(1168,92)]),
 "hind": ([(616,184),(750,206),(920,236),(1060,276),(1128,326)], [(616,214),(680,306),(830,372),(1010,384),(1128,326)]),
}
def outline(name):
    u = np.linspace(0, 1, 120); a, b = (curve(e)(u) for e in EDGES[name])
    return Polygon(np.r_[a, b[::-1]]).buffer(0)

def run(name):
    poly = outline(name); x0, y0, x1, y1 = poly.bounds
    nx, ny = int((x1-x0)/CELL)+1, int((y1-y0)/CELL)+1
    I, J = (a.ravel() for a in np.meshgrid(range(nx), range(ny), indexing="ij"))
    C0 = np.c_[x0+(I+.5)*CELL, y0+(J+.5)*CELL]
    keep = contains_xy(poly, *C0.T); I, J, C0 = I[keep], J[keep], C0[keep]; n = len(I)
    rim = ~contains_xy(poly.buffer(-2*CELL), *C0.T)
    nid = lambda i, j: i*(ny+1)+j
    N = np.stack([nid(I,J), nid(I+1,J), nid(I+1,J+1), nid(I,J+1)], 1)
    used, inv = np.unique(N, return_inverse=True); N = inv.reshape(n, 4)
    nX = x0 + (used//(ny+1))*CELL
    edof = np.stack([2*N, 2*N+1], 2).reshape(n, 8); nd = 2*len(used)
    nu = .3; C = np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu**2)
    def B(r, s):
        a = np.array([-(1-s),1-s,1+s,-(1+s)])/2; b = np.array([-(1-r),-(1+r),1+r,1-r])/2
        M = np.zeros((3,8)); M[0,::2]=a; M[1,1::2]=b; M[2,::2]=b; M[2,1::2]=a; return M
    g = 1/np.sqrt(3); KE = sum(B(r,s).T@C@B(r,s) for r in (-g,g) for s in (-g,g))/4
    w = np.bincount(N.ravel(), minlength=len(used)).astype(float); w /= w.sum()
    F = np.zeros((nd, 3)); F[1::2,0] = -w; F[::2,1] = 3*w; F[1::2,2] = w*np.sin((nX-x0)/(x1-x0)*3*np.pi)*3
    free = np.flatnonzero(np.repeat(nX > x0+7, 2))
    iK, jK = np.repeat(edof,8,1).ravel(), np.tile(edof,(1,8)).ravel()
    G = np.c_[I, J].astype(float); T = cKDTree(G)
    def cone(R, flat=False):
        D = T.sparse_distance_matrix(T, R, output_type="coo_matrix")
        M = sp.csr_matrix((np.ones_like(D.data) if flat else R-D.data, (D.row, D.col)), (n,n))
        return sp.diags(1/np.asarray(M.sum(1)).ravel()) @ M
    H, H2, L = cone(R_FILTER), cone(2.6), cone(R_LOCAL, True)
    rng = np.random.default_rng(4)
    x = np.clip(V_LOCAL + rng.normal(0,.08,n), .05, 1); m1 = np.full(n, V_MID); m2 = np.full(n, V_STIFF/V_MID)
    lam = None; frames = []
    for it in range(1, ITERS+1):
        p = min(3.5, 2+it*.03); r = np.maximum(H@x, 1e-3); r[rim] = 1; a = H2@m1; b = H2@m2
        inner = E_SOFT + a**p*((E_MID-E_SOFT) + b**p*(E_STIFF-E_MID)); E = r**p*inner + 1e-6
        K = sp.csc_matrix((np.outer(E, KE.ravel()).ravel(), (iK,jK)), (nd,nd))[free][:,free]
        U = np.zeros((nd,3)); U[free] = splu(K).solve(F[free])
        ce = sum(np.einsum("ij,jk,ik->i", U[edof,k], KE, U[edof,k]) for k in range(3))
        dr = H.T@(p*r**(p-1)*inner*ce)
        da = H2.T@(r**p*p*a**(p-1)*((E_MID-E_SOFT)+b**p*(E_STIFF-E_MID))*ce)
        db = H2.T@(r**p*a**p*p*b**(p-1)*(E_STIFF-E_MID)*ce)
        if lam is None: lam = L@dr
        for _ in range(12):                       # neighbourhood multipliers
            new = np.clip(x*np.sqrt(np.maximum(dr,1e-30)/lam), np.maximum(x-.15,0), np.minimum(x+.15,1))
            lam *= np.clip((L@(H@new))/V_LOCAL, .5, 2)**1.2; lam = L@lam
        x = new
        def oc(m, d, wt, target):
            lo, hi = 1e-30, 1e30; mv = .08
            for _ in range(90):
                mid = np.sqrt(lo*hi); q = np.clip(m*np.sqrt(np.maximum(d,1e-30)/(wt+1e-3)/mid), np.maximum(m-mv,.001), np.minimum(m+mv,1))
                lo, hi = (mid, hi) if (wt*(H2@q)).sum() > target else (lo, mid)
            return q
        m1n = oc(m1, da, r, V_MID*r.sum()); m2 = oc(m2, db, r*a, V_STIFF*r.sum()); m1 = m1n
        if it in FRAMES:
            out = []
            for f in (r, a, b):
                gr = np.zeros((nx+4, ny+4)); gr[I+2, J+2] = f; out.append(gr)
            frames.append(out)
    s = r.sum()
    print(name, n, "elements, compliance", round(float((E*ce).sum()),3), "| solid", round(s/n,3), "mid+", round((r*a).sum()/s,3), "stiff", round((r*a*b).sum()/s,3))
    np.savez_compressed(f"{name}.npz", frames=np.array(frames), origin=(x0,y0), cell=CELL)
if __name__ == "__main__":
    t = time.time(); run(sys.argv[1]); print(round(time.time()-t), "s")
