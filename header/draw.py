"""Draws the header: a sheet of fine lines that slowly folds through itself (light and dark SVG)."""
import pathlib
import numpy as np

W, LINES, FRAMES, SECONDS, PAD = 1200, 64, 12, 18, 14
THEMES = {
 "dark":  ("#8b5cff", "#4f7cff", "#22c3ee", "#4df0b8", "#d7ff7a"),
 "light": ("#5a1fe0", "#2f5bff", "#0795c9", "#08a878", "#7fae00"),
}
x = np.linspace(-20, W+20, 23); s = x/W

def line(u, t):
    """Height of line u (-1..1) along the sheet at phase t (one loop is 2 pi)."""
    twist = .75*np.cos(2*np.pi*s*1.15+t) + .35*np.sin(2*np.pi*s*2.1-t)
    middle = 62*np.sin(2*np.pi*s*.9+t+.6) + 18*np.sin(2*np.pi*s*2-t)
    width = .35 + .65*np.sin(np.pi*np.clip(s, 0, 1))
    return middle + 130*u*twist*width + 22*np.sin(3*u+2*np.pi*s*1.3-t)

def path(y):
    p = np.c_[x, y]; t = np.gradient(p, axis=0)/3
    return f"M{p[0,0]:.0f} {p[0,1]:.1f}" + "".join(
        f"C{a[0]+m[0]:.0f} {a[1]+m[1]:.1f} {b[0]-n[0]:.0f} {b[1]-n[1]:.1f} {b[0]:.0f} {b[1]:.1f}"
        for a, b, m, n in zip(p, p[1:], t, t[1:]))

us = np.linspace(-1, 1, LINES)
Y = np.array([[line(u, 2*np.pi*k/FRAMES) for k in range(FRAMES)] for u in us])
Y += PAD - Y.min(); H = int(np.ceil(Y.max()+PAD))
moving = still = ""
for u, frames in zip(us, Y):
    d = [path(y) for y in frames]; o = f'{.35+.6*abs(u)**1.5:.2f}'
    still += f'<path d="{d[0]}" opacity="{o}"/>'
    moving += (f'<path d="{d[0]}" opacity="{o}"><animate attributeName="d" dur="{SECONDS}s" repeatCount="indefinite" '
               f'values="{";".join(d+d[:1])}"/></path>')
for name, colours in THEMES.items():
    stops = f'<stop offset="0" stop-color="{colours[0]}" stop-opacity="0"/>'
    stops += "".join(f'<stop offset="{.1+.2*i:.1f}" stop-color="{c}"/>' for i, c in enumerate(colours))
    stops += f'<stop offset="1" stop-color="{colours[-1]}" stop-opacity="0"/>'
    pathlib.Path(__file__).with_name(f"silk-{name}.svg").write_text(
f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t">
<title id="t">A sheet of fine lines slowly folding through itself</title>
<style>.still{{display:none}}@media (prefers-reduced-motion:reduce){{.still{{display:inline}}.moving{{display:none}}}}</style>
<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{W}" y2="0">{stops}</linearGradient></defs>
<g fill="none" stroke="url(#g)" stroke-width="1.5"><g class="moving">{moving}</g><g class="still">{still}</g></g>
</svg>
''')
print("height", H)
