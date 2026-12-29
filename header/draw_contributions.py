"""Draws the last year of GitHub contributions as a dragonfly wing (light and dark SVG).

The outline is a rolling four-week total of contributions, filled with wing veins.
Standard library only, so the daily workflow can run it as it is.
Usage: python3 header/draw_contributions.py <github user>
"""
import datetime as dt, math, pathlib, random, re, sys, urllib.request

W, H, X0, X1, BASE, TOP = 1200, 330, 20, 1180, 276, 74
CELL = 10.5                                     # vein cell size (hexagon side)
THEMES = {                                    # same gradients as draw.py
 "dark":  dict(stops=("#8b5cff","#b08cff","#bcb6ff","#9fe3ee","#7dffd6"), text="#9198a1", film=.16),
 "light": dict(stops=("#5a1fe0","#7c4dff","#7a7cf0","#2fa9c4","#06b48c"), text="#59636e", film=.12),
}

def fetch(user):
    """Public contributions per day, from the calendar on the GitHub profile."""
    req = urllib.request.Request(f"https://github.com/users/{user}/contributions", headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=30).read().decode()
    date = {}
    for td in re.findall(r"<td[^>]*data-date[^>]*>", page):
        date[re.search(r'id="([^"]+)"', td)[1]] = dt.date.fromisoformat(re.search(r'data-date="([^"]+)"', td)[1])
    days = {}
    for cell, n in re.findall(r'<tool-tip[^>]*for="([^"]+)"[^>]*>\s*(No|[\d,]+) contribution', page):
        if cell in date: days[date[cell]] = 0 if n == "No" else int(n.replace(",", ""))
    if len(days) < 350 or len(days) != len(date):
        sys.exit(f"Read {len(days)} of {len(date)} days: the GitHub page may have changed. Keeping the old plot.")
    return days

def smooth(p):
    """Monotone cubic through the points: never overshoots the real numbers."""
    s = [(b[1]-a[1])/(b[0]-a[0]) for a, b in zip(p, p[1:])]
    m = [0] + [0 if a*b <= 0 else 2*a*b/(a+b) for a, b in zip(s, s[1:])] + [0]
    d = f"M{p[0][0]:.1f} {p[0][1]:.1f}"
    for i, (a, b) in enumerate(zip(p, p[1:])):
        h = (b[0]-a[0])/3
        d += f"C{a[0]+h:.1f} {a[1]+m[i]*h:.1f} {b[0]-h:.1f} {b[1]-m[i+1]*h:.1f} {b[0]:.1f} {b[1]:.1f}"
    return d

def veins():
    """Irregular honeycomb over the whole plot; the wing outline cuts it."""
    rnd, moved, d, w = random.Random(7), {}, [], CELL*math.sqrt(3)
    def node(x, y):
        k = round(x), round(y)
        if k not in moved: moved[k] = x+rnd.uniform(-.3, .3)*CELL, y+rnd.uniform(-.3, .3)*CELL
        return "%.1f %.1f" % moved[k]
    for r in range(int((BASE-TOP)/(1.5*CELL))+3):
        for c in range(int(W/w)+2):
            x, y = (c+r % 2/2)*w, BASE-r*1.5*CELL
            a, b, e, f = (x-w/2, y-CELL/2), (x, y-CELL), (x+w/2, y-CELL/2), (x-w/2, y+CELL/2)
            d.append(f"M{node(*f)}L{node(*a)}L{node(*b)}L{node(*e)}")
    return "".join(d)

def draw(days, t):
    first = min(days)
    weeks = [0]*((max(days)-first).days//7+1)
    for d, n in days.items(): weeks[(d-first).days//7] += n
    total = sum(weeks)
    roll = [sum(weeks[max(0, i-3):i+1]) for i in range(len(weeks)+3)]   # window ending in week i
    roll = [(i-1, n) for i, n in enumerate(roll) if 0 <= i-1 <= len(weeks)]  # placed at its middle
    k, top = max(roll, key=lambda q: q[1])
    step = (X1-X0)/len(weeks)
    pts = [(X0+i*step, BASE-n/max(top, 1)*(BASE-TOP)) for i, n in roll]
    line = smooth(pts); area = f"{line}L{X1} {BASE}L{X0} {BASE}Z"
    months = ""
    for i in range(1, len(weeks)-1):
        d = first+dt.timedelta(7*i)
        if d.day <= 7 and d.month % 2: months += f'<text x="{X0+i*step:.0f}" y="312">{d:%b}</text>'
    px = X0+k*step; start = first+dt.timedelta(7*max(0, k-2))
    side = "end" if px > W/2 else "start"
    peak = f'<text x="{px+(-16 if side == "end" else 16):.0f}" y="{TOP+6}" text-anchor="{side}">{top} in four weeks from {start:%-d %B}</text>' if total else ""
    grad = "".join(f'<stop offset="{i/4}" stop-color="{c}"/>' for i, c in enumerate(t["stops"]))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t">
<title id="t">{total} GitHub contributions in the last year, at most {top} in four weeks</title>
<style>
text{{font:20px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:{t["text"]}}}
#w{{animation:w 3s cubic-bezier(.4,0,.2,1) both}}
@keyframes w{{from{{transform:scaleX(0)}}to{{transform:none}}}}
@media (prefers-reduced-motion:reduce){{#w{{animation:none}}}}
</style>
<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="{X0}" y1="0" x2="{X1}" y2="0">{grad}</linearGradient>
<clipPath id="a"><path d="{area}"/></clipPath><clipPath id="r"><rect id="w" width="{W}" height="{H}"/></clipPath></defs>
<g clip-path="url(#r)" fill="none" stroke="url(#g)" stroke-linejoin="round" stroke-linecap="round">
<path d="{area}" fill="url(#g)" fill-opacity="{t["film"]}" stroke="none"/>
<path d="{veins()}" clip-path="url(#a)" stroke-width="2.2"/>
<path d="{line}" stroke-width="4"/><path d="M{X0} {BASE}H{X1}" stroke-width="4"/>
</g>
<text x="{X0}" y="28">{total} contributions in the last year</text>{peak}{months}
</svg>
'''

if __name__ == "__main__":
    days = fetch(sys.argv[1])
    for name, t in THEMES.items():
        pathlib.Path(__file__).with_name(f"contributions-{name}.svg").write_text(draw(days, t))
    print(sum(days.values()), "contributions drawn")
