"""Generate the RSD logo SVGs (mark, light and dark lockups) with outlined text.

Usage: python assets/make_logo.py assets   (needs matplotlib for the DejaVu Sans Bold outlines)

The mark is the Fourier plane of a single-axis tilt series. The blue double cone is what the original tomogram
measures (the teacher's view), the empty wedges above and below are the missing wedge, and the orange cone nested
inside is the narrower range of the degraded copy (the student's view): a' <= a. The dots are picked particles.
"""
import math, sys
from pathlib import Path
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, PALE = "#2F6DB5", "#E07A2F", "#1B2A41", "#EEF4FB"
WIDE, NARROW = 52, 24                       # half-angles of the two cones, degrees


def cone(cx, cy, r, half, color, opacity=1.0):
    """Double cone |kz| <= tan(half) |kx| clipped to a disk of radius r."""
    x, y = r*math.cos(math.radians(half)), r*math.sin(math.radians(half))
    d = (f"M{cx},{cy} L{cx+x:.2f},{cy-y:.2f} A{r},{r} 0 0 1 {cx+x:.2f},{cy+y:.2f} Z "
         f"M{cx},{cy} L{cx-x:.2f},{cy+y:.2f} A{r},{r} 0 0 1 {cx-x:.2f},{cy-y:.2f} Z")
    return f'<path d="{d}" fill="{color}" opacity="{opacity}"/>'


def mark(dark=False, x0=0, y0=0, s=1.0):
    """128x128 mark."""
    disk = "#16233A" if dark else PALE
    ring = "#8DB8EA" if dark else INK
    wide = "#5B97DC" if dark else BLUE
    narrow = "#F2944B" if dark else ORANGE
    c = 64
    g = [f'<g transform="translate({x0},{y0}) scale({s})">',
         f'<circle cx="{c}" cy="{c}" r="56" fill="{disk}"/>',
         cone(c, c, 53, WIDE, wide),
         cone(c, c, 53, NARROW, narrow)]
    for dx in (-33, 33):                    # one particle seen by both views, the same place in both cones
        g.append(f'<circle cx="{c+dx}" cy="{c}" r="6" fill="{disk}"/>')
    g.append(f'<circle cx="{c}" cy="{c}" r="8.5" fill="{disk}"/>')
    g.append(f'<circle cx="{c}" cy="{c}" r="4.6" fill="{ring}"/>')
    g.append(f'<circle cx="{c}" cy="{c}" r="56" fill="none" stroke="{ring}" stroke-width="5"/>')
    g.append('</g>')
    return "\n".join(g)


def text_path(s, size, x, y, color):
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    tp = TextPath((0, 0), s, size=size, prop=fp)
    d = []
    for verts, code in tp.iter_segments():
        v = [(x + verts[i], y - verts[i+1]) for i in range(0, len(verts), 2)]
        if code == MPath.MOVETO: d.append("M%.2f,%.2f" % v[0])
        elif code == MPath.LINETO: d.append("L%.2f,%.2f" % v[0])
        elif code == MPath.CURVE3: d.append("Q%.2f,%.2f %.2f,%.2f" % (*v[0], *v[1]))
        elif code == MPath.CURVE4: d.append("C%.2f,%.2f %.2f,%.2f %.2f,%.2f" % (*v[0], *v[1], *v[2]))
        elif code == MPath.CLOSEPOLY: d.append("Z")
    ext = tp.get_extents()
    return f'<path d="{" ".join(d)}" fill="{color}"/>', ext.x1

def svg(w, h, body, title="RSD"):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">\n'
            f'<title>{title}</title>\n{body}\n</svg>\n')


(OUT/"logo-mark.svg").write_text(svg(128, 128, mark()), encoding="utf-8")
(OUT/"logo-mark-dark.svg").write_text(svg(128, 128, mark(dark=True)), encoding="utf-8")

for dark in (False, True):
    main_col = "#E9F0FA" if dark else INK
    sub_col = "#F2944B" if dark else ORANGE
    p1, w1 = text_path("RSD", 80, 152, 80, main_col)
    p2, w2 = text_path("cryo-ET picking", 21.5, 155, 112, sub_col)
    width = int(152 + max(w1, w2 + 3) + 14)
    (OUT/("logo-dark.svg" if dark else "logo.svg")).write_text(
        svg(width, 136, mark(dark=dark, x0=8, y0=4) + "\n" + p1 + "\n" + p2), encoding="utf-8")
print("ok")
