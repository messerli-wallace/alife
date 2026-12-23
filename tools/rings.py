"""Count ringed bodies in a world picture: round dark clumps with clear space all round. python tools/rings.py IMAGE... [--draw]"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd


def rings(im, light=205, lo=60, hi=4000, r0=3, r1=7, clear=.85):
    """-> list of (x, y, radius px, area px). The ring from r0 to r1 px outside the clump must be at least `clear` light."""
    g = nd.gaussian_filter(np.asarray(im.convert("L"), float), 1.5)
    M = 60
    g = np.pad(g, M, mode="wrap")
    H, W = g.shape
    dark = g < light
    lab, k = nd.label(dark)
    out = []
    for i, sl in enumerate(nd.find_objects(lab), 1):
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        if max(h, w) > 90 or min(h, w) < 6 or min(h, w) / max(h, w) < .65:
            continue
        cy, cx = (y0 + y1 - 1) / 2, (x0 + x1 - 1) / 2
        if not (M <= cy < H - M and M <= cx < W - M):
            continue
        box = np.s_[max(y0 - r1, 0):y1 + r1, max(x0 - r1, 0):x1 + r1]
        me = lab[box] == i
        n = int(me.sum())
        if not lo <= n <= hi:
            continue
        d = nd.distance_transform_edt(~me)
        if (~dark[box])[(d > r0) & (d <= r1)].mean() < clear:
            continue
        out.append((cx - M, cy - M, max(h, w) / 2, n))
    return out


if __name__ == "__main__":
    for f in [a for a in sys.argv[1:] if a != "--draw"]:
        im = Image.open(f).convert("RGB")
        R = rings(im)
        a = np.array([r[3] for r in R] or [0])
        print(f, "ringed bodies", len(R), "median area px", int(np.median(a)), "over 300 px", int((a > 300).sum()), flush=True)
        if "--draw" in sys.argv:
            d = ImageDraw.Draw(im)
            for x, y, r, _ in R:
                d.ellipse((x - r - 6, y - r - 6, x + r + 6, y + r + 6), outline=(0, 90, 255), width=3)
            im.save(f.rsplit(".", 1)[0] + "-rings.jpg", quality=90)
