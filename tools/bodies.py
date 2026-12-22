"""Find round, separate bodies in a neural checkpoint: python tools/bodies.py FILE.bin [OUT.jpg]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import ndimage as nd
from scatter import P
S = 1536
def read(path):
    f = open(path, "rb"); f.read(8); n, res, tick, per = np.frombuffer(f.read(16), "<u4"); f.read(4)
    return np.frombuffer(f.read(int(n) * P.itemsize), P), int(tick)
def bodies(q, join=3, lo=90, hi=900, gap=5):
    """-> list of (x, y, radius px, indices among the living). join: px bridged inside a body; gap: empty px needed outside."""
    q = q[q["alive"] != 0]; xy = ((q["pos"] + 1) / 2 * S) % S; ij = np.minimum(xy.astype(int), S - 1)
    occ = np.zeros((S, S), bool); occ[ij[:, 1], ij[:, 0]] = True
    M = 64; occ = np.pad(occ, M, mode="wrap"); yy, xx = np.mgrid[-join:join + 1, -join:join + 1]
    lab, k = nd.label(nd.binary_dilation(occ, xx**2 + yy**2 <= join**2 + 1)); own = lab[ij[:, 1] + M, ij[:, 0] + M]
    cnt = np.bincount(own, minlength=k + 1); order = np.argsort(own, kind="stable"); start = np.concatenate([[0], np.cumsum(cnt)])
    out = []
    for c in np.flatnonzero((cnt >= lo) & (cnt <= hi)):
        if c == 0: continue
        m = order[start[c]:start[c + 1]]; p = xy[m]; d = (p - p[0] + S / 2) % S - S / 2; ctr = d.mean(0); d = d - ctr
        w = np.sqrt(np.linalg.eigvalsh(np.cov(d.T))); r = np.sqrt((d**2).sum(1)); R = np.quantile(r, .98)
        if w[0] / w[1] < .75 or R < 8: continue
        c0 = (p[0] + ctr) % S; e = (xy - c0 + S / 2) % S - S / 2; e = np.sqrt((e**2).sum(1)); ring = (e > R + 2) & (e < R + 2 + gap)
        if ring.sum() > .1 * len(m): continue
        out.append((c0[0], c0[1], R, m))
    return out
if __name__ == "__main__":
    q, t = read(sys.argv[1]); B = bodies(q); print(sys.argv[1], "tick", t, "bodies", len(B), "particles in them", sum(len(b[3]) for b in B), "median size", int(np.median([len(b[3]) for b in B])) if B else 0)
    if len(sys.argv) > 2:
        from PIL import Image, ImageDraw
        im = Image.open(sys.argv[2]).convert("RGB"); d = ImageDraw.Draw(im)
        for x, y, R, _ in B: d.ellipse((x - R - 5, y - R - 5, x + R + 5, y + R + 5), outline=(0, 90, 255), width=3)
        im.save(sys.argv[2])
