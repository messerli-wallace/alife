"""Sideways sloshing across line-shaped bodies (Fraser's slow-motion clip: particles slide from one side of a
dense rod to the other and back while the rod holds its shape).

Reads an ALIFE_OSC_DUMP_ALL file (f32 x, y per particle per tick, NaN when dead; positions in -1..1) written by
`alife neural ... --osc-probe N`, finds the bodies at the middle tick (cells within 1.5 grid squares, chained),
keeps the elongated ones, and for each member measures its position ACROSS the body's own axis over time.

  python tools/cross_swing.py dump.bin --res 256 [--png out.png]
"""
import argparse, numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("dump"); ap.add_argument("--res", type=int, default=256)
ap.add_argument("--n", type=int, default=0, help="particle slots (default: inferred from --ticks)")
ap.add_argument("--ticks", type=int, default=256)
ap.add_argument("--png", default=None)
a = ap.parse_args()
raw = np.fromfile(a.dump, dtype="<f4")
T = a.ticks
N = raw.size // (T * 2)
P = raw.reshape(T, N, 2) * (a.res / 2)          # grid squares
alive = np.all(np.isfinite(P[:, :, 0]), axis=0)
mid = T // 2
pm = P[mid]
# bodies at the middle tick: occupancy on a 1-square grid, 8-connected, cells chained within ~1.5 squares
g = np.zeros((a.res, a.res), bool)
ok = alive
ix = np.clip(((pm[ok, 0] + a.res / 2)).astype(int), 0, a.res - 1)
iy = np.clip(((pm[ok, 1] + a.res / 2)).astype(int), 0, a.res - 1)
g[iy, ix] = True
g = ndimage.binary_dilation(g)
lab, nl = ndimage.label(g, structure=np.ones((3, 3)))
body = np.full(N, -1)
body[np.nonzero(ok)[0]] = lab[iy, ix] - 1
rows = []
lat_all = []
for b in range(nl):
    mem = np.nonzero(body == b)[0]
    if len(mem) < 25: continue
    Q = P[:, mem]                                  # (T, m, 2)
    c = Q.mean(1, keepdims=True)
    d = Q - c
    # body axis per tick (principal direction), sign-aligned over time
    axes = []
    prev = None
    elong = []
    for t in range(T):
        cv = np.cov(d[t].T); w, v = np.linalg.eigh(cv); u = v[:, 1]
        if prev is not None and u @ prev < 0: u = -u
        prev = u; axes.append(u); elong.append(np.sqrt(w[1] / max(w[0], 1e-9)))
    axes = np.array(axes); el = float(np.median(elong))
    perp = np.stack([-axes[:, 1], axes[:, 0]], 1)  # (T, 2)
    lat = np.einsum("tmk,tk->tm", d, perp)          # sideways position of each member (squares)
    lon = np.einsum("tmk,tk->tm", d, axes)
    width = float(np.median(np.std(lat, 1)))
    length = float(np.median(np.std(lon, 1))) * 3.46
    lat0 = lat - lat.mean(0)                        # each member's own mean removed
    # crossings: how often a member passes from one side of the axis to the other
    cross = (np.diff(np.sign(lat), axis=0) != 0).sum(0) / (T / 64)   # per 64 ticks
    swing = float(np.median(np.std(lat0, 0)))
    # period of the sideways motion (lateral velocity autocorrelation, pooled)
    vl = np.diff(lat0, axis=0); vl -= vl.mean(0)
    cc = [float((vl[:-k] * vl[k:]).sum() / (vl * vl).sum()) for k in range(1, 33)]
    k0 = next((k + 1 for k in range(len(cc) - 1) if cc[k] < 0 and cc[k] <= cc[k + 1]), 0)
    rows.append((b, len(mem), el, length, width, swing, float(np.median(cross)), 2 * k0, cc[k0 - 1] if k0 else 0.0))
    if el >= 3: lat_all.append(lat0)
rows.sort(key=lambda r: -r[2])
print(f"bodies {len(rows)} (>=25 cells), elongated (>=3:1) {sum(r[2] >= 3 for r in rows)}")
print(" body cells elong  length width  swing  cross/64t period dipC")
for r in rows[:15]:
    print(f"{r[0]:5d} {r[1]:5d} {r[2]:5.1f} {r[3]:7.1f} {r[4]:5.2f} {r[5]:6.2f} {r[6]:8.1f} {r[7]:6d} {r[8]:+.2f}")
lr = [r for r in rows if r[2] >= 3]
if lr:
    w = np.array([r[1] for r in lr], float)
    def avg(i): return float((np.array([r[i] for r in lr]) * w).sum() / w.sum())
    print(f"ELONGATED mean: swing {avg(5):.2f} sq  crossings {avg(6):.1f}/64 ticks  width {avg(4):.2f}  "
          f"swing/width {avg(5) / max(avg(4), 1e-6):.2f}")
if a.png and lat_all:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L = np.concatenate(lat_all, 1)
    pick = np.argsort(-L.std(0))[:12]
    fig, ax = plt.subplots(figsize=(10, 4))
    for j in pick: ax.plot(L[:, j], lw=1)
    ax.set_xlabel("tick"); ax.set_ylabel("position across the body axis (squares)")
    ax.set_title("12 most sideways-moving members of elongated bodies")
    fig.tight_layout(); fig.savefig(a.png, dpi=70)
