"""Follow ringed bodies through a close-up clip: python tools/track_rings.py CLIP.mp4 [--lo AREA] [--per TICKS_PER_FRAME] [--draw OUT.jpg]
Bodies come from the first frame (rings.py, area lo+). Each is then followed by sliding a disc with a clear ring round it:
in every frame the place (up to 6 px away) and radius (+-1 px, kept within 0.6 to 1.6 times the first) with the
darkest disc and clearest ring wins. It counts as seen while the disc is at least 55% dark and the ring 50% clear; more
than `gap` frames in a row unseen ends the track. Two tracks that meet: the later one in the list ends."""
import argparse, glob, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from rings import rings

STEP, HALF = 6, 60
_yx = np.mgrid[-50:51, -50:51]
_r = np.hypot(*_yx)
_K = {}


def kern(R):
    if R not in _K:
        d, g = (_r <= R).astype(float), ((_r > R + 3) & (_r <= R + 7)).astype(float)
        c = slice(50 - R - 8, 50 + R + 9)
        _K[R] = d[c, c] / d.sum(), g[c, c] / g.sum()
    return _K[R]


def load(clip):
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-fps_mode", "passthrough", "-q:v", "2", t + "/%05d.jpg"], check=True)
        return [Image.open(f).convert("RGB").copy() for f in sorted(glob.glob(t + "/*.jpg"))]


def solid(im, x, y, n):
    """a real layered body: the disc of its area is at least 80% dark and its middle (6 px) darker than 110"""
    g = nd.gaussian_filter(np.asarray(im.convert("L"), float), 1.5, mode="wrap")
    S, q = len(g), np.hypot(*np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1])
    P = g[np.ix_((np.arange(-HALF, HALF + 1) + int(round(y))) % S, (np.arange(-HALF, HALF + 1) + int(round(x))) % S)]
    return (P[q <= np.sqrt(n / np.pi)] < 205).mean() >= .8 and P[q <= 6].mean() <= 110


def track(ims, lo=400, light=205, gap=5, only_solid=False):
    """-> list of dicts: xy (unwrapped, one per frame until the end), seen (frame of last sighting), area, R"""
    B = [dict(xy=[(x, y)], R0=int(round(np.sqrt(n / np.pi))), R=int(round(np.sqrt(n / np.pi))), area=n, seen=0, on=True)
         for x, y, _, n in rings(ims[0], lo=lo) if not only_solid or solid(ims[0], x, y, n)]
    for k, im in enumerate(ims[1:], 1):
        dark = nd.gaussian_filter(np.asarray(im.convert("L"), float), 1.5, mode="wrap") < light
        S = len(dark)
        for b in B:
            if not b["on"]:
                continue
            x, y = b["xy"][-1]
            ix, iy = int(round(x)), int(round(y))
            P = dark[np.ix_(np.arange(iy - HALF, iy + HALF + 1) % S, np.arange(ix - HALF, ix + HALF + 1) % S)].astype(float)
            best = None
            for R in range(max(int(b["R0"] * .6), b["R"] - 1, 4), min(int(b["R0"] * 1.6) + 1, b["R"] + 1, 40) + 1):
                d, g = kern(R)
                c = np.s_[HALF - STEP:HALF + STEP + 1, HALF - STEP:HALF + STEP + 1]
                din, clr = fftconvolve(P, d, "same")[c], 1 - fftconvolve(P, g, "same")[c]
                s = din + clr - .004 * np.hypot(*np.mgrid[-STEP:STEP + 1, -STEP:STEP + 1])
                j = np.unravel_index(s.argmax(), s.shape)
                if best is None or s[j] > best[0]:
                    best = s[j], j[1] - STEP, j[0] - STEP, R, din[j], clr[j]
            _, dx, dy, R, din, clr = best
            if din >= .55 and clr >= .5:
                b["xy"].append((ix + dx, iy + dy))
                b["R"], b["seen"] = R, k
            else:
                b["xy"].append((x, y))
                b["on"] = k - b["seen"] < gap
        act = [b for b in B if b["on"]]
        for i, b in enumerate(act):
            for a in act[:i]:
                if a["on"] and np.hypot(*(((np.subtract(a["xy"][-1], b["xy"][-1])) + S / 2) % S - S / 2)) < 6:
                    b["on"] = False
    return B


def summary(B, n, per=20):
    full = [b for b in B if b["on"]]
    net = [float(np.hypot(*np.subtract(b["xy"][b["seen"]], b["xy"][0]))) for b in full] or [0.]
    return dict(start=len(B), lasted=len(full), share=round(len(full) / max(len(B), 1), 2),
                median_ticks=int(np.median([b["seen"] for b in B] or [0]) * per),
                moved_median_px=round(float(np.median(net)), 1), moved_max_px=round(max(net), 1))


def draw(ims, B, out, W=100, cols=10):
    ks = np.linspace(0, len(ims) - 1, cols).astype(int)
    sh = Image.new("RGB", (W * cols, W * max(len(B), 1)), "white")
    d = ImageDraw.Draw(sh)
    for c, k in enumerate(ks):
        im = np.asarray(ims[k])
        S = len(im)
        for r, b in enumerate(B):
            x, y = b["xy"][min(k, len(b["xy"]) - 1)]
            sh.paste(Image.fromarray(im[np.ix_((np.arange(-W // 2, W // 2) + int(y)) % S, (np.arange(-W // 2, W // 2) + int(x)) % S)]), (c * W, r * W))
            d.rectangle((c * W, r * W, c * W + W - 2, r * W + W - 2), outline=(0, 160, 0) if b["on"] or k <= b["seen"] else (220, 0, 0), width=3)
    sh.save(out, quality=92)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("clip")
    a.add_argument("--lo", type=int, default=400)
    a.add_argument("--per", type=int, default=20)
    a.add_argument("--solid", action="store_true", help="start only from filled, dark-cored bodies")
    a.add_argument("--draw")
    a = a.parse_args()
    ims = load(a.clip)
    B = track(ims, a.lo, only_solid=a.solid)
    print(os.path.basename(a.clip), "area", a.lo, "+", summary(B, len(ims), a.per), flush=True)
    if a.draw:
        draw(ims, B[::max(len(B) // 12, 1)][:12], a.draw)
