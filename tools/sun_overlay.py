"""Where is the light? Draws an alife world's suns (deterministic from its seed) over its timelapse and lists the
bodies that stand off them: python tools/sun_overlay.py LOG MP4 OUT.jpg [frame ...]"""
import math, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
M64 = (1 << 64) - 1

class Rng:  # the engine's World rng, f32 steps included
    def __init__(self, s): self.s = s & M64
    def next(self):
        self.s = (self.s * MUL + ADD) & M64
        return ((self.s >> 33) ^ self.s) & 0xFFFFFFFF
    def f(self): return (self.next() >> 8) / (1 << 24)

src = open("src/neural/mod.rs", encoding="utf-8").read()
m = re.search(r"self\.0 = self\.0\.wrapping_mul\((\w+)\)\.wrapping_add\((\w+)\)", src)
MUL, ADD = (int(re.sub(r"u64$", "", v).replace("_", ""), 0) for v in m.groups())

def suns(cfg, tick):
    seed = int(cfg.get("sun_seed", 0)) or int(cfg["seed"])
    r = Rng(0xF1E1D ^ (seed << 20))
    for _ in range(64): r.f()                      # 32 channels: diffusion, decay
    out, sp, K, ws = [], float(cfg["sun_speed"]), int(cfg["sun_jump"]), float(cfg["world_scale"])
    for s in range(int(cfg["n_src"])):
        cx, cy = r.f() * 2 - 1, r.f() * 2 - 1      # --wrap 1
        ax, ay = (0.2 + r.f() * 0.4) / ws, (0.2 + r.f() * 0.4) / ws
        wx, wy = (0.5 + r.f()) * sp, (0.5 + r.f()) * sp
        ph = r.f() * math.tau
        x = cx + ax * math.sin(wx * tick + ph); y = cy + ay * math.cos(wy * tick + ph * 1.7)
        x, y = (x + 1) % 2 - 1, (y + 1) % 2 - 1
        if K:                                      # --sun-jump K: a new random spot every K ticks
            h = (seed ^ (s << 32) ^ (((tick + int(ph / math.tau * K)) // K) << 8) ^ 0x9E3779B97F4A7C15) & M64
            v = []
            for _ in range(2):
                h = (h + 0x9E3779B97F4A7C15) & M64; z = h
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
                v.append(((z ^ (z >> 31)) >> 40) / (1 << 24) * 1.9 - 0.95)
            x, y = v
        vx, vy = ax * wx * math.cos(wx * tick + ph), -ay * wy * math.sin(wy * tick + ph * 1.7)
        vl = math.hypot(vx, vy)                    # --sun-elong: long axis along the drift
        out.append((x, y, vx / vl, vy / vl) if vl > 1e-12 else (x, y, 1.0, 0.0))
    return out

def inside(xx, yy, px, py, ux, uy, S, R, L):       # pixels where this sun gives over a tenth of its peak
    dx = (xx - px + S / 2) % S - S / 2; dy = (yy - py + S / 2) % S - S / 2
    return ((dx * ux + dy * uy) / L) ** 2 + (dx * uy - dy * ux) ** 2 < R * R

def main(log, mp4, out, want):
    cfg = dict(re.findall(r"(\w+): ([^,{}]+)", re.search(r"Cfg \{(.*)\}", open(log).read()).group(1)))
    L = float(cfg["sun_elong"]); assert float(cfg["wrap"]) != 0
    t0 = 0                                         # a run continued with --load starts at its checkpoint's tick
    if cfg.get("load", "None") != "None":
        t0 = int(re.search(r"^tick\s+(\d+)", open(log).read(), re.M).group(1)) - int(cfg["report_every"])
    S = int(cfg["size"]); R = float(cfg["sun_radius"]) * math.sqrt(math.log(10)) * S / 2
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    yy, xx = np.mgrid[0:S, 0:S] + 0.5
    pan = []
    for k in want or range(2, len(fr), 4):
        a = fr[k].astype(float); paper = np.median(a[a.sum(2) > np.percentile(a.sum(2), 90)], 0) if True else 0
        ink = np.abs(a - paper).sum(2) > 90
        body = nd.gaussian_filter(ink.astype(float), 2.0, mode="wrap") > 0.45
        best = None
        for flip in (1,):  # the renderer draws y downwards
            lit = np.zeros((S, S), bool); c = []
            for x, y, ux, uy in suns(cfg, t0 + k * int(cfg["frame_every"])):
                px, py = (x + 1) / 2 * S, (1 + flip * y) / 2 * S; c.append((px, py, ux, uy))
                lit |= inside(xx, yy, px, py, ux, uy, S, R, L)
            sc = (lit & body).sum() / max(body.sum(), 1)
            if best is None or sc > best[0]: best = (sc, flip, lit, c)
        sc, flip, lit, c = best
        # ticks since each spot was last lit (looked back 6000 ticks, every 100)
        now = t0 + k * int(cfg["frame_every"]); dark = np.full((S, S), 6000.0)
        for back in range(min(6000, now) // 100 * 100, -1, -100):
            for x, y, ux, uy in suns(cfg, now - back):
                dark[inside(xx, yy, (x + 1) / 2 * S, (1 + flip * y) / 2 * S, ux, uy, S, R, L)] = back
        lab, n = nd.label(body)
        off = []
        for i in range(1, n + 1):
            q = lab == i; ar = int(q.sum())
            if ar < 120: continue
            y, x = np.nonzero(q); ev = np.linalg.eigvalsh(np.cov(np.stack([x, y])))
            f = (q & lit).sum() / ar
            if f < 0.25: off.append((int(x.mean()), int(y.mean()), ar, round(math.sqrt(ev[1] / max(ev[0], 1e-6)), 2), int(np.median(dark[q])), int(dark[q].min())))
        print(f"frame {k} tick {t0 + k * int(cfg['frame_every'])} flip {flip}: lit {lit.mean():.2f} of world, {sc:.2f} of body area; bodies off the light (x y area elong, ticks since lit: median, latest part): {off}; whole world median {int(np.median(dark))}")
        im = Image.fromarray(fr[k]); d = ImageDraw.Draw(im)
        for px, py, ux, uy in c:
            ring = [(px + L * R * math.cos(a) * ux + R * math.sin(a) * uy, py + L * R * math.cos(a) * uy - R * math.sin(a) * ux)
                    for a in np.linspace(0, math.tau, 49)]
            for ox in (-S, 0, S):
                for oy in (-S, 0, S): d.line([(x + ox, y + oy) for x, y in ring], fill=(255, 150, 0), width=3)
        pan.append(im)
    W = min(len(pan), 4); H = -(-len(pan) // W)
    g = Image.new("RGB", (W * S, H * S), "white")
    for i, im in enumerate(pan): g.paste(im, (i % W * S, i // W * S))
    g.save(out, quality=90)

if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4:]])
