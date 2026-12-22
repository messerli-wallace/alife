"""Scatter cells of a neural checkpoint into an empty world: python tools/scatter.py IN.bin OUT.bin COUNT [SEED]
Keeps genomes and colours; positions random, speed, age, memory, chemicals and the clock zero, energy 1 (= --spawn-e 1).
With an empty field --recycle starts its pool from --n-init, so COUNT should equal n_init x world_scale^2."""
import os, sys
import numpy as np
P = np.dtype([("pos", "<f4", 2), ("vel", "<f4", 2), ("energy", "<f4"), ("age", "<u4"), ("alive", "<u4"), ("colour", "<u4")])
NL, ACT = 3, 72                                    # src/neural/mod.rs

def main(src, dst, count, seed=1, gw=5552, pick=None):
    f = open(src, "rb"); magic = f.read(8); assert magic == b"NEUR0008", magic
    n, res, tick, per = np.frombuffer(f.read(16), "<u4"); h = int(np.frombuffer(f.read(4), "<u4")[0]); n = int(n); res = int(res)
    q = np.frombuffer(f.read(n * P.itemsize), P); live = np.flatnonzero(q["alive"])
    fixed = n * NL * h * 4 + n * ACT * 4; start = f.tell() + fixed
    field = os.path.getsize(src) - start - len(live) * gw * 4
    assert field > 0 and field % (res * res * 4) == 0, "genome size does not match this file"
    r = np.random.default_rng(seed); pick = np.sort(r.choice(len(live), count, replace=False) if pick is None else pick); count = len(pick)
    out = np.zeros(n, P); out["alive"][:count] = 1; out["energy"][:count] = 1
    out["pos"][:count] = r.uniform(-1, 1, (count, 2)); out["colour"][:count] = q["colour"][live[pick]]
    gen = np.memmap(src, "<u4", "r", start + field, (len(live), gw))
    with open(dst, "wb") as g:
        g.write(magic); g.write(np.array([n, res, 0, per], "<u4").tobytes()); g.write(np.array([h], "<u4").tobytes())
        g.write(out.tobytes())
        for left in (fixed + field,):
            while left: k = min(left, 1 << 26); g.write(bytes(k)); left -= k
        for a in range(0, count, 4096): g.write(gen[pick[a:a + 4096]].tobytes())
    print(f"{src}: tick {tick}, {len(live)} alive -> {count} scattered, field {field // (res * res * 4)} planes")

if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]), *[int(v) for v in sys.argv[4:]])

