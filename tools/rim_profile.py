"""Radial colour profile of bodies in an .alr replay: is there a rim of different behaviour?

Bodies = connected occupied squares on a coarse grid (8-neighbour). For each body of >= MIN cells,
each cell's radius is its distance from the body centroid over the body's 90th-percentile distance.
Reports, per radius bin, the mean "redness" (R - max(G, B)) / max(R, 1): with --colour-mode 4 and
predation, hard biters are drawn red, so this is the bite profile from core to edge.

usage: python -I tools/rim_profile.py run.alr [--last 20] [--grid 64] [--min 50]
"""
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_to_video import frames  # noqa: E402

def label(occ):
    """8-neighbour connected components of a boolean grid (flood fill)."""
    h, w = occ.shape
    lab = np.zeros((h, w), int)
    n = 0
    for y0, x0 in zip(*np.nonzero(occ)):
        if lab[y0, x0]:
            continue
        n += 1
        lab[y0, x0] = n
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and occ[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
    return lab, n


def bodies(xy, grid):
    gx = np.clip(((xy[:, 0] + 1) / 2 * grid).astype(int), 0, grid - 1)
    gy = np.clip(((xy[:, 1] + 1) / 2 * grid).astype(int), 0, grid - 1)
    occ = np.zeros((grid, grid), bool)
    occ[gy, gx] = True
    lab, n = label(occ)
    return lab[gy, gx], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("alr")
    ap.add_argument("--last", type=int, default=20)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--min", type=int, default=50)
    a = ap.parse_args()
    fr = list(frames(a.alr))[-a.last:]
    edges = np.array([0, 0.25, 0.5, 0.75, 1.0, 9.0])
    tot = np.zeros(len(edges) - 1)
    cnt = np.zeros(len(edges) - 1)
    nb = 0
    for _, tick, _, xy, col in fr:
        c = col.astype(np.float32)
        red = (c[:, 0] - np.maximum(c[:, 1], c[:, 2])) / np.maximum(c[:, 0], 1.0)
        lab, n = bodies(xy, a.grid)
        for b in range(1, n + 1):
            m = lab == b
            k = int(m.sum())
            if k < a.min:
                continue
            p = xy[m]
            d = np.linalg.norm(p - p.mean(0), axis=1)
            r = d / max(np.percentile(d, 90), 1e-6)
            idx = np.clip(np.digitize(r, edges) - 1, 0, len(tot) - 1)
            tot += np.bincount(idx, red[m], len(tot))
            cnt += np.bincount(idx, None, len(tot))
            nb += 1
    prof = tot / np.maximum(cnt, 1)
    names = ["0-.25", ".25-.5", ".5-.75", ".75-1", ">1"]
    print(f"{Path(a.alr).stem}: {nb} body-frames, redness by radius  " +
          "  ".join(f"{nm} {v:.3f}" for nm, v in zip(names, prof)) +
          f"   edge-core {prof[3] - prof[0]:+.3f}")


if __name__ == "__main__":
    main()
