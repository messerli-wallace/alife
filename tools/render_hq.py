"""High-quality replay of an ablate_cells / world_search world: same args and seed (the engine is deterministic),
bigger frames, a frame every few ticks and a low CRF, for a smooth short film.

  python tools/render_hq.py --world w00223 --state runs/wsearch7-wild/state.json --knockout cons-dense8-tissue \
      --seed-off 1 --ticks 20000 --every 10 --size 1080 --out runs/hq/tiled-cells.mp4
"""
import argparse, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import world_search as ws
import ablate_cells as ab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="w00223"); ap.add_argument("--state", default="runs/wsearch7-wild/state.json")
    ap.add_argument("--knockout", default="", help="an ablate_cells KNOCKOUTS key applied on top of the world")
    ap.add_argument("--seed-off", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=20000); ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--size", type=int, default=1080); ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--exe", default="target-q/release/alife.exe"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = [x for x in json.loads(Path(a.state).read_text(encoding="utf-8-sig"))["worlds"] if x["id"] == a.world][0]
    ov = ab.KNOCKOUTS[a.knockout][0] if a.knockout else {}
    p = {**w["params"], **ov}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # same args ablate_cells used (ws.TICKS-long run) so the replay matches; only the length and video settings change
    args = ws.world_args(p, w["seed"] + a.seed_off, a.out, ticks=a.ticks, frames=a.ticks // a.every)
    for k, v in ov.items():
        if f"--{k}" in args:
            args[args.index(f"--{k}") + 1] = str(v)
    for k, v in (("size", a.size), ("crf", a.crf), ("frame-every", a.every), ("frames", a.ticks // a.every + 1)):
        if f"--{k}" in args:
            args[args.index(f"--{k}") + 1] = str(v)
        else:
            args += [f"--{k}", str(v)]
    print(" ".join(args[:6]), "...", flush=True)
    r = subprocess.run([str(Path(a.exe).resolve())] + args, capture_output=True, text=True)
    Path(a.out).with_suffix(".log").write_text(r.stdout + r.stderr)
    print("rc", r.returncode, flush=True)


if __name__ == "__main__":
    main()
