"""Print the arg list (JSON) for the overnight big run: the 4.5x-predation tissue recipe on a 4x-area world.

  python tools/bignight_args.py --res 512 --slots 768000 > runs/bignight/args.json
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import world_search as ws
from ablate_cells import KNOCKOUTS

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=512); ap.add_argument("--slots", type=int, default=768000)
ap.add_argument("--knockout", default="tile-pred45"); ap.add_argument("--seed-off", type=int, default=0)
ap.add_argument("--state", default="runs/wsearch7-wild/state.json"); ap.add_argument("--world", default="w00223")
a = ap.parse_args()
w = [x for x in json.loads(Path(a.state).read_text(encoding="utf-8-sig"))["worlds"] if x["id"] == a.world][0]
ws.RES = a.res
ov = {**KNOCKOUTS[a.knockout][0], "n-max": a.slots, "particles": a.slots}
args = ws.world_args({**w["params"], **ov}, w["seed"] + a.seed_off, "VIDEO", ticks=1000, frames=5)
for k, v in ov.items():
    if f"--{k}" in args:
        args[args.index(f"--{k}") + 1] = str(v)
    else:
        args += [f"--{k}", str(v)]
# the chunk runner sets these per chunk
for k in ("ticks", "frames", "frame-every", "video", "size"):
    i = args.index(f"--{k}"); del args[i:i + 2]
print(json.dumps(args))
