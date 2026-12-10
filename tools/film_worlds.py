"""Re-run chosen worlds from runs/search/state.json (same params and seed) and film them.

  python tools/film_worlds.py w0006 w0028 --zoom 3 --follow w0024
"""
import argparse, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "tools"))
from universe_search import FIXED, TICKS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+")
ap.add_argument("--exe", default=str(ROOT / "target-exp4" / "release" / "alife.exe"))
ap.add_argument("--zoom", default="3")
ap.add_argument("--follow", nargs="*", default=[])
ap.add_argument("--ticks", type=int, default=TICKS)
a = ap.parse_args()
s = json.loads((ROOT / "runs" / "search" / "state.json").read_text())
log = ROOT / "runs" / "neural" / "log"
log.mkdir(parents=True, exist_ok=True)
for wid in a.ids:
    w = next(x for x in s["worlds"] if x["id"] == wid)
    args = FIXED.split() + ["--seed", str(1000 + int(wid[1:])), "--ticks", str(a.ticks),
                            "--video", str(log / f"search-{wid}.mp4"), "--size", "720", "--crf", "30",
                            "--frames", "450", "--zoom", a.zoom, "--follow", "1" if wid in a.follow else "0"]
    for k, v in w["params"].items():
        args += [f"--{k}", str(v)]
    r = subprocess.run([a.exe] + args, capture_output=True, text=True, cwd=ROOT)
    print(wid, "ok" if r.returncode == 0 else r.stderr[-400:], flush=True)
