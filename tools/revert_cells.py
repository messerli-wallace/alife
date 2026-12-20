"""Reverse knockouts: take a world whose cells build bodies off the food patches, put each changed setting back to
its ancestor's value one at a time, and see which reverts send the cells back onto the patches (on-sun share).

  python tools/revert_cells.py --state runs/wsearch17-selfmade/state.json --world w00022 \
      --ancestor runs/cross/seed-clock.json --jobs 6 --out runs/revert-w22
"""
import argparse, json, re, subprocess, sys, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import world_search as ws


def onsun(log):
    m = re.findall(r"on-sun ([\d.]+)%", log)
    return float(m[-1]) if m else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--world", required=True)
    ap.add_argument("--ancestor", required=True); ap.add_argument("--exe", default="target-q/release/alife.exe")
    ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--out", default="runs/revert")
    ap.add_argument("--rel", type=float, default=0.15, help="a setting counts as changed past this relative difference")
    a = ap.parse_args()
    w = [x for x in json.loads(Path(a.state).read_text(encoding="utf-8-sig"))["worlds"] if x["id"] == a.world][0]
    anc = json.loads(Path(a.ancestor).read_text(encoding="utf-8-sig"))["worlds"][0]["params"]
    p = w["params"]
    changed = []
    for k in sorted(set(p) | set(anc)):
        x, y = anc.get(k), p.get(k)
        if x is None or y is None:
            continue
        try:
            if abs(float(x) - float(y)) > a.rel * max(abs(float(x)), abs(float(y)), 1e-9):
                changed.append(k)
        except ValueError:
            pass
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    exe = str(Path(a.exe).resolve())

    def run(name, q):
        args = ws.world_args(q, w["seed"], str(out / f"{name}.mp4"), ticks=ws.TICKS, frames=25)
        for k in ("clock",):  # FIXED never overrides these, but keep the world's own value explicit
            if f"--{k}" in args: args[args.index(f"--{k}") + 1] = str(q.get(k, 0))
        log = subprocess.run([exe] + args, capture_output=True, text=True).stdout
        (out / f"{name}.log").write_text(log)
        st = ws.stats(log)
        return name, onsun(log), st

    jobs = [("world", dict(p))] + [(f"revert-{k}", {**p, k: anc[k]}) for k in changed]
    res = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f in cf.as_completed([ex.submit(run, n, q) for n, q in jobs]):
            n, o, st = f.result()
            res[n] = (o, st)
            print(f"{n:28s} on-sun {o:5.1f}%  pop {st.get('pop', 0):6.0f}  in-groups {st.get('in_groups', 0):3.0f}%  "
                  f"swim {st.get('swimmers', 0):4.0f}", flush=True)
    base = res["world"][0]
    print(f"\n{a.world} on-sun {base:.1f}%; reverts that send cells back onto the patches:")
    for n, (o, st) in sorted(res.items(), key=lambda r: -r[1][0]):
        k = n.replace("revert-", "")
        if n != "world":
            print(f"  {k:20s} {anc.get(k)!s:>10} (was {p.get(k)!s:>10})  on-sun {o:5.1f}%  ({o - base:+.1f})")
    (out / "summary.json").write_text(json.dumps({n: [o, st] for n, (o, st) in res.items()}, indent=1))


if __name__ == "__main__":
    main()
