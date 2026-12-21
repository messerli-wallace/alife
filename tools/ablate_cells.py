"""Knock-out experiments on a cell-like world: change one condition at a time and measure how cell-like it stays.

Likeness = CLIP similarity of the late frames to w00354 (the same measure world_search --target scores), so
0.94 is w00223 itself and ~0.6-0.75 is typical of non-cell worlds.

  python tools/ablate_cells.py --world w00223 --state runs/wsearch7-wild/state.json --jobs 4 --out runs/ablate
    [--only name1,name2] [--seeds 1]
"""
import argparse, json, subprocess, sys, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import world_search as ws

# name: (overrides, biology analogue). Values are "typical non-cell" settings from the likeness search, or off.
KNOCKOUTS = {
    "baseline":      ({}, "unchanged"),
    "adhesion-off":  ({"cohere": 0.0}, "no cell-cell adhesion (cadherins)"),
    "kin-adh-off":   ({"kin-cohere": 0.0}, "no kin-selective adhesion (homophilic cadherins / sorting)"),
    "steric-off":    ({"steric": 0.0}, "no volume exclusion (particles can overlap)"),
    "motor-off":     ({"nn-motor": 0.0}, "no self-propulsion (no flagella / cytoskeletal motors)"),
    "goldilocks-off": ({"goldilocks": 0.0}, "monotonic chemotaxis instead of seeking a preferred concentration"),
    "chem-push-off": ({"chem-push": 0.0}, "no chemical forces on particles (no osmotic / chemomechanical push)"),
    "push-weak":     ({"push-scale": 40.0}, "weak chemomechanical coupling"),
    "push-sharp-hi": ({"push-sharp": 1.2}, "graded (not switch-like) response to chemicals"),
    "short-life":    ({"lifespan": 6000}, "fast turnover / short lifespan"),
    "mut-hi":        ({"mut-rate": 0.0085}, "high mutation rate (error catastrophe)"),
    "decay-fast-cap": ({"decay-max": 0.1}, "no fast-decaying signals (only long-lived chemicals)"),
    "habitat-off":   ({"biome": 0.0}, "uniform environment (no spatial niches)"),
    "write-low":     ({"write-max": 0.13}, "weak secretion"),
    "move-costly":   ({"e-move": 0.026}, "movement 4x as expensive"),
    "clock-on":      ({"clock": 1}, "internal oscillator input (circadian-like clock)"),
    "brain-cheap":   ({"brain-cost": 1e-5}, "free computation"),
    "suns-many":     ({"n-src": 9}, "food spread over more, smaller sources"),
    # environment: are the ovals the food patches themselves?
    "sun-round":     ({"sun-elong": 1.0}, "round food patches instead of elongated ones"),
    "sun-moving":    ({"sun-speed": 0.000934}, "food patches drift 10x faster"),
    "sun-big":       ({"sun-radius": 0.16}, "food patches twice as wide"),
    # closed-loop energy: decayed food -> pool -> suns. Slow the suns' payout and/or make waste last, so a colony that
    # re-eats its own leftovers before they decay (local recycling, syntrophy) can live away from the patches
    "pay-slow":      ({"recycle-rate": 0.1}, "nutrient return to hotspots slowed 10x"),
    "pay-vslow":     ({"recycle-rate": 0.02}, "nutrient return to hotspots slowed 50x"),
    "waste-lasts":   ({"decay-max": 0.05}, "secretions persist (slow decay)"),
    "pay-slow+lasts": ({"recycle-rate": 0.1, "decay-max": 0.05}, "slow return + persistent secretions"),
    "pay-vslow+lasts": ({"recycle-rate": 0.02, "decay-max": 0.05}, "very slow return + persistent secretions"),
    "lasts+clock":   ({"decay-max": 0.05, "clock": 1}, "persistent secretions + evolvable brain clock"),
    # the one escaping seed cut its writes 0.13 -> 0.02 and stored energy (E 0.7 -> 2.2): store, don't secrete
    "write-0.05":    ({"write-max": 0.05}, "secretion capped low (energy kept inside)"),
    "write-0.02":    ({"write-max": 0.02}, "secretion capped very low"),
    "write-0.05+clock": ({"write-max": 0.05, "clock": 1}, "low secretion + evolvable brain clock"),
    "write-0.02+clock": ({"write-max": 0.02, "clock": 1}, "very low secretion + evolvable brain clock"),
    # both worlds that escaped in wsearch17-selfmade cut max-speed 4 -> ~0.55 (and diet-k 1 -> 0)
    "slow":          ({"max-speed": 0.55}, "slow cells (sessile: can't commute to food)"),
    "slow+clock":    ({"max-speed": 0.55, "clock": 1}, "slow cells + evolvable brain clock"),
    "diet0":         ({"diet-k": 0}, "diet-k 0"),
    "slow+diet0":    ({"max-speed": 0.55, "diet-k": 0}, "slow cells + diet-k 0"),
    # reverse knockouts on wsearch17 w00022 (tools/revert_cells.py): the settings it needs to stay off the patches
    "w22-diet":      ({"diet-k": 0, "absorb-max": 0.43, "clock": 1}, "generalist diet + higher uptake + clock"),
    # Fraser's bodies hold many colours (types) inside a membrane; ours are clonal. Push toward consortia:
    "gen-nokin":     ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0},
                      "generalists that don't favour kin (cohere with any type, bite any type equally)"),
    "gen-diet2":     ({"diet-k": 2, "absorb-max": 0.43, "clock": 1}, "partial specialists: digest their 2 best foods"),
    "gen-excrete":   ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "excrete": 0.8},
                      "generalists that excrete more (more food passed between types)"),
    # every world so far sits at its slot cap (n-max 24000) with E ~2: growth is capped by slots, not food.
    # Fraser runs ~2M. Same world, more slots = denser life.
    "cons-dense4":   ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0,
                       "n-max": 96000, "particles": 96000}, "consortium recipe with 4x the cell slots"),
    "cons-dense8":   ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0,
                       "n-max": 192000, "particles": 192000}, "consortium recipe with 8x the cell slots"),
    "cons-dense8-tissue": ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0,
                            "n-max": 192000, "particles": 192000, "render": 1},
                           "8x slots drawn in the pale tissue look (vs Fraser's tiled cells)"),
    # the tiling is transient: it appears while many types coexist and fades as one lineage takes over
    "tile-mut3":     ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0, "n-max": 192000,
                       "particles": 192000, "render": 1, "mut-rate": 0.009}, "8x tissue + 3x mutation (more diversity)"),
    "tile-pred3":    ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0, "n-max": 192000,
                       "particles": 192000, "render": 1, "predation": 0.013}, "8x tissue + 3x predation (Red Queen)"),
    "tile-pred6":    ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0, "n-max": 192000,
                      "particles": 192000, "render": 1, "predation": 0.026}, "8x tissue + 6x predation"),
    "tile-pred45":   ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0, "n-max": 192000,
                      "particles": 192000, "render": 1, "predation": 0.0195}, "8x tissue + 4.5x predation"),
    "tile-pred12":   ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0, "kin-bite": 0, "n-max": 192000,
                      "particles": 192000, "render": 1, "predation": 0.052}, "8x tissue + 12x predation"),
    "tile-kin05":    ({"diet-k": 0, "absorb-max": 0.43, "clock": 1, "kin-cohere": 0.5, "kin-bite": 0, "n-max": 192000,
                       "particles": 192000, "render": 1}, "8x tissue + weak kin cohesion (types sort into compartments)"),
    "gen-noclock":   ({"diet-k": 0, "absorb-max": 0.43}, "generalist diet + higher uptake, no clock"),
    "absorb-only":   ({"absorb-max": 0.43, "clock": 1}, "higher uptake + clock, specialist diet"),
    "w22-core":      ({"diet-k": 0, "absorb-max": 0.43, "sig-wave": 0.24, "decay-max": 0.3, "satiety": 1.57,
                       "max-speed": 0.57, "clock": 1}, "w00022's six strongest settings + clock"),
    "w22-core+sun":  ({"diet-k": 0, "absorb-max": 0.43, "sig-wave": 0.24, "decay-max": 0.3, "satiety": 1.57,
                       "max-speed": 0.57, "sun-elong": 1.43, "sun-speed": 5.4e-5, "clock": 1},
                      "w00022's settings incl. its rounder, slower suns + clock"),
}


TICKS, FRAMES = 0, 25


def run(name, ov, w, out, exe, seed_off):
    p = {**w["params"], **ov}
    mp4 = out / f"{name}-s{seed_off}.mp4"
    args = ws.world_args(p, w["seed"] + seed_off, str(mp4), ticks=TICKS or ws.TICKS, frames=FRAMES)
    for k, v in ov.items():  # FIXED may hold some keys (e.g. goldilocks): force the knockout value
        if f"--{k}" in args:
            args[args.index(f"--{k}") + 1] = str(v)
        else:
            args += [f"--{k}", str(v)]
    log = subprocess.run([exe] + args, capture_output=True, text=True).stdout
    (out / f"{name}-s{seed_off}.log").write_text(log)
    return name, seed_off, mp4, ws.stats(log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="w00223"); ap.add_argument("--state", default="runs/wsearch7-wild/state.json")
    ap.add_argument("--exe", default="target-p/release/alife.exe"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="runs/ablate"); ap.add_argument("--only", default="")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--target", default="tools/search/targets/w00354-z.json")
    ap.add_argument("--ticks", type=int, default=0, help="run length (default: the search's screen length)")
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--seed-start", type=int, default=0, help="first seed offset (to extend a screen with new seeds)")
    ap.add_argument("--no-baseline", action="store_true", help="skip the baseline runs")
    a = ap.parse_args()
    global TICKS, FRAMES
    TICKS, FRAMES = a.ticks, a.frames
    w = [x for x in json.loads(Path(a.state).read_text(encoding="utf-8-sig"))["worlds"] if x["id"] == a.world][0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clip = ws.Clip()
    tz = json.loads(Path(a.target).read_text())["z"]
    todo = [k for k in KNOCKOUTS if not a.only or k in a.only.split(",") or (k == "baseline" and not a.no_baseline)]
    res = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(run, k, KNOCKOUTS[k][0], w, out, a.exe, s) for k in todo
                for s in range(a.seed_start, a.seed_start + a.seeds)]
        for f in cf.as_completed(futs):
            name, s, mp4, st = f.result()
            fr = ws.frames_of(mp4)
            if len(fr) < 6 or st.get("pop", 0) < 300:
                lk = 0.0
            else:
                Z = clip.img(fr); late = Z[len(Z) // 2:]
                lk = sum(ws.dot(z, tz) for z in late) / len(late)
            res.setdefault(name, []).append((lk, st))
            print(f"{name:15s} s{s} likeness {lk:.3f} pop {st.get('pop', 0):6.0f} groups {st.get('groups', 0):4.0f} "
                  f"in-groups {st.get('in_groups', 0):3.0f}% swim {st.get('swimmers', 0):4.0f}", flush=True)
    bl = res.get("baseline", [])
    base = sum(r[0] for r in bl) / len(bl) if bl else 0.0  # --no-baseline: changes are vs 0
    print(f"\n{'knockout':15s} {'likeness':>8s} {'change':>7s}  biology")
    rows = sorted(((k, sum(r[0] for r in v) / len(v)) for k, v in res.items()), key=lambda r: r[1])
    for k, lk in rows:
        print(f"{k:15s} {lk:8.3f} {lk - base:+7.3f}  {KNOCKOUTS[k][1]}")
    (out / "summary.json").write_text(json.dumps({k: [[r[0], r[1]] for r in v] for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
