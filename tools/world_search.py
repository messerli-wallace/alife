"""World search v2/v3: a novelty archive over `alife neural` universes, run on several GPUs at once.
v3 = `--physics`: the physics is mutated too, not only the ecology.

After Fraser Price's Dec 11 thread (his project `holon`) and Sakana AI's ASAL (arXiv 2412.17799):
  1. pick a parent from the archive (or a seed / a random point) and mutate its world parameters;
  2. simulate it from scratch and film the whole world while it runs;
  3. embed the late frames with CLIP; find the nearest world already in the archive;
  4. keep it if it is far from everything kept (or the archive is still small); otherwise it replaces its nearest
     neighbour only if it scores higher. Score = ASAL open-endedness (the frames keep changing) plus a small bonus
     for swimming groups. This stands in for Fraser's LLM judge until we have a video judge.

There are no niches chosen by hand: what gets kept is whatever looks new.

Workers are slots on GPUs: `local:N` runs N worlds at once on this machine's GPU; `ssh:HOST:ADAPTER:N` runs N at
once on a remote box (ALIFE_ADAPTER=ADAPTER picks the GPU there; the remote needs a built alife at --remote-exe).

  python tools/world_search.py --gpus local:3 --hours 6
  python tools/world_search.py --gpus local:3,ssh:mybox:04:00:3 --remote-exe '~/alife/bin/alife'
  python tools/world_search.py --sheet        # redraw archive.jpg / recent.jpg only
"""
import argparse, json, math, os, random, re, shlex, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "tools" / "search" / "small-base.txt"
OUT = ROOT / "runs" / "wsearch"
EXE = ROOT / "target" / "release" / ("alife.exe" if os.name == "nt" else "alife")
TICKS, SIZE, RES = 25000, 384, 256

# Every world: energy conservation on, no free sun floor, behaviour colours, no HUD.
FIXED = {"conserve": 1, "sun-base": 0, "colour-mode": 4, "hud": 0, "report-every": 1000, "crf": 23,
         "video-during": 1, "video-tail": 0, "zoom": 1, "follow": 0}

# name, lo, hi, log-scale, int. Ranges bracket the current small-world recipe.
PARAMS = [
    ("sun-amp", 0.008, 0.08, True, False), ("sun-radius", 0.08, 0.4, True, False),
    ("sun-speed", 0.00002, 0.005, True, False), ("n-src", 3, 24, True, True),
    ("predation", 0.003, 0.1, True, False), ("recycle", 0.0, 0.6, False, False),
    ("chem-push", 0.0, 2.0, False, False), ("bite-ahead", 0.0, 3.0, False, False),
    ("pain", 0.0, 2.0, False, False), ("brain-cost", 1e-6, 1e-3, True, False),
    ("move-gain", 0.04, 0.3, True, False), ("damping", 0.3, 0.85, False, False),
    ("nn-motor", 0.1, 1.0, True, False), ("mut-rate", 0.003, 0.05, True, False),
    ("upkeep", 0.0005, 0.004, True, False), ("absorb-max", 0.15, 0.6, True, False),
    ("div-min", 1.0, 2.5, False, False), ("steric", 0.0, 0.6, False, False),
    ("cohere", 0.0, 1.0, False, False), ("kin-bite", 0.002, 0.05, True, False),
    ("clock", 0, 1, False, True), ("tempo", 0.0, 1.0, False, False), ("plast", 0.0, 2.0, False, False),
]
# --physics adds the universe's physics too (Fraser varies these across his searches): how chemicals spread and fade,
# how hard and how far cells push, top speed, wave-like signal channels, crowding, density and cell size.
PHYS = [
    ("diff-min", 0.003, 0.12, True, False), ("diff-max", 0.04, 0.24, True, False),
    ("decay-min", 0.002, 0.06, True, False), ("decay-max", 0.03, 0.4, True, False),
    ("push-scale", 4.0, 80.0, True, False), ("push-r", 1.2, 4.0, False, False),
    ("max-speed", 0.2, 2.0, True, False), ("field-scale", 0.8, 4.0, True, False),
    ("range-max", 3.0, 12.0, False, False), ("steric-r", 1, 2, False, True),
    ("write-max", 0.04, 0.4, True, False), ("e-move", 0.015, 0.2, True, False),
    ("kin-cohere", 0.0, 4.0, False, False), ("sun-elong", 1.0, 6.0, True, False),
    ("sig-wave", 0.0, 0.5, False, False), ("n-init", 4000, 24000, True, True),
    ("cell-r", 0.6, 2.4, True, False),
]
PHYS_DEFAULT = {"diff-min": 0.04, "diff-max": 0.22, "decay-min": 0.015, "decay-max": 0.16, "push-scale": 20.0,
                "push-r": 2.2, "max-speed": 0.6, "field-scale": 2.0, "range-max": 6.5, "steric-r": 1,
                "write-max": 0.14, "e-move": 0.06, "kin-cohere": 2.0, "sun-elong": 1.0, "sig-wave": 0.0,
                "n-init": 24000, "cell-r": 1.25}
# --wild: much wider physics and whole mechanics switched on or off -- extra sun channels, jumping suns, seasons,
# field forces, signed writes, catalysts, minerals, merging, gene transfer, signal pull, ageing, no wrap.
WILD_PHYS = {  # replaces the PHYS ranges
    "diff-min": (0.0005, 0.2), "diff-max": (0.01, 0.4), "decay-min": (0.0005, 0.1), "decay-max": (0.01, 0.6),
    "push-scale": (1.0, 200.0), "push-r": (1.0, 6.0), "max-speed": (0.05, 4.0), "field-scale": (0.5, 6.0),
    "range-max": (2.0, 20.0), "write-max": (0.01, 0.8), "e-move": (0.005, 0.4), "kin-cohere": (0.0, 8.0),
    "sun-elong": (1.0, 12.0), "sig-wave": (0.0, 1.0), "n-init": (2000, 24000), "cell-r": (0.4, 3.5),
}
WILD = [
    ("sun-channels", 1, 8, False, True), ("sun-jump", 0, 1, False, True), ("season-flip", 0.0, 1.0, False, False),
    ("field-force", 0.0, 2.0, False, False), ("signed-writes", 0.0, 1.0, False, False),
    ("write-force", 0.0, 2.0, False, False), ("push-grad", 0.0, 2.0, False, False),
    ("catalyst", 0.0, 1.0, False, False), ("mineral-frac", 0.0, 0.6, False, False),
    ("merge", 0.0, 1.0, False, False), ("hgt", 0.0, 0.05, False, False), ("signal-pull", 0.0, 2.0, False, False),
    ("corpse", 0.0, 1.0, False, False), ("satiety", 0.8, 4.0, False, False), ("lifespan", 500, 20000, True, True),
    ("noise", 0.0, 0.3, False, False), ("steric-blur", 0.0, 0.8, False, False), ("push-sharp", 0.3, 4.0, True, False),
    ("push-free", 2.0, 80.0, True, False), ("coop-abs", 0.0, 1.0, False, False), ("age-rate", 0.0, 0.5, False, False),
    ("sun-decay", 0.002, 0.2, True, False), ("wrap", 0, 1, False, True),
    ("poop", 0.0, 5.0, False, False), ("poop-dist", 0.5, 10.0, True, False), ("poop-ch", -2, -1, False, True),
    ("poop-decay", 0.00005, 0.05, True, False),
    ("signals", 4, 20, False, True), ("mut-scale", 0.04, 0.5, True, False), ("div-cost", 0.05, 0.6, True, False),
    ("cull", 0.00005, 0.005, True, False), ("think-every", 1, 4, False, True),
]
WILD_DEFAULT = {"sun-channels": 4, "sun-jump": 0, "season-flip": 0.0, "field-force": 0.0, "signed-writes": 0.0,
                "write-force": 0.0, "push-grad": 0.0, "catalyst": 0.0, "mineral-frac": 0.0, "merge": 0.0, "hgt": 0.0,
                "signal-pull": 0.0, "corpse": 0.65, "satiety": 1.9, "lifespan": 3000, "noise": 0.05,
                "steric-blur": 0.22, "push-sharp": 1.0, "push-free": 24.0, "coop-abs": 0.0, "age-rate": 0.0,
                "sun-decay": 0.021, "wrap": 1, "poop": 0.0, "poop-dist": 2.0, "poop-ch": -1, "poop-decay": 0.0005, "signals": 16, "mut-scale": 0.15, "div-cost": 0.2, "cull": 0.0005, "think-every": 2}
# --crazy (implies --wild): more of the engine's own switches -- waste routing, inherited net state, shared energy
# with kin, write recoil, Physarum-like write trails, other push laws, signed signals, diet focus, extra field
# diffusion substeps (bigger rings/vacuoles), brain depth, softmax gates, one-channel writes, spawning, copy cost.
# Colour mode stays fixed: novelty is judged on the frames, so recolouring would count as "new".
CRAZY = [
    ("waste-mode", 0, 3, False, True), ("inherit", 0, 1, False, True), ("kin-share", 0.0, 0.5, False, False),
    ("recoil", 0.0, 1.0, False, False), ("write-trail", 0.0, 6.0, False, False), ("push-lin", 0.0, 1.0, False, False),
    ("push-prop", 0.0, 1.0, False, False), ("signed-sig", 0.0, 1.0, False, False), ("focus", 0.0, 1.5, False, False),
    ("field-substeps", 0, 8, False, True), ("brain-layers", 1, 3, False, True), ("diet-k", 0, 4, False, True),
    ("gate-softmax", 0.0, 3.0, False, False), ("aim-hard", 0.0, 1.0, False, False), ("excrete", 0.1, 1.0, False, False),
    ("cohere-r", 1.0, 6.0, False, False), ("spawn-n", 20, 2000, True, True), ("sky-sink", 0.0, 0.05, False, False),
    ("bite-tax", 0.1, 0.8, False, False), ("fid-cost", 0.0, 0.2, False, False),
    # habitats, currents (Fraser Dec 14/15: many ecosystems in one world, comets with wakes)
    ("biome", 0.0, 2.5, False, False), ("biome-k", 1, 4, False, True), ("flow-x", 0.0, 0.2, False, False),
    ("flow-y", 0.0, 0.2, False, False), ("drift", 0.0, 1.0, False, False), ("diff-cap", 0.06, 0.25, False, False),
]
CRAZY_DEFAULT = {"waste-mode": 0, "inherit": 0, "kin-share": 0.0, "recoil": 0.0, "write-trail": 0.0, "push-lin": 0.0,
                 "push-prop": 0.0, "signed-sig": 0.0, "focus": 0.0, "field-substeps": 3, "brain-layers": 3,
                 "diet-k": 0, "gate-softmax": 0.0, "aim-hard": 0.0, "excrete": 0.5, "cohere-r": 2.0, "spawn-n": 200,
                 "sky-sink": 0.0, "bite-tax": 0.45, "fid-cost": 0.05,
                 "biome": 0.0, "biome-k": 1, "flow-x": 0.0, "flow-y": 0.0, "drift": 0.0, "diff-cap": 0.25}
SNAP_ZERO = {"kin-share": 0.25, "recoil": 0.5, "write-trail": 3.0, "push-lin": 0.5, "push-prop": 0.5,
             "signed-sig": 0.5, "focus": 0.75, "gate-softmax": 1.5, "aim-hard": 0.5, "sky-sink": 0.025,
             "biome": 0.3, "flow-x": 0.03, "flow-y": 0.03, "drift": 0.1,
             "tempo": 0.15, "plast": 0.3, "cohere": 0.1, "sig-wave": 0.08,  # below this, off
             "season-flip": 0.5, "field-force": 1.0, "signed-writes": 0.5, "write-force": 1.0, "push-grad": 1.0,
             "catalyst": 0.5, "mineral-frac": 0.3, "merge": 0.5, "hgt": 0.025, "signal-pull": 1.0,
             "coop-abs": 0.5, "age-rate": 0.25, "poop": 1.5,
             "sense-mut": 0.3, "div-reg": 1.0}
# --brain (Dec 19 audit, Fraser's spec): heritable senses (which net inputs a cell has, and their cost), brains that
# grow (wide layers, small newcomers, architecture mutation rate and step) and diversity regularization (common
# genome kinds pay more to live). Runs at --brain-width 64 (set by --brain).
BRAIN = [
    ("sense-mut", 0.0, 1.0, False, False), ("sense-cost", 1e-6, 3e-4, True, False),
    ("grow", 2.0, 24.0, True, False), ("grow-step", 1, 4, False, True),
    ("units-lo", 1, 8, False, True), ("units-hi", 8, 64, True, True),
    ("div-reg", 0.0, 8.0, False, False), ("div-reg-w", 0.2, 2.0, True, False),
]
BRAIN_DEFAULT = {"sense-mut": 0.6, "sense-cost": 2e-5, "grow": 8.0, "grow-step": 2, "units-lo": 2, "units-hi": 16,
                 "div-reg": 0.0, "div-reg-w": 0.5}
RANDOM_FRAC, SWIM_BONUS, TADPOLE_W = 0.1, 0.004, 0.0
OSC_W = 0.0
SELF_W = 0.0
# v4 (Dec 19), from the v2 findings (docs/wild-search-findings.md):
#  --tight   drift <= 0.3 and diff-cap >= 0.125 (drift kills swimmers, low caps die more); random worlds start with no
#            habitats or currents, which only enter by mutation or a "graft" onto a world already in the archive
#            (habitats rescue good worlds but kill random ones);
#  --screen  a short first pass; worlds that are already dying never get the full run;
#  score     + late open-endedness (still changing in the second half) + a CLIP "bodies with membranes" term;
#  --surrogate  XGBoost models of p(alive) and open-endedness from every world run so far pick which candidates to
#            simulate (Fraser's Dec 11 thread: cheap surrogates in front of the expensive simulation).
TIGHT, GRAFT, SCREEN = False, 0.2, 0
W_LATE, W_BODY = 0.5, 2.0
BODY_POS = ["a microscope photo of living cells with membranes", "colonies of cells forming bodies with an outer layer",
            "biological tissue under a microscope", "single-celled organisms swimming in water"]
BODY_NEG = ["random coloured noise", "a blank dark image", "static dots scattered at random", "a flat smooth gradient"]
HABITAT = ("biome", "biome-k", "flow-x", "flow-y", "drift")
# --target: reference films (e.g. w00354, cells with membranes and structure inside); a world scores W_TGT x the CLIP
# similarity of its late frames to theirs -- ASAL's "supervised target", with our own best world as the prompt
TARGET_Z, W_TGT = None, 2.0

RECIPE = {"sun-amp": 0.025, "sun-radius": 0.2, "sun-speed": 0.0001, "n-src": 8, "predation": 0.035,
          "recycle": 0.25, "chem-push": 1.0, "bite-ahead": 1.5, "pain": 1.0, "brain-cost": 1e-5,
          "move-gain": 0.1, "damping": 0.65, "nn-motor": 0.42, "mut-rate": 0.01, "upkeep": 0.0015,
          "absorb-max": 0.36, "div-min": 1.6, "steric": 0.32, "cohere": 0.0, "kin-bite": 0.015,
          "clock": 0, "tempo": 0.0, "plast": 0.0}
SEEDS = [RECIPE, {**RECIPE, "clock": 1}, {**RECIPE, "plast": 2.0}, {**RECIPE, "chem-push": 2.0},
         {**RECIPE, "tempo": 1.0, "clock": 1}]

MIN_ARCHIVE = 24        # keep everything until the archive has this many
NN_QUANTILE = 0.4       # "far" = farther than this quantile of the archive's own nearest-neighbour distances
MAX_ARCHIVE = 400


def norm(p):
    out = []
    for name, lo, hi, lg, _ in PARAMS:
        v = float(p.get(name, PHYS_DEFAULT.get(name, WILD_DEFAULT.get(name, CRAZY_DEFAULT.get(name, BRAIN_DEFAULT.get(name, lo))))))
        out.append((math.log(max(v, lo)) - math.log(lo)) / (math.log(hi) - math.log(lo)) if lg else (v - lo) / (hi - lo))
    return out


def denorm(x):
    p = {}
    for (name, lo, hi, lg, it), u in zip(PARAMS, x):
        u = min(max(u, 0.0), 1.0)
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if lg else lo + u * (hi - lo)
        if name in SNAP_ZERO and v < SNAP_ZERO[name]:
            v = 0.0
        p[name] = int(round(v)) if it else float(f"{v:.6g}")
    return p


def mutate(p, sigma):
    return denorm([u + random.gauss(0, sigma) for u in norm(p)])


def base_args():
    words = BASE.read_text(encoding="utf-8-sig").split()
    assert words[0] == "neural"
    return {words[i].lstrip("-"): words[i + 1] for i in range(1, len(words), 2)}


def world_args(p, seed, video, ticks=None, frames=25):
    d = base_args()
    d.update({k: str(v) for k, v in p.items()})
    d.update({k: str(v) for k, v in FIXED.items()})   # last: --motor-off must win over a seed's own nn-motor
    for lo_k, hi_k in (("diff-min", "diff-max"), ("decay-min", "decay-max")):
        if lo_k in p:  # keep each range the right way round
            d[hi_k] = str(max(float(d[hi_k]), float(d[lo_k]) + 0.005))
    if RES != int(d["res"]):  # bigger world, same density: cells scale with the area
        n = str(int(float(d["n-init"]) * (RES / int(d["res"])) ** 2))
        d.update({"res": str(RES), "n-init": n, "particles": n, "n-max": n})
    ticks = ticks or TICKS
    fe = max(1, ticks // frames)  # 25 frames across the run, whatever its length
    d.update({"seed": str(seed), "ticks": str(ticks), "frames": str(ticks // fe + 1),
              "frame-every": str(fe), "size": str(SIZE), "video": video})
    return ["neural"] + [x for k, v in d.items() for x in (f"--{k}", v)]


# --- workers ------------------------------------------------------------------------------

def wsl_path(p):
    p = str(Path(p).resolve())
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/") if os.name == "nt" else p


def ssh_cmd(args):  # on Windows the ssh keys live in WSL
    return (["wsl", "-e"] if os.name == "nt" else []) + args


class Slot:
    def __init__(self, spec, remote_exe, remote_dir):
        f = spec.split(":")
        self.kind = f[0]
        if self.kind == "local":
            self.host, self.adapter = None, None
        else:  # ssh:HOST:BUS:DEV.FN, e.g. ssh:box:04:00
            self.host, self.adapter = f[1], ":".join(f[2:4])
        self.remote_exe, self.remote_dir = remote_exe, remote_dir
        self.name = "local" if self.kind == "local" else f"{self.host}/{self.adapter}"

    def run(self, wid, args_fn, d):
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if self.kind == "local":
            args = args_fn((d / "tl.mp4").as_posix())
            with open(d / "log.txt", "w") as f:
                r = subprocess.run([str(EXE)] + args[0:], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, timeout=14400)
            ok = r.returncode == 0
        else:
            rd = f"{self.remote_dir}/{wid}"
            args = args_fn(f"{rd}/tl.mp4")
            cmd = (f"mkdir -p {rd} && ALIFE_ADAPTER={self.adapter} {self.remote_exe} "
                   + " ".join(shlex.quote(a) for a in args) + f" > {rd}/log.txt 2>&1")
            r = subprocess.run(ssh_cmd(["ssh", self.host, cmd]), capture_output=True, text=True, timeout=5400)
            ok = r.returncode == 0
            for fn in ("tl.mp4", "log.txt"):
                subprocess.run(ssh_cmd(["scp", "-q", f"{self.host}:{rd}/{fn}", wsl_path(d / fn)]), timeout=600)
            subprocess.run(ssh_cmd(["ssh", self.host, f"rm -rf {rd}"]), timeout=120)
        return ok and (d / "tl.mp4").exists(), round(time.time() - t0)


# --- footage ------------------------------------------------------------------------------

def frames_of(mp4):
    from PIL import Image
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(mp4), "-vf", "scale=224:224",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    n = len(raw) // (224 * 224 * 3)
    return [Image.frombytes("RGB", (224, 224), raw[i * 150528:(i + 1) * 150528]) for i in range(n)]


class Clip:
    def __init__(self):
        import torch, open_clip
        self.torch = torch
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model.eval()
        self.pos = self.neg = None

    def img(self, images):
        with self.torch.no_grad():
            z = self.model.encode_image(self.torch.stack([self.pre(i) for i in images]))
            return (z / z.norm(dim=-1, keepdim=True)).tolist()

    def text(self, prompts):
        import open_clip
        with self.torch.no_grad():
            z = self.model.encode_text(open_clip.get_tokenizer("ViT-B-32")(prompts))
            return (z / z.norm(dim=-1, keepdim=True)).tolist()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def stats(log):
    pops = [int(m) for m in re.findall(r"pop +(\d+)", log)]
    g = re.findall(r"groups (\d+)  mean (\d+)  largest (\d+)  in-groups (\d+)%  pol ([\d.]+)  swimmers (\d+)  comets (\d+)", log)
    last = [float(x) for x in g[-1]] if g else [0] * 7
    tp = re.findall(r"tadpoles (\d+)  tadpole-best ([\d.]+)", log)
    tad = {"tadpoles": float(tp[-1][0]), "tadpole_best": float(tp[-1][1])} if tp else {}
    bt = re.findall(r"^beat ([\d.]+) period (\d+)(?: swing ([\d.]+))?", log, re.M)
    if bt:  # --osc: the engine's tail-beat score (velocity autocorrelation dip + rebound)
        # a rhythm only counts at full weight once particles swing >= 1 grid square each way (crowd jitter: ~0.1)
        swing = float(bt[-1][2] or 0.0)
        tad.update({"beat": float(bt[-1][0]) * min(1.0, swing), "beat_raw": float(bt[-1][0]), "swing": swing,
                    "beat_period": float(bt[-1][1])})
    bb = re.findall(r"^beaters ([\d.]+)% n (\d+) line-swingers (\d+) period ([\d.]+) swing ([\d.]+) flat ([\d.]+)", log, re.M)
    if bb:  # per-cell beaters (a tail is a few % of the cells; the pooled beat above averages it away)
        frac, n, nl, per, sw, fl = (float(x) for x in bb[-1])
        # full marks at 2% of cells beating, swinging >= 1 square, along a line (flat 0) rather than round in loops
        tad.update({"beat": min(1.0, frac / 2.0) * min(1.0, sw) * (1.0 - fl), "beaters": frac, "line_swingers": nl,
                    "beat_period": per, "swing": sw, "flat": fl})
    fl = re.findall(r"^flippers ([\d.]+)%", log, re.M)
    if fl:  # step-level seesaw (Fraser's slow-motion clip: particles reverse within a step or two); full marks at 20%
        tad["flippers"] = float(fl[-1])
        tad["beat"] = max(tad.get("beat", 0.0), min(1.0, tad["flippers"] / 20.0))
    os_ = re.findall(r"^\s*on-sun ([\d.]+)%", log, re.M)
    if os_:  # share of cells standing on a food patch (the OG "cells" were patch-filling colonies: ~77%)
        tad["on_sun"] = float(os_[-1])
    lk = re.findall(r"ledger: .*total ([-\d.]+) .*pool corrected by ([-+][\d.]+)", log)
    if lk:  # energy made from nothing since the last report, as a share of the budget (slow rounding losses are fine)
        tad["leak"] = max(-float(lk[-1][1]), 0.0) / max(float(lk[-1][0]) + float(lk[-1][1]), 1.0)
    sl = re.findall(r"^slosh ([\d.]+) rods (\d+)(?: cells ([\d.]+)% width ([\d.]+) cross ([\d.]+)/64t swing ([\d.]+) widths smooth ([-+\d.]+))?", log, re.M)
    if sl:  # cross-body slosh inside thick rods (what the user pointed at in Fraser's clip); it outranks per-cell
        s = sl[-1]  # jitter, which on its own gave shaking piles, not the sliding strands
        tad["slosh"] = float(s[0]); tad["rods"] = int(s[1])
        if s[2]: tad.update({"rod_cells": float(s[2]), "rod_width": float(s[3]), "rod_cross": float(s[4]), "rod_swing": float(s[5]), "rod_smooth": float(s[6])})
        tad["beat"] = max(tad["slosh"], 0.4 * tad.get("beat", 0.0))
    return {"pop": pops[-1] if pops else 0, **dict(zip(["groups", "mean", "largest", "in_groups", "pol", "swimmers", "comets"], last)), **tad}


def blockiness(im):
    import numpy as np
    b = (np.asarray(im, float) / 255).reshape(8, 28, 8, 28, 3).mean((1, 3))
    return float(np.sqrt(b.var((0, 1)).sum()))


def evaluate(clip, mp4, st):
    fr = frames_of(mp4)
    if len(fr) < 6:
        return None
    lum = [sum(im.convert("L").getdata()) / (224 * 224 * 255) for im in fr]
    if FIXED.get("strict-energy") and st.get("leak", 0.0) > 0.25:
        return None  # living on energy from nothing
    if st["pop"] < 300 or lum[-1] < 0.01:
        return None  # dead or empty
    Z = clip.img(fr)
    late = Z[len(Z) // 2:]
    # ASAL open-endedness: 1 - mean over t of the best match among earlier frames (higher = keeps changing)
    def asal_oe(Z):
        return 1 - sum(max(dot(Z[t], Z[s]) for s in range(t)) for t in range(1, len(Z))) / (len(Z) - 1)
    oe = asal_oe(Z)
    # v4: the same measure over the second half only (the noise-to-structure start no longer counts), and how much
    # the late frames look like cells with bodies rather than noise (CLIP zero-shot, ASAL's "supervised target")
    oe_late = asal_oe(late)
    if clip.pos is None:
        clip.pos, clip.neg = clip.text(BODY_POS), clip.text(BODY_NEG)
    body = sum(max(dot(z, t) for t in clip.pos) - max(dot(z, t) for t in clip.neg) for z in late) / len(late)
    score = oe + W_LATE * oe_late + W_BODY * body + min(75 * SWIM_BONUS, SWIM_BONUS * st["swimmers"])
    tgt = sum(dot(z, TARGET_Z) for z in late) / len(late) if TARGET_Z else 0.0
    score += W_TGT * tgt
    # tadpole/jellyfish-shaped swimmers (a round head going first, a thin tail behind): a smooth 0..1 "how close is
    # the best one" term to climb on, plus a bonus per body that passes every test
    score += TADPOLE_W * st.get("tadpole_best", 0.0) + min(0.3, 0.05 * st.get("tadpoles", 0))
    # --osc: Fraser's side-to-side seesaw (particles rocking in the energy basins they dig)
    # a beat counts most in worlds that also swim (Fraser's: a tail beating while the body moves)
    score += OSC_W * st.get("beat", 0.0) * (0.3 + 0.7 * min(1.0, st.get("swimmers", 0) / 20.0))
    # --selfmade: bodies the cells build themselves, off the food patches, in groups (not a scattered gas)
    if SELF_W > 0 and "on_sun" in st:
        # and patchy at body scale: spread of the mean colour of 28 px blocks (even carpets 0.03-0.07, ringed cells
        # 0.11-0.26, most Fraser light frames 0.09-0.25), or a carpet of dots would collect the whole bonus
        patch = sum(blockiness(im) for im in fr[len(fr) // 2:]) / len(fr[len(fr) // 2:])
        score += SELF_W * (1.0 - st["on_sun"] / 100.0) * min(1.0, st.get("in_groups", 0) / 40.0) * min(1.0, max(0.0, (patch - 0.05) / 0.08))
    return {"z": unit([sum(c) / len(late) for c in zip(*late)]), "oe": round(oe, 4), "score": round(score, 4), "beat": st.get("beat", 0.0),
            "oe_late": round(oe_late, 4), "body": round(body, 4), "tgt": round(tgt, 4)}


# --- surrogate ----------------------------------------------------------------------------

EXPLORE, SUR_POOL, SUR_REFIT = 0.2, 64, 15


class Surrogate:
    """XGBoost on (normalised world parameters) -> p(world survives) and its open-endedness. Refit every SUR_REFIT
    new worlds on everything run so far plus older searches (--train-from). Picks the best of SUR_POOL candidates
    by p_alive * (predicted oe + 0.05); EXPLORE of the candidates skip it so the models keep seeing surprises."""

    def __init__(self, extra):
        self.extra, self.n_fit, self.ok = extra, -10 ** 9, False

    def fit(self, worlds):
        if self.ok and len(worlds) - self.n_fit < SUR_REFIT:
            return True
        self.n_fit = len(worlds)
        data = [w for w in self.extra + worlds if w.get("fate") not in (None, "failed")]
        live = [w for w in data if "oe" in w]
        alive = [0 if w["fate"] in ("dead", "screened") else 1 for w in data]
        if len(data) < 40 or len(live) < 30 or len(set(alive)) < 2:
            self.ok = False
            return False
        import numpy as np, xgboost as xgb
        kw = dict(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, verbosity=0)
        self.clf = xgb.XGBClassifier(**kw).fit(np.array([norm(w["params"]) for w in data]), np.array(alive))
        # what to climb: the full v4 score (target likeness, bodies, late change) once there are enough worlds scored
        # that way; before that, open-endedness, which every older world has
        tg = [w for w in live if "tgt" in w and "score" in w]
        ys, key = (tg, "score") if len(tg) >= 30 else (live, "oe")
        self.reg = xgb.XGBRegressor(**kw).fit(np.array([norm(w["params"]) for w in ys]),
                                              np.array([w[key] for w in ys]))
        self.key, self.ymin = key, min(w[key] for w in ys)
        self.ok = True
        print(f"  surrogate refit on {len(data)} worlds ({len(live)} alive), climbing {key} on {len(ys)}", flush=True)
        return True

    def best(self, cands):
        import numpy as np
        X = np.array([norm(p) for p, _ in cands])
        pa, po = self.clf.predict_proba(X)[:, 1], self.reg.predict(X)
        v = pa * (po - self.ymin + 0.05)
        i = int(np.argmax(v))
        return cands[i][0], cands[i][1], {"p_alive": round(float(pa[i]), 3), self.key: round(float(po[i]), 4)}


def n_init_of(args):
    return int(float(args[args.index("--n-init") + 1])) if "--n-init" in args else 0


# --- archive ------------------------------------------------------------------------------

class Search:
    def __init__(self, sigma):
        self.lock, self.clip_lock = threading.Lock(), threading.Lock()
        self.sigma = sigma
        f = OUT / "state.json"
        self.s = json.loads(f.read_text()) if f.exists() else {"worlds": [], "archive": [], "next": 0}
        self.clip = None
        self.sur = None

    def save(self):
        (OUT / "state.json").write_text(json.dumps(self.s))

    def raw_candidate(self, n):
        arch = self.s["archive"]
        if n < len(SEEDS):
            return dict(SEEDS[n]), "seed"
        if not arch or random.random() < RANDOM_FRAC:
            p = denorm([random.random() for _ in PARAMS])
            if TIGHT:  # habitats and currents only enter through survivors
                for k in HABITAT:
                    if k in p:
                        p[k] = CRAZY_DEFAULT[k]
            return p, "random"
        par = random.choice(arch)
        if TIGHT and random.random() < GRAFT and any(x[0] == "biome" for x in PARAMS):
            p = dict(par["params"])
            p.update({"biome": round(random.uniform(0.5, 2.0), 4), "biome-k": random.randint(1, 4),
                      "flow-x": round(random.uniform(0.03, 0.12), 4) if random.random() < 0.5 else 0.0,
                      "flow-y": round(random.uniform(0.03, 0.12), 4) if random.random() < 0.5 else 0.0,
                      "drift": round(random.uniform(0.1, 0.3), 4) if random.random() < 0.3 else 0.0})
            return p, f"graft:{par['id']}"
        return mutate(par["params"], self.sigma), par["id"]

    def candidate(self):
        with self.lock:
            wid = f"w{self.s['next']:05d}"
            self.s["next"] += 1
            n = self.s["next"] - 1
            pred = None
            if self.sur is not None and n >= len(SEEDS) and random.random() > EXPLORE \
                    and self.sur.fit(self.s["worlds"]):
                p, parent, pred = self.sur.best([self.raw_candidate(n) for _ in range(SUR_POOL)])
            else:
                p, parent = self.raw_candidate(n)
            self.save()
        return wid, p, parent, random.randrange(1, 10 ** 6), pred

    def threshold(self):
        Z = [a["z"] for a in self.s["archive"]]
        if len(Z) < MIN_ARCHIVE:
            return 0.0
        nn = sorted(1 - max(dot(z, y) for j, y in enumerate(Z) if j != i) for i, z in enumerate(Z))
        return max(0.005, nn[int(NN_QUANTILE * (len(nn) - 1))])

    def consider(self, rec, ev):
        with self.lock:
            arch = self.s["archive"]
            rec.update({k: ev[k] for k in ("oe", "score", "oe_late", "body", "tgt") if k in ev})
            rec["sv"] = 4
            if arch:
                sims = [dot(ev["z"], a["z"]) for a in arch]
                j = max(range(len(arch)), key=lambda i: sims[i])
                rec["nn"], rec["dist"] = arch[j]["id"], round(1 - sims[j], 4)
            else:
                j, rec["dist"] = None, 1.0
            thr = self.threshold()
            entry = {"id": rec["id"], "params": rec["params"], "z": ev["z"], "score": ev["score"], "oe": ev["oe"],
                     "stats": rec["stats"]}
            if len(arch) < MIN_ARCHIVE or rec["dist"] > thr:
                arch.append(entry)
                rec["fate"] = "new"
                if len(arch) > MAX_ARCHIVE:  # drop the lowest scorer
                    arch.remove(min(arch, key=lambda a: a["score"]))
            elif ev["score"] > arch[j]["score"]:
                rec["fate"] = f"replaced {arch[j]['id']}"
                arch[j] = entry
            else:
                rec["fate"] = f"lost to {arch[j]['id']}"
            rec["thr"] = round(thr, 4)
            self.s["worlds"].append(rec)
            self.save()

    def work(self, slot, deadline):
        while time.time() < deadline:
            wid, p, parent, seed, pred = self.candidate()
            d = OUT / "worlds" / wid
            if SCREEN:  # short first pass: a world already dying here never gets the full run
                sd = d / "screen"
                try:
                    ok_s, secs_s = slot.run(wid + "s", lambda v: world_args(p, seed, v, SCREEN, 4), sd)
                except Exception as e:
                    ok_s, secs_s = False, 0
                    sd.mkdir(parents=True, exist_ok=True)
                    (sd / "error.txt").write_text(repr(e))
                st_s = stats((sd / "log.txt").read_text(errors="replace") if (sd / "log.txt").exists() else "")
                n0 = n_init_of(world_args(p, seed, "x.mp4"))
                if not ok_s or st_s["pop"] < max(300, 0.1 * n0):
                    rec = {"id": wid, "parent": parent, "params": p, "seed": seed, "gpu": slot.name, "secs": secs_s,
                           "stats": st_s, "fate": "screened" if ok_s else "failed", "sv": 4}
                    if pred:
                        rec["pred"] = pred
                    with self.lock:
                        self.s["worlds"].append(rec)
                        self.save()
                    print(f"{time.strftime('%H:%M')} {wid} {slot.name:>14} {secs_s:5d}s pop {st_s['pop']:6d} "
                          f"{rec['fate']} at tick {SCREEN}  pred {pred}", flush=True)
                    continue
            try:
                ok, secs = slot.run(wid, lambda v: world_args(p, seed, v), d)
            except Exception as e:  # keep the other slots going
                ok, secs = False, 0
                (d / "error.txt").write_text(repr(e))
            log = (d / "log.txt").read_text(errors="replace") if (d / "log.txt").exists() else ""
            st = stats(log)
            rec = {"id": wid, "parent": parent, "params": p, "seed": seed, "gpu": slot.name, "secs": secs, "stats": st}
            if pred:
                rec["pred"] = pred
            ev = None
            if ok:
                with self.clip_lock:
                    if self.clip is None:
                        self.clip = Clip()
                    ev = evaluate(self.clip, d / "tl.mp4", st)
            if ev is None:
                rec["fate"] = "dead" if ok else "failed"
                with self.lock:
                    self.s["worlds"].append(rec)
                    self.save()
            else:
                self.consider(rec, ev)
            print(f"{time.strftime('%H:%M')} {wid} {slot.name:>14} {secs:5d}s pop {st['pop']:6d} swim {st['swimmers']:4.0f} "
                  f"{rec.get('fate')}  dist {rec.get('dist', '-')} thr {rec.get('thr', '-')} score {rec.get('score', '-')}"
                  f"  [archive {len(self.s['archive'])}]", flush=True)
            if len(self.s["worlds"]) % 6 == 0:
                with self.lock:
                    sheets(self.s)


def last_frame(mp4, size=240):
    from PIL import Image
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-sseof", "-0.2", "-i", str(mp4), "-frames:v", "1",
                          "-vf", f"scale={size}:{size}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return Image.frombytes("RGB", (size, size), raw[:size * size * 3]) if len(raw) >= size * size * 3 else None


def grid(items, path, cols=8, size=240):
    from PIL import Image, ImageDraw
    tiles = []
    for wid, label in items:
        im = last_frame(OUT / "worlds" / wid / "tl.mp4", size)
        if im is None:
            continue
        ImageDraw.Draw(im).text((4, size - 14), label, fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (size * cols, size * rows))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * size, (i // cols) * size))
    out.save(path, quality=85)


def sheets(s):
    arch = sorted(s["archive"], key=lambda a: -a["score"])
    grid([(a["id"], f"{a['id']} s{a['score']:.2f} sw{a['stats']['swimmers']:.0f}") for a in arch[:64]], OUT / "archive.jpg")
    recent = [w for w in s["worlds"] if w.get("fate") not in ("failed",)][-32:]
    grid([(w["id"], f"{w['id']} {w.get('fate', '')[:12]}") for w in recent], OUT / "recent.jpg")


def main():
    global SELF_W
    global TICKS, RES, OUT, EXE, PARAMS, PHYS, SEEDS, RANDOM_FRAC, SWIM_BONUS, TADPOLE_W, OSC_W, TIGHT, SCREEN, CRAZY, TARGET_Z, GRAFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="local:3", help="comma list: local:N, ssh:HOST:BUS:DEV:N")
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--ticks", type=int, default=TICKS)
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--res", type=int, default=RES, help="world size; cell counts scale with the area")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--exe", default=str(EXE))
    ap.add_argument("--remote-exe", default="~/alife/bin/alife")  # symlink kept by ~/alife-update.sh
    ap.add_argument("--remote-dir", default="alife/wsearch")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--physics", action="store_true", help="also mutate the physics (PHYS)")
    ap.add_argument("--wild", action="store_true",
                    help="much wider physics ranges plus whole mechanics switched on/off (implies --physics)")
    ap.add_argument("--crazy", action="store_true", help="--wild plus more engine switches (CRAZY)")
    ap.add_argument("--random", type=float, default=RANDOM_FRAC, help="share of fully random candidates")
    ap.add_argument("--swim-bonus", type=float, default=SWIM_BONUS, help="score per swimmer (capped at 75 swimmers)")
    ap.add_argument("--tadpole", type=float, default=TADPOLE_W,
                    help="weight of the tadpole-shape score (needs an engine that logs tadpole-best)")
    ap.add_argument("--osc", type=float, default=0.0,
                    help="weight of the tail-beat score: every world runs --osc-probe 256 and damping may go down to 0.01")
    ap.add_argument("--seed-from", help="state.json of an earlier search: its best archive worlds become seeds")
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--tight", action="store_true",
                    help="v4 priors: drift <= 0.3, diff-cap >= 0.125, habitats/currents only on archive worlds")
    ap.add_argument("--screen", type=int, default=0, help="ticks of a short first pass that drops dying worlds")
    ap.add_argument("--surrogate", action="store_true", help="XGBoost picks which candidates to simulate")
    ap.add_argument("--train-from", default="", help="comma list of older state.json files for the surrogate")
    ap.add_argument("--target", default="", help="comma list of reference timelapses to score likeness to")
    ap.add_argument("--selfmade", type=float, default=0.0,
                    help="weight for bodies built off the food patches: (1 - on-sun share) x min(1, in-groups/40%%)")
    ap.add_argument("--graft", type=float, default=GRAFT, help="with --tight: chance a candidate is a habitat graft")
    ap.add_argument("--seed-ids", default="", help="world ids from --seed-from's worlds to seed first (e.g. w00354)")
    ap.add_argument("--brain", action="store_true",
                    help="heritable senses, growing brains (width 64) and diversity regularization (BRAIN)")
    ap.add_argument("--motor-off", action="store_true",
                    help="nn-motor 0 in every world: no movement output, cells move only by what they absorb (Fraser)")
    ap.add_argument("--slots", type=int, default=0,
                    help="cell slots (n-max and particles) in every world; worlds sit at the 24k default cap while "
                         "still well fed, and 4-8x the slots grows dense bodies and tissue")
    ap.add_argument("--conserved", action="store_true",
                    help="no free energy: cells compete only through the field (crowd-share 2, strict-energy 1), the energy "
                         "budget and a world-wide background light are searched, and worlds that leak are dropped")
    ap.add_argument("--render", type=int, default=-1,
                    help="engine render mode for every world (1 = pale 'tissue' like Fraser's light videos), so the "
                         "likeness target is compared in the same look")
    a = ap.parse_args()
    if a.render >= 0:
        FIXED["render"] = a.render
    if a.slots:
        FIXED["n-max"] = a.slots
        FIXED["particles"] = a.slots
    TIGHT, SCREEN, GRAFT = a.tight, a.screen, a.graft
    if TIGHT:
        CRAZY = [("drift", 0.0, 0.3, False, False) if c[0] == "drift" else
                 ("diff-cap", 0.125, 0.25, False, False) if c[0] == "diff-cap" else c for c in CRAZY]
    RANDOM_FRAC, SWIM_BONUS, TADPOLE_W, OSC_W = a.random, a.swim_bonus, a.tadpole, a.osc
    SELF_W = a.selfmade
    if OSC_W > 0:
        FIXED["osc-probe"] = 256
        PARAMS = [("damping", 0.01, 0.85, True, False) if q[0] == "damping" else q for q in PARAMS]
    a.wild = a.wild or a.crazy
    if a.wild:
        a.physics = True
        PHYS = [(n, *WILD_PHYS.get(n, (lo, hi)), lg, it) for n, lo, hi, lg, it in PHYS]
    if a.physics:
        PARAMS = PARAMS + PHYS
        SEEDS = [{**PHYS_DEFAULT, **s} for s in SEEDS]
    if OSC_W > 0:
        # the step-level seesaw needs a push strong enough to cross a field dip in a step or two: move-gain ~1
        # (runs/osc/fast/g10d6: 25% flippers at 1.04 vs ~2% at 0.1-0.3), with max-speed high enough not to clip it
        wide = {"move-gain": (0.04, 1.5), "max-speed": (0.2, 8.0)}
        PARAMS = [(q[0], *wide[q[0]], *q[3:]) if q[0] in wide else q for q in PARAMS]
        # MD-style overshoot (Fraser: "molecular dynamics codes are very prone to spurious oscillations"): a soft push
        # cap above 1 lets steep grooves be overshot in one step while weak forces stay put; 1 = the old engine
        PARAMS = PARAMS + [("acc-cap", 1.0, 12.0, True, False)]
    if a.wild:
        PARAMS = PARAMS + WILD
        SEEDS = [{**WILD_DEFAULT, **s} for s in SEEDS]
    if a.crazy:
        PARAMS = PARAMS + CRAZY
        SEEDS = [{**CRAZY_DEFAULT, **s} for s in SEEDS]
    if a.seed_from:
        st0 = json.loads(Path(a.seed_from).read_text())
        old = st0.get("archive", [])
        best = sorted(old, key=lambda w: -w["score"])[:a.n_seeds]
        SEEDS = [{**(PHYS_DEFAULT if a.physics else {}), **w["params"]} for w in best] + SEEDS
        if a.seed_ids:
            byid = {w["id"]: w for w in st0.get("worlds", []) + old}
            SEEDS = [{**(PHYS_DEFAULT if a.physics else {}), **byid[i]["params"]}
                     for i in a.seed_ids.split(",") if i in byid] + SEEDS
    if a.brain:
        # brains must be cheap enough to grow (w00223's 9e-4/unit pruned them to ~1k params), and ~30% of worlds
        # have no movement output (nn-motor snaps to 0 below 0.2): Fraser's chemistry-only motion
        PARAMS = [(n, lo, 1e-4, lg, it) if n == "brain-cost" else q for q in PARAMS for (n, lo, hi, lg, it) in [q]]
        SNAP_ZERO["nn-motor"] = 0.2
        PARAMS = PARAMS + BRAIN
        FIXED["brain-width"] = 64
        SEEDS = [{**BRAIN_DEFAULT, **s} for s in SEEDS]
    if a.motor_off:
        PARAMS = [q for q in PARAMS if q[0] != "nn-motor"]
        FIXED["nn-motor"] = 0
        SEEDS = [{k: v for k, v in s.items() if k != "nn-motor"} for s in SEEDS]
    if a.conserved:
        # 8x-density worlds under crowd-share 1 made up to 1000x their energy budget by overdraw (Dec 21)
        FIXED.update({"crowd-share": 2, "strict-energy": 1})
        FIXED.pop("sun-base", None)
        PARAMS = [("recycle", 0.3, 12.0, True, False) if q[0] == "recycle" else q for q in PARAMS]
        # Under suns that stay put every body is a sun patch (tools/sun_overlay.py). Small suns that move on every
        # ~1000 ticks, or a faint light everywhere, leave bodies standing in the dark: search that timescale.
        light = [("sun-base", 0.00003, 0.02, True, False), ("sun-jump", 30, 30000, True, True),
                 ("spawn-pool", 0.001, 0.1, True, False), ("sun-radius", 0.04, 0.3, True, False), ("n-src", 3, 64, True, True)]
        PARAMS = [q for q in PARAMS if q[0] not in {x[0] for x in light}] + light
        SNAP_ZERO.update({"sun-base": 0.0001, "sun-jump": 60})
        SEEDS = [{**s, "recycle": 3.0, "sun-radius": 0.06, "n-src": 20, "spawn-pool": 0.01, "sun-base": b, "sun-jump": j}
                 for s in SEEDS for b, j in ((0.0, 1000), (0.0004, 0), (0.0002, 3000))]
    TICKS, RES, OUT, EXE = a.ticks, a.res, Path(a.out), Path(a.exe)
    OUT.mkdir(parents=True, exist_ok=True)
    srch = Search(a.sigma)
    if a.target:
        srch.clip = Clip()
        zs = []
        for f in a.target.split(","):
            if f.endswith(".json"):  # a saved embedding (videos are not in git)
                zs.append(json.loads(Path(f).read_text())["z"])
                continue
            fr = frames_of(f)
            zs += srch.clip.img(fr[len(fr) // 2:])
        TARGET_Z = unit([sum(c) / len(zs) for c in zip(*zs)])
        print(f"target: {a.target} ({len(zs)} frames)", flush=True)
    if a.surrogate:
        extra =[w for f in a.train_from.split(",") if f for w in json.loads(Path(f).read_text())["worlds"]]
        srch.sur = Surrogate(extra)
    if a.sheet:
        sheets(srch.s)
        return
    slots = []
    for spec in a.gpus.split(","):
        *head, n = spec.split(":")
        slots += [Slot(":".join(head), a.remote_exe, a.remote_dir) for _ in range(int(n))]
    deadline = time.time() + a.hours * 3600
    ts = [threading.Thread(target=srch.work, args=(s, deadline)) for s in slots]
    for i, t in enumerate(ts):
        t.start()
        time.sleep(2)
    for t in ts:
        t.join()
    sheets(srch.s)
    print("done:", len(srch.s["worlds"]), "worlds,", len(srch.s["archive"]), "in archive")


if __name__ == "__main__":
    main()
