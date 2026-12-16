"""Rebuild an `alife neural` command line from the `neural: Cfg { ... }` line a run prints at start.

    python tools/cfg_to_args.py run.log            > args.txt   # flags only (starts with `neural`)
    python tools/cfg_to_args.py run.log --diff other.log          # list settings that differ between two runs

Every numeric/bool setting that `Cfg::set` accepts becomes `--name value` (bools as 1/0). Output paths, replay
and video options are left out, so add your own --ticks/--save/--replay. Check a rebuilt command by running it
and diffing its Cfg line against the original (`--diff`).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"ticks", "replay", "save", "load", "snap", "video", "video_out", "seed_out", "report_every"}


def settable():
    src = (ROOT / "src" / "neural" / "mod.rs").read_text(encoding="utf-8")
    body = src[src.index("fn set(&mut self, k: &str, v: &str)"):]
    body = body[:body.index("\n    }\n")]
    return set(re.findall(r'"([a-z0-9_]+)"', body))


def parse_cfg(path):
    for line in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if "neural: Cfg {" in line:
            line = line[line.index("neural: Cfg {"):]
            inner = line[line.index("{") + 1:line.rindex("}")]
            out = {}
            for m in re.finditer(r"(\w+): (Some\([^)]*\)|None|\"[^\"]*\"|\[[^\]]*\]|[^,]+)", inner):
                out[m.group(1)] = m.group(2).strip()
            return out
    sys.exit(f"no 'neural: Cfg {{' line in {path}")


def to_args(cfg, keys):
    args = ["neural"]
    for k, v in cfg.items():
        if k not in keys or k in SKIP:
            continue
        if v in ("true", "false"):
            v = "1" if v == "true" else "0"
        if not re.fullmatch(r"-?[0-9.eE+-]+", v):
            continue
        args += [f"--{k.replace('_', '-')}", v]
    return args


def main():
    if len(sys.argv) >= 4 and sys.argv[2] == "--diff":
        a, b = parse_cfg(sys.argv[1]), parse_cfg(sys.argv[3])
        diff = [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        for k, x, y in diff:
            print(f"{k}: {x}  ->  {y}")
        print(f"{len(diff)} differences")
        return
    print(" ".join(to_args(parse_cfg(sys.argv[1]), settable())))


if __name__ == "__main__":
    main()
