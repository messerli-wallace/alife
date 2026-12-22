"""Capture one population and rotate interventions across its founding families."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def counts(path, ticks):
    samples = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t, tile, arm, live, original, represented = map(int, row.values())
            if not 0 <= original <= represented <= live or not 0 <= arm < 8:
                raise ValueError(f"Invalid counts in {path}")
            samples.setdefault(t, [0] * 8)[arm] += live
    end = max(samples)
    if end != ticks and (end > ticks or any(samples[end])):
        raise ValueError(f"Unexpected last sample at +{end} in {path}")
    return samples[0], samples[end], end


def summarize(trials):
    starts, ends, elapsed = zip(*trials)
    founders = sum(starts[0])
    if not founders or len(trials) != 8 or any(sum(a) != founders for a in starts):
        raise ValueError("Expected eight trials from one nonempty population")
    if any(sum(group) != founders for group in zip(*starts)):
        raise ValueError("Unbalanced founder rotations")
    living = [sum(group) / founders for group in zip(*ends)]
    normal = statistics.mean(living[3:])
    return dict(founders=founders, elapsed=elapsed, living_per_founder=living,
                normal=normal, change_pct=[100 * (x / normal - 1) for x in living] if normal else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("target/release/alife"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["decisions", "feedback", "sham", "both"], default="both")
    parser.add_argument("--ticks", type=int, default=1280)
    parser.add_argument("--interval", type=int, default=128)
    parser.add_argument("params", nargs=argparse.REMAINDER, help="-- followed by neural capture options")
    args = parser.parse_args()
    params = args.params[1:]
    if args.params[:1] != ["--"] or len(params) % 2 or min(args.ticks, args.interval) < 1:
        parser.error("Use positive durations and pass option/value pairs after --")
    for key in params[::2]:
        name = key.lstrip("-").replace("_", "-")
        if name.startswith("assay") or name in {"load", "save", "video", "replay", "snap"}:
            parser.error(f"Remove {key} from the capture options")
    args.out.mkdir(parents=True, exist_ok=False)
    base = [str(args.exe.resolve()), "neural", *params]

    def run(name, options):
        cmd = base + options
        start = time.monotonic()
        with (args.out / f"{name}.log").open("x") as log:
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        with (args.out / "commands.jsonl").open("a") as f:
            print(json.dumps(dict(run=name, args=cmd, seconds=time.monotonic()-start,
                                  status=status.returncode)), file=f)
        status.check_returncode()

    modes = ["decisions", "feedback"] if args.mode == "both" else [args.mode]
    summary = {}
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        checkpoint = str(Path(scratch) / "population.bin")
        run("capture", ["--assay", "capture", "--save", checkpoint])
        for mode in modes:
            trials = []
            for rotation in range(8):
                name = f"{mode}-{rotation}"
                path = args.out / f"{name}.csv"
                run(name, ["--assay", mode, "--load", checkpoint, "--spawn-n", "0",
                           "--ticks", str(args.ticks), "--report-every", str(args.interval),
                           "--assay-rotation", str(rotation), "--assay-output", str(path)])
                trials.append(counts(path, args.ticks))
            summary[mode] = summarize(trials)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(mode, summary[mode])


if __name__ == "__main__":
    main()
