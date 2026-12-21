"""Compare two release builds of the scale example on the same Fraser workloads."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROW = "--world-scale 2.6726124"
CASES = {
    "250k": (342, 250000, 250000, 24, 12, ""),
    "1m": (684, 1000000, 1000000, 24, 12, ""),
    "3m": (1185, 3000000, 3000000, 24, 12, ""),
    "growth": (256, 140000, 12000, 240, 12, GROW),
    "long": (256, 140000, 12000, 1000, 100, GROW),
    "division": (342, 250000, 12000, 480, 12, "--div-min 0.8 --spawn-n 0"),
}


def reports(output, ticks, interval):
    elapsed = 0.0
    states = []
    end = 2
    for line in output.splitlines():
        if not line.startswith("tick="):
            continue
        row = dict(item.split("=", 1) for item in line.split())
        steps = int(row["steps"])
        ms = float(row["ms"])
        if steps != interval or int(row["tick"]) != end + steps:
            raise ValueError(f"Unexpected tick sequence in {line}")
        if not math.isfinite(ms) or ms <= 0 or not math.isfinite(float(row["energy"])):
            raise ValueError(f"Invalid measurement in {line}")
        elapsed += steps * ms
        end += steps
        states.append((end, int(row["start"]), int(row["end"]), row["energy"]))
    if end != ticks + 2:
        raise ValueError(f"Expected tick {ticks + 2}, reached {end}")
    return elapsed / ticks, states


def compare(name, binaries, reverse):
    side, slots, initial, ticks, interval, extra = CASES[name]
    flags = f"--fraser 1 --res {side} --particles {slots} --n-init {initial}"
    flags += f" --ticks {ticks} --report-every {interval} {extra}"
    times = [[], []]
    expected = None
    for index in ([0, 1, 1, 0] if reverse else [1, 0, 0, 1]):
        output = subprocess.check_output([binaries[index], *flags.split()], text=True)
        ms, states = reports(output, ticks, interval)
        if expected is None:
            expected = states
        for first, current in zip(expected, states):
            if first != current:
                raise ValueError(f"{name} simulation reports differ at {first} vs {current}")
        times[index].append(ms)
    reference, candidate = map(mean, times)
    return [name, *times[0], *times[1], 1000 / reference, 1000 / candidate, reference / candidate]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate", type=Path, default=ROOT / "target/release/examples/scale")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--reverse", action="store_true", help="Run the reference first and last")
    args = parser.parse_args()
    binaries = [args.reference.resolve(), args.candidate.resolve()]
    writer = csv.writer(sys.stdout)
    writer.writerow(["workload", "ref_ms_1", "ref_ms_2", "new_ms_1", "new_ms_2",
                     "ref_ticks_per_sec", "new_ticks_per_sec", "speedup"])
    reference_ms = candidate_ms = 0.0
    for name in args.case or CASES:
        result = compare(name, binaries, args.reverse)
        ticks = CASES[name][3]
        reference_ms += ticks * mean(result[1:3])
        candidate_ms += ticks * mean(result[3:5])
        writer.writerow([name, *(f"{number:.5f}" for number in result[1:])])
        sys.stdout.flush()
    if not args.case:
        print(
            f"Six workloads, reference {reference_ms / 1000:.4f} s, "
            f"candidate {candidate_ms / 1000:.4f} s, "
            f"speedup {reference_ms / candidate_ms:.5f}x",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
