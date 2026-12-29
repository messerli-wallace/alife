# Controller assays

Measure how a change to the controller affects a family in a shared world. A founder is one living particle at the start of the test. Children inherit its test group and founder ID, even if they move or the original slot is reused.

## Run a paired experiment

Build the engine and run this small check from the repository root with Python 3.9 or newer.

```sh
cargo build --release --bin alife
python3 tools/controller_assay.py --out runs/controller-demo --ticks 128 --interval 32 -- \
    --fraser 1 --sense-ch 0 --plast 0.1 --res 64 --particles 2048 \
    --n-init 1024 --ticks 64 --seed 19 --div-free 1
```

Use a fresh output directory. Before the separator, ticks and interval set the test duration and sampling cadence (defaults 1280 and 128). After it, pass the neural simulation options including the warm-up duration. The runner captures the population once, runs eight rotations per selected mode and removes the temporary capture. A capture can take several GiB. The output contains commands with elapsed seconds, process logs, CSV counts and a JSON summary.

Use `--mode decisions`, `--mode feedback` or `--mode sham` before the separator for a single series. The default runs decisions and feedback. Sham tracks all families with normal behavior. Feedback requires positive plasticity and a per-lane brain. For a cooperative brain configuration set `--coop 0` when capturing and testing. The decision test needs 392 extra bytes of GPU storage per slot. Other tests need four bytes per slot.

| Arm | Decisions | Feedback |
|---|---|---|
| 0 | Hold 32 local concentrations and 64 gradient components at the first eligible reading per cell | Zero the normalized reward and keep exploration |
| 1 | Disable the three recurrent gates | Reverse the normalized reward |
| 2 | Stop thinking and retain cached actions | Disable reward updates and exploration |
| 3–7 | Normal | Normal |

### Output-freeze dissection (`--assay-arms 1`)

For decisions only, `--assay-arms 1` repurposes arms 3–6 to hold one group of net outputs at its age-3 value while the rest of the net keeps running; arm 7 stays the intact control. Pass it to both the capture and the decision runs (same build/configuration).

| Arm | Decisions with `--assay-arms 1` |
|---|---|
| 0–2 | As above |
| 3 | Hold split gate and child energy share |
| 4 | Hold write gate and write amount |
| 5 | Hold the 32 aim logits |
| 6 | Hold the 32 absorb gates |
| 7 | Normal (control) |

If an arm recovers the survival of arm 2, that output group is where the net's cost comes from. Cells born during the trial hold the outputs computed at their last think before age four; founders already at age four or older at capture hold their values from the capture tick. Arm 5 also holds the aim used to route metabolic waste and death spills (the same vector drives writes and waste in this engine), not only voluntary writes.

Interventions start at age four. Existing learned biases remain subject to decay. Internal inputs stay live in the fixed-input group. When a child takes a slot, its first eligible reading replaces the previous occupant's. Trials turn off immigration and require merge, horizontal transfer and static gates to be disabled. Each rotation XORs a three-bit rotation number into the hashed founder slot. Every founder visits every arm exactly once.

## Read the results

CSV rows give elapsed ticks, founder tile (16 × 16 grid in row-major order), arm, living family members including founders, surviving originals, represented founder lines, and the living members' mean energy and mean age. Missing groups at a recorded time have zero members. The first group is always recorded, even at extinction. An extinct population stays empty because trials have no arrivals.

The runner pools endpoint counts over rotations and divides each arm by its pooled starting count. It reports percentage change against the mean of arms 3–7, or null if no controls remain. Check the absolute counts and control spread. A tiny surviving population can yield extreme relative changes. The eight assignments share a starting state and competing families interact. Repeat on independent worlds before generalizing.

## Run a single rotation

Use `alife neural` with the same simulation settings in both commands. Append `--assay capture --save start.bin` for the first run. For the second, replace those two options with `--assay decisions --assay-rotation 0 --load start.bin --spawn-n 0 --assay-output counts.csv` and set the test ticks and report interval. Use rotation numbers 0 through 7.

The opt-in ASSAY001 capture stores the complete action buffer, including learned state, alongside the usual particle, hidden, field and genome data. Use a matching build and configuration. The loader checks dimensions and action buffer size. It cannot verify every option. Ordinary NEUR checkpoints use the existing format and cannot serve as assay captures. GPU trajectories can diverge after restoring a population.
