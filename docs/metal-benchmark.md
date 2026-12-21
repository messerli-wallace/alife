# Neural simulation on Apple M5 Max

This benchmark uses a 128 GB M5 Max, macOS 27.2.1, Rust 1.100.1 and the release profile.
The default Metal path runs the agent update once per genome buffer when the adapter
supports immediate data. Each dispatch receives the first global slot index and reads
only its local genomes. Other passes retain access to all genomes for operations such
as division. Set `ALIFE_SEGMENTED_AGENTS=0` to use the portable single dispatch.

The [latest full-tick comparison](#reusing-bin-indices-for-division) uses
the release build from the start of the 2× goal as its reference. Across the six workloads, mean elapsed
simulation time was 19.084 seconds for the reference and 9.497 seconds for
the current build (2.009×). Dense 250K was right at 2× and long growth
averaged 1.952×. The combined result weights each case by its actual
duration using the tick counts in the comparison table.

## Follow-up optimization sweep

The baseline for this sweep already included per-buffer Metal dispatch. Both builds ran with
the same dense Fraser settings described below. At each size the run order was new, old,
old, new. The table pools elapsed time over the two trials for each build. Each trial
measured ticks 3 through 14. The last column is a separate single trial with fewer neural
updates and changes the experiment.

| Initial cells | Previous ticks/s | Current ticks/s | Gain | Current with `--think-every 5` |
|---:|---:|---:|---:|---:|
| 1,000,000 | 20.31 | 21.93 | 8.0% | 50.98 |
| 3,000,000 | 6.61 | 7.16 | 8.2% | 14.83 |

The default still updates each brain every tick. With `--think-every 5` set **after**
`--fraser 1`, cells reuse cached decisions between updates. At 3M, the mean energy at
tick 14 changed from 0.57302 to 0.60127. Use separate experiment labels for these runs.

The shader evaluates four pairs of weights per loop iteration, retaining the accumulation
order. Startup distributes genome generation across lanes and alternates field buffers
for the 300 sunlight steps. Chemistry reporting rejects impossible cluster matches using
partial distances, then computes full distances for the remaining candidates. Brain
statistics share one readback.

For a 12-tick CLI run including initialization and the final report, 500K cells at
resolution 484 took 10.36 s before and 1.56 s after. At 1M cells and resolution 684
it took 2.39 s before and 1.61 s after. These are individual wall times. The 500K
case had 710 bodies for chemistry analysis and the 1M case had one. The reporting
speedup depends strongly on the population structure.

Checkpoints from 1,024 founders after 12 ticks matched the previous build byte for byte
at brain widths 32, 64, 96 and 128 with `ALIFE_GBUF_CAP=20000000`. This checks short
runs on the same Mac. It does not establish long-run or cross-GPU determinism.

```sh
cargo build --release --locked --bins --example scale
target/release/examples/scale --fraser 1 --particles 1000000 --n-init 1000000 \
  --res 684 --ticks 12 --report-every 4
target/release/examples/scale --fraser 1 --particles 3000000 --n-init 3000000 \
  --res 1185 --ticks 12 --report-every 4
/usr/bin/time -l target/release/alife neural --fraser 1 --res 484 \
  --particles 500000 --n-init 500000 --ticks 12
```

A separate growing population used `--fraser 1 --particles 140000 --n-init 12000 --res 256
--world-scale 2.6726124 --ticks 1000 --report-every 100` with the scale example. It ran
at 75.23 ticks/s before and 76.73 after. Both runs ended at tick 1,002 with 264,819
living cells and mean energy 0.70518. The 2% difference is small enough that further
repeats would be needed to distinguish it from run-to-run variation.

## Earlier dense population measurements

The Fraser preset starts with every slot occupied. Field area grows in proportion to
capacity, with the field side rounded to the nearest integer. The other preset settings
stay fixed. This measures processing cost at high occupancy, not long-term survival.

Each run warms up for two ticks and then measures three blocks of four ticks, including
a synchronized stats read after each block. Rates use total measured ticks divided by
total elapsed time. They exclude setup, rendering, checkpointing and group analysis.
Peak footprint is the macOS `/usr/bin/time -l` process footprint in decimal GB.

| Slots | Field side | Alive at tick 14 | Portable ticks/s | Metal optimized ticks/s | Gain | Peak GB |
|---:|---:|---:|---:|---:|---:|---:|
| 250,000 | 342 | 249,988 | 82.90 | 90.93 | +10% | 6.7 |
| 500,000 | 484 | 499,976 | 38.05 | 43.08 | +13% | 12.5 |
| 1,000,000 | 684 | 999,955 | 16.88 | 21.03 | +25% | 24.1 |
| 1,500,000 | 838 | 1,499,923 | 10.72 | 13.45 | +25% | 35.8 |
| 2,000,000 | 968 | 1,999,905 | 7.39 | 10.12 | +37% | 47.5 |
| 2,500,000 | 1082 | 2,499,881 | 5.97 | 8.06 | +35% | 59.1 |
| 3,000,000 | 1185 | 2,999,861 | 4.74 | 5.85 | +23% | 70.8 |

These are short samples. For example, an earlier optimized build reached 6.54 ticks/s
at 3M. Thermal state and other work on the machine can affect results.

## Reproduce

Run from the repository root. The largest case needs about 71 GB of available memory.
Run one simulation at a time.

```sh
cargo build --release --locked --example scale
for n in 250000 500000 1000000 1500000 2000000 2500000 3000000; do
  side=$(awk -v n="$n" 'BEGIN { print int(256 * sqrt(n / 140000) + 0.5) }')
  for mode in 1 0; do
    ALIFE_SEGMENTED_AGENTS=$mode RUST_LOG=alife=info /usr/bin/time -l \
      target/release/examples/scale --fraser 1 --particles "$n" --n-init "$n" \
      --res "$side" --ticks 12 --report-every 4
  done
done
cargo test --locked --test metal_agents -- --ignored
```

## Population growth

A separate run used the engine's world scaling to scale the README example to 3M slots,
including the number of founders, spawn attempts and sunlight sources. After two warm-up
ticks it had 264,979 living cells. At tick 1,002 it had 792,325. The final 100 ticks ran
at 19.55 ticks/s. This is an early growth measurement, not a stable population estimate.

```sh
target/release/examples/scale --fraser 1 --particles 140000 --n-init 12000 \
  --res 256 --world-scale 4.6291005 --ticks 1000 --report-every 100
```

## First-layer layout experiment

The M5 Max ran the original row layout faster at all three sizes. The rejected
candidate transposed the 32 × 66 matrix of packed word pairs per genome, allowing
adjacent lanes to read consecutive words. It retained the order of accumulation,
mapped genome reads and writes through the new layout, and converted the first
layer at checkpoint boundaries. The release build keeps the original layout.

| Founders | Grid side | Original ms/tick | Transposed ms/tick | Original ticks/s | Transposed ticks/s | Throughput change |
|---:|---:|---:|---:|---:|---:|---:|
| 250,000 | 342 | 9.907 | 10.552 | 100.93 | 94.77 | −6.1% |
| 1,000,000 | 684 | 44.151 | 46.748 | 22.65 | 21.39 | −5.6% |
| 3,000,000 | 1185 | 140.240 | 145.783 | 7.13 | 6.86 | −3.8% |

Each size ran in candidate, original, original, candidate order, using the release
scale example with Fraser 1, capacity equal to founders, two warm-up ticks,
12 measured ticks and stats every four ticks. Rates use pooled elapsed times and
exclude initialization and checkpoint I/O. Population and printed mean energy
matched at tick 14. At 4,096 founders, resolution 64 and ALIFE_GBUF_CAP=20000000,
the original and transposed binaries wrote byte-identical saves at tick 12.
Each then loaded the other's checkpoint. The tick 24 saves matched byte for byte.

A separate 1M screening run covered 31 variations including smaller tiles,
paired loads, aligned rows and fixed loop bounds. The fastest single result
used the original layout and a fixed loop over the first 48 pairs. Retesting
over two 24-tick trials per version gave 45.25 ms/tick versus 44.13 for the
original. None showed a repeatable improvement.

## Idle lanes and shared memory

On the same M5 Max, four pressure and lane-sharing candidates passed exact
4,096-agent checkpoint comparisons at ticks 12 and 48 using five genome buffers.
Moving partial products or sums across lanes changed bytes and was rejected.
The table reports throughput changes relative to the original in the same sweep.
Each candidate ran twice, once in each order, on ticks 3–26 with reporting every
12 ticks. The original ran before, between and after the candidate groups.

| Variant | 250K | 1M | 3M |
|---|---:|---:|---:|
| Idle lanes prefetch four packed weights | +0.52% | +0.08% | −0.98% |
| Idle lanes unpack four weights for active neurons | −0.75% | −0.74% | −1.76% |
| Reuse 128 bytes of input scratch and defer cached action reads | +0.52% | +0.75% | −3.26% |
| Early prefetch and unpack with scratch reuse and deferred reads | −1.15% | +1.23% | −5.38% |

A diagnostic build overlapped part of the 3M sweep. A clean 3M repeat measured
139.35 ms per tick for the original and 139.87 ms for the combination, a 0.37%
throughput loss. A repeat through tick 38 at 1M gave the combination a 0.81%
gain. Sampling concurrent groups on entry gave about 829 for the original,
824 with scratch reuse and 819 for the combination. The small gains at 1M
did not extend across scales. The original kernel remains the default.

## Field buffers and segmented food demand

Metal now rotates the two existing field buffers after field updates and diffusion.
The field and agent bind groups rotate with them. This avoids copying about 122 MB
per tick at 1M and 365 MB at 3M on Fraser 1. A loaded checkpoint gets one copy
to synchronize any extra planes. Recycling and other backends retain the copy path.
Set `ALIFE_SWAP_FIELDS=0` to force copies. The same segmented dispatch used by
agents now handles food demand, with the global slot retained for particle state
and random numbers. All demand dispatches finish before the agent update starts.
`ALIFE_SEGMENTED_AGENTS=0` disables segmentation for both passes.

These measurements compare against the previously optimized version that already
segmented the agent update. Each row pools four runs per version. The first sweep
ran original, field rotation only, both changes, then those three in reverse.
The second ran both changes, original, original, both changes. Each dense run
measured ticks 3–26 with stats every 12 ticks. The growing run used the 1M world
scaling above and measured ticks 3–242, ending with 203,614 live cells. Population
and printed mean energy agreed at every report.

| Workload | Before ms/tick | After ms/tick | Before ticks/s | After ticks/s | Throughput change |
|---|---:|---:|---:|---:|---:|
| 250K dense | 10.093 | 9.812 | 99.08 | 101.92 | +2.9% |
| 1M dense | 44.460 | 44.094 | 22.49 | 22.68 | +0.8% |
| 3M dense | 145.466 | 140.799 | 6.87 | 7.10 | +3.3% |
| 1M slots, growing | 9.478 | 9.047 | 105.51 | 110.54 | +4.8% |

The 3M mean includes a slow original run at 154.23 ms/tick. In the second sweep
alone the two versions tied at about 143 ms/tick. Treat small differences as
estimates. The 1M agent pass still accounts for about 41 ms per tick.

A diagnostic build alternated the previous and current paths in groups of
four ticks (old, new, new, old), reversing the order in a second run at each
size. Each path saw each tick from 3 to 26 once. Waiting after each submission
gave the following mean wall times, including timestamp collection.

| Founders | Before ms/tick | After ms/tick | Gain |
|---|---:|---:|---:|
| 250K | 10.650 | 10.588 | +0.6% |
| 1M | 45.098 | 44.656 | +1.0% |
| 3M | 138.217 | 137.250 | +0.7% |

The ignored Metal regression test compares saves with segmentation and field
rotation independently enabled and disabled, including odd tick counts and
extra diffusion. Run it with `cargo test --release --locked --test metal_agents -- --ignored`.
Separate comparisons against the previous binary matched byte for byte at
4,096 founders through tick 48 and in short tests of resume, cooperative
absorption, recycling, kin cohesion and wider brains. A 133,000-slot run with
65,537 slots per genome buffer matched the portable path at tick 7, exercising
padding across dispatch rows and a partial final buffer. These checks cover the
tested checkpoints on this machine.

## Splitting the neural update

Isolated Fraser 1 experiments split sensing and chemistry, neural evaluation,
and the rest of the update into three dispatches. At 1M this took 53.85 ms/tick
against 45.47 for the fused update. A two-pass variant with shared scratch reuse
and deferred cached action reads ran in 9.69 versus 10.04 ms at 250K and 43.13
versus 44.68 ms at 1M. At 3M it slowed to 151.74 versus 141.93 ms. Smaller chunks
did not recover the loss. The release shader keeps the fused agent update.

## Shared channel colors and workgroup initialization

Each lane now computes its own channel tint and exponential once. The 32 lanes
share these values for softmax and behavior color. The sums still visit channels
in the same order. The segmented agent and demand kernels also skip the initial
clear of threadgroup memory. Both kernels write their shared values before they
read them, including the alive flag that lets empty slots exit early. Keep that
invariant when adding shared state. Other pipelines retain normal initialization.

The reference for the 2× goal is the release version with field rotation and
segmented demand, before these two changes. Measurements use the same dense and
growing workloads as the field rotation sweep, two warm-up ticks and reports
every 12 ticks. Run order was new, reference, reference, new. Rates pool the
elapsed time of the two trials. These are full simulation ticks including the
stats read, excluding startup, rendering, and saving.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Gain |
|---|---:|---:|---:|---:|---:|
| 250K dense | 10.114 | 9.619 | 98.88 | 103.96 | 5.1% |
| 1M dense | 44.910 | 43.136 | 22.27 | 23.18 | 4.1% |
| 3M dense | 140.627 | 137.004 | 7.11 | 7.30 | 2.6% |
| 1M slots, growing | 9.157 | 8.248 | 109.21 | 121.24 | 11.0% |

Population and printed energy matched at each report. Small dense gains are
sensitive to machine load. A separate prototype re-created first-layer weights
from the founder seed. Its printed energy matched but its saved state diverged,
so this first prototype was discarded. The next section covers the corrected version.

Earlier instrumentation counted about 12.9 GB of logical packed weight reads
per tick for 1M dense founders, including output and absorption gates. At half
the reference tick time that would require about 575 GB/s for weights alone.
The local streaming copy test measured about 552 GB/s combined read and write
traffic. These workloads differ, and cache hits can reduce physical traffic.
The comparison motivates reducing bytes fetched per tick.


## Regenerating first-layer weights on the M5 Max

The first-layer weight values matched the seeded genome in the initial probe.
The neural sums differed when Metal contracted the multiply-adds in a different
order. Using the same packed half-float generator for initialization and inference,
then explicitly accumulating the second term followed by the first with fused
multiply-adds, matched this Mac's stored-weight path in the tests below.

For a newly randomized slot, a nonzero key is sufficient to reconstruct the
original first-layer weights. Initialization still writes the full genome for
division, mutations, analysis, and checkpointing. Division clears the child's
key. Gene transfers and mergers clear the receiver's key. Loaded genomes start
with zero keys. A zero key always selects the stored weights. Future operations
that change a genome in place must invalidate its key too.

This optimization uses four extra bytes per slot and is enabled for segmented
dispatch on Apple M5 Max with default width 32 and initial weight scale 1.
Set `ALIFE_RANDOM_INPUTS=0` to force stored weights. The hardware restriction
reflects the scope of the rounding tests. The checkpoint format is unchanged.
The potential reduction is about 4.26 GB of logical reads per tick per million
dense random founders. It shrinks as more genomes are inherited or edited.
Regenerating deeper layers also passed short comparisons but increased runtime.

I compared the release build to the preceding version across 27 small checkpoint
cases and a separate run with 67,000 founders, a 65,537-slot buffer limit and
24 ticks. The saves matched byte for byte. The small cases covered checkpoint
resume, spawning, transfer, merging, nondefault initialization, widths 32–128,
and several combinations of signals, mineral uptake, and plasticity.
A division-heavy check also matched after 360 ticks with 4,096 slots, 1,024
founders, 100 spawn attempts per tick and a division threshold of 0.55.

The following comparison reran the original 2× reference and the current
release in current, reference, reference, current order. Both use the dense
and growing workloads described above. The dense measurements include mostly
founders. They do not establish the speedup for a mature evolved population.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Gain |
|---|---:|---:|---:|---:|---:|
| 250K dense | 10.008 | 8.882 | 99.92 | 112.58 | 12.7% |
| 1M dense | 45.577 | 39.705 | 21.94 | 25.19 | 14.8% |
| 3M dense | 138.567 | 123.547 | 7.22 | 8.09 | 12.2% |
| 1M slots, growing | 9.039 | 7.358 | 110.63 | 135.90 | 22.8% |

## Spatial ordering and live slot dispatch

The segmented Metal path builds a temporary list of live slot numbers after
spawning. Within each genome buffer, three GPU kernels count cells in a 64×64
grid, compute the starting offset of each bin, and write the slot numbers.
The demand and agent kernels process that list, so neighboring workgroups tend
to read the same parts of the field. The genome, particle and recurrent state
arrays keep their original slot numbers. The prefix kernel also writes the
dispatch dimensions. Metal can skip empty work without a CPU readback.

This adds four bytes per slot, 16 KiB for each genome buffer's bin counts,
and two 12-byte dispatch records per buffer. Set `ALIFE_SPATIAL_ORDER=0` to
use the preceding dispatch path. Single-buffer and non-Metal runs keep their
existing dispatch path. The GPU only uses the new ordering if the buffers
and grid fit the device limits.

The table compares the current release with the original 2× reference, including
all the intervening optimizations. Each version ran twice, current first and
last, with stats every 12 ticks after two warm-up ticks. The dense runs measured
24 ticks and the growing run measured 240 ticks. Printed population and mean
energy matched at every report.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Gain |
|---|---:|---:|---:|---:|---:|
| 250K dense | 10.106 | 8.236 | 98.95 | 121.41 | 22.7% |
| 1M dense | 45.179 | 34.319 | 22.13 | 29.14 | 31.6% |
| 3M dense | 141.590 | 107.373 | 7.06 | 9.31 | 31.9% |
| 1M slots, growing | 9.254 | 6.795 | 108.06 | 147.16 | 36.2% |

A separate sparse test used 250,000 slots, 12,000 founders, resolution 342,
`--div-min 0.8 --spawn-n 0` and 480 timed ticks. With no random spawns,
new cells came from division. The reference averaged 1.525 ms/tick and
the spatial build averaged 0.873 ms/tick (+74.7% throughput). All four runs
ended with 16,255 live cells. This speedup depends on low occupancy.

The current and immediately preceding release binaries wrote byte-identical
saves for 32 small cases and a 67,000-founder case with 65,537 slots per
genome buffer. The larger case exercises dispatches spanning multiple rows.
One separate stress test with 45,000 founders, 250,000 slots, a 0.8 division
threshold and 50 spawn attempts hit the 16,384-job division limit on tick one.
Repeated runs of the preceding build already diverged by tick three. The cap
and division scheduling are unchanged. This workload is excluded from the
matching comparisons.

For the 1M-slot growing workload extended to 1,000 timed ticks and reports
every 100 ticks, the reference averaged 77.04 ticks/s and the current build
averaged 103.36 ticks/s (+34.2%). All four runs ended at tick 1,002 with
264,819 live cells and mean energy 0.70518.

## Parallel field channels on Metal

Four lanes now update each cell, with each lane owning every fourth channel.
Each channel still sees its sunlight sources in the same order. The owner
clears the consumed delta and any food demand entry. Lane zero also handles
the head count. A separate clear covers any remaining planes for predation,
sharing and cohesion. Warmup and recycling keep the single-lane path so that
recycling retains its reduction order. Set `ALIFE_FIELD_CHANNELS=0` to use
the original field pass.

With 250K slots and 12K founders in the division workload, the preceding
release averaged 0.85 ms per tick. Four lanes averaged 0.69 ms, then clearing
during consumption brought it to 0.64 ms. At 1M dense, the same three versions
averaged 33.33, 33.02 and 32.92 ms. The smaller dense difference is within
typical run variation.

The release binary matched the preceding spatial build byte for byte in
40 checkpoint cases, including a 67 × 67 grid, all three crowd sharing modes,
a resumed run, signal waves, advection, extra diffusion, recycling, predation
and kin interactions. The table uses the original goal reference and the
same workloads and run order as the spatial tests. Population and printed
energy matched at every report across all four trials per workload.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.773 | 8.047 | 102.32 | 124.27 | 1.21× |
| 1M dense | 45.025 | 33.042 | 22.21 | 30.27 | 1.36× |
| 3M dense | 137.024 | 103.339 | 7.30 | 9.68 | 1.33× |
| 1M slots, growing, 240 ticks | 8.991 | 6.283 | 111.22 | 159.17 | 1.43× |
| 1M slots, growing, 1,000 ticks | 12.716 | 9.125 | 78.64 | 109.59 | 1.39× |
| 250K slots, division, 480 ticks | 1.497 | 0.659 | 668.01 | 1517.45 | 2.27× |

The division case ended with 16,255 live cells. Its speedup reflects the
larger share of time spent on the field at low occupancy.

## Specializing the Fraser agent shader

On the M5 Max with multiple genome buffers, the engine builds a second agent
pipeline when six settings match the Fraser preset. Metal can then remove
branches for other color, push, waste and crowd sharing modes, layer counts
and thinking intervals. The selected values are color 0, push 0, waste 0,
crowd sharing 2, up to three layers and a thinking interval of one. Evolved
layer sizes and the optional per-cell clock still run normally. Other settings
remain configurable. The engine checks the six settings again each tick and
falls back to the general pipeline if they change. Set `ALIFE_FRASER_MODES=0`
to skip building the second pipeline. The extra compilation is startup work
and is outside the tick measurements.

All 47 saved states in the small comparison suite matched the field-only
optimization build. With both optimizations enabled, a 67,000-founder save
at tick 24 matched the preceding spatial build byte for byte with a 65,537-slot
genome buffer limit. Experiments specializing the number of signals or both
lifespan and energy normalization changed saved bytes. Neither is enabled.
Grouping agents by genome address or first-layer width within spatial regions
gave no consistent improvement in a 250K screen.

The table compares the two optimizations together with the original 2×
reference. Each row pools two trials per version with the current version
running first and last. All population and printed energy reports matched.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.712 | 7.580 | 102.96 | 131.92 | 1.28× |
| 1M dense | 43.893 | 30.619 | 22.78 | 32.66 | 1.43× |
| 3M dense | 138.713 | 97.054 | 7.21 | 10.30 | 1.43× |
| 1M slots, growing, 240 ticks | 9.045 | 5.986 | 110.56 | 167.06 | 1.51× |
| 1M slots, growing, 1,000 ticks | 12.806 | 8.754 | 78.09 | 114.23 | 1.46× |
| 250K slots, division, 480 ticks | 1.509 | 0.636 | 662.81 | 1572.39 | 2.37× |

A subsequent screen tested 22 loop and half-precision conversion variants.
Unrolling the deep-layer loop to eight pairs averaged 31.17 instead of
31.92 ms at 1M, and 5.95 instead of 6.01 ms in the growing case. At 3M
the original took 113.24 ms on its first trial and 97.01 on its last.
The candidate averaged 97.65 ms. Given the spread and a lack of a clear
gain relative to the warmed original, the existing four-pair loop remains.

A final direct comparison against the frozen goal reference matched all 47
small saves and the 67,000-founder save byte for byte. This checks the
cumulative changes, including spatial ordering and founder weight generation.
The existing division queue overflow limitation described above still applies.

## Softmax and color accumulation

The Fraser pipeline now visits the 32 output logits in fixed groups of four
when finding the maximum and summing exponentials. Each group starts from
the preceding result. The additions still run in channel order. Color mode
zero accumulates red, green, blue and the weight sum in a four-component
vector, four channels per loop iteration. Other pipelines retain their
original loops. The existing `ALIFE_FRASER_MODES=0` switch disables this
specialization together with the preceding one.

Before changing the shader, I measured an isolated diagnostic on 1M dense
slots. Reusing weights from 32 slots for all three neural stages reduced
a 30.86 ms tick to 25.05 ms. This deliberately changes the output and
removes first-layer weight generation as well as most unique weight reads.
It cannot measure pure memory cost. It showed that even this shortcut
missed the roughly 22 ms target, so I tested ways to shorten the channel
loops. At 1M, the initial four-lane color variant with fixed softmax loops
took 26.69 ms and the vector version took 26.20 ms in a short screen.

The integrated release passed the 47 small checkpoint cases and the
67,000-founder, 65,537-slot-per-buffer check against the original reference.
All saves matched byte for byte. The normal release tests and the separate
Metal integration test also passed.

The comparison below uses two trials per version in current, reference,
reference, current order. The dense rows include 24 timed ticks after two
warmup ticks. Population and printed energy matched at every report in all
six workloads. Rates include synchronized stats reads and exclude startup,
rendering and saving.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.787 | 6.440 | 102.18 | 155.28 | 1.52× |
| 1M dense | 44.091 | 26.529 | 22.68 | 37.70 | 1.66× |
| 3M dense | 137.262 | 85.079 | 7.29 | 11.75 | 1.61× |
| 1M slots, growing, 240 ticks | 9.305 | 5.684 | 107.47 | 175.94 | 1.64× |
| 1M slots, growing, 1,000 ticks | 13.049 | 8.290 | 76.64 | 120.63 | 1.57× |
| 250K slots, division, 480 ticks | 1.528 | 0.631 | 654.65 | 1584.69 | 2.42× |

## Inactive neural inputs

The M5 Max Fraser pipeline can stop reading a row once every remaining
input is zero. A random genome with a valid key begins with zero hidden
state. Its active counts stay fixed until the genome changes. The recurrent
layer therefore needs the larger of the preceding and current active counts,
and the output layer needs the count from the last active layer. The shader
rounds each count up to eight inputs to keep four packed weight pairs per
iteration. It continues the full row when the running sum is zero, preserving
the effect of signed zeros.

The optimization requires a valid random key and disables itself for residual
layers, which can carry values past the active count. Loaded genomes, children,
transfers and mergers have zero keys and use the full row. This matters for
inherited state where the parent's active units can differ from the child's.
The previous rules for invalidating random keys apply here too. The portable
pipeline and the general Metal pipeline retain full-width evaluation.

Expanding the entire fixed first-layer prefix increased a 250K tick from
6.52 to 7.82 ms in a short trial. Keeping the first layer unchanged and
limiting deeper and output rows instead was faster. In a repeated 1M screen,
the previous shader averaged 26.91 ms and the candidate averaged 26.33 ms.

Using the actual widths from the 66,115 live genomes in the 67,000-slot
tick 24 save, the two deeper layers and 68 output and gate rows require
8.65 GB of logical weight reads per million evaluations at full row width.
Rounding active counts up to eight gives 6.38 GB if every genome is eligible
and no sum needs the zero fallback. The potential saving of 2.27 GB excludes
first-layer regeneration. This is a layout calculation. Hardware cache
traffic, memory transactions and elapsed time need separate measurements.

All 59 small comparisons and one 67,000-founder comparison with the frozen
goal reference produced byte-identical saves. The additional cases covered
unit counts near the eight-input boundaries, replacement, inheritance,
transfer, residual layers, motor control, plasticity and predation. The
release test suite and the Metal checkpoint integration test passed.

These are full tick measurements with the same run order, counts and
reporting intervals as the softmax comparison. Population and printed
energy matched at every report. The small gain from skipping inactive
inputs is clearer in the short alternating shader tests than in separate
dense release runs, where machine load also varied.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 10.316 | 6.674 | 96.94 | 149.84 | 1.55× |
| 1M dense | 44.904 | 26.571 | 22.27 | 37.64 | 1.69× |
| 3M dense | 140.907 | 85.189 | 7.10 | 11.74 | 1.65× |
| 1M slots, growing, 240 ticks | 9.229 | 5.503 | 108.36 | 181.73 | 1.68× |
| 1M slots, growing, 1,000 ticks | 12.854 | 8.095 | 77.80 | 123.53 | 1.59× |
| 250K slots, division, 480 ticks | 1.508 | 0.636 | 663.23 | 1571.96 | 2.37× |

### Remaining cost at 1M

In alternating 24-tick release runs, the current shader averaged 26.01 ms
and forcing stored weights with `ALIFE_RANDOM_INPUTS=0` took 32.96 ms.
That switch also disables the shorter rows. Reported population and energy
matched. An isolated Metal build queried the compiled pipeline and confirmed
32 lanes per subgroup. Five variants using subgroup broadcasts, maxima and
shuffle reductions ranged from 25.46 to 25.99 ms versus 25.69 ms in the
same screen. None warranted changing the release pipeline.

I also reran the deliberately incorrect weight-reuse probes after the two
optimizations. Sharing a 32-slot working set for deeper and output weights
took 21.61 ms versus 26.36 ms with normal weights. Replacing first-layer
regeneration alone took 24.91 ms. In a separate 26.67 ms reference run,
reusing only deeper rows took 22.92 ms, only output and gate rows took
22.54 ms, and only output biases took 26.71 ms. These effects overlap.
The probes change energy and population and are excluded from all speedup
claims. The next target is the memory layout of the deeper and output rows.

## Tiled weights on M5 Max

Each four-word group contains eight half-precision weights. The deeper
layers, output rows and absorption gates now store the first group from
every row together, then the second group from every row, and so on.
Biases follow all the weight groups. This keeps adjacent lanes reading
adjacent groups and lets the shader skip whole regions for inactive inputs.
The first layer, chemistry, sensing and trait offsets stay unchanged.
Genome size and the number of buffers stay the same.

This path requires segmented dispatch, width 32, an Apple M5 Max and
plasticity disabled. Set `ALIFE_TILE_WEIGHTS=0` to restore row-major storage.
Mutation, division, merging, transfers and projection still use logical genome
indices. The CPU packs genomes after reading each checkpoint row and unpacks
them before writing. Checkpoints retain the NEUR0008 layout. This extra
conversion work is outside the tick benchmarks.

The first prototype changed the saved state with `--sense-ch 0 --plast 1`
and with `--plast 0.3`. Disabling tiling restored byte equality. The original
goal reference also produced different saves for portable and segmented
dispatch with plasticity, even before this layout existed. With 1,024 slots,
a 64 × 64 field, a 5,663,040-byte genome buffer limit and 13 ticks, each
dispatch mode in the current release matched its own frozen reference
byte for byte. The integration test exercises the fallback in both modes.

The final 67 small reference comparisons included plasticity, a resumed
checkpoint, transfers, merging, motor control, predation, different brain
widths and the inactive-input boundaries. All matched byte for byte, as did
the 67,000-founder save with 65,537 slots per buffer.

The current release and frozen reference ran twice each, with the current
release first and last. The dense cases measured 24 ticks after two warmups.
The growing runs used 12,000 founders in 1M slots. The sparse division run
used 12,000 founders in 250K slots. All population and printed energy reports
matched across versions and repeats. These measurements include synchronized
stats reads and exclude startup, rendering and checkpoint I/O.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.623 | 5.755 | 103.91 | 173.75 | 1.67× |
| 1M dense | 43.081 | 24.221 | 23.21 | 41.29 | 1.78× |
| 3M dense | 136.613 | 74.925 | 7.32 | 13.35 | 1.82× |
| 1M slots, growing, 240 ticks | 8.958 | 4.935 | 111.63 | 202.65 | 1.82× |
| 1M slots, growing, 1,000 ticks | 12.538 | 7.365 | 79.76 | 135.78 | 1.70× |
| 250K slots, division, 480 ticks | 1.490 | 0.605 | 671.01 | 1652.14 | 2.46× |

## Fixed groups for tiled rows

A follow-up screen tried loading two or four packed words per memory access.
Seven of eight vector variants changed checkpoint bytes, and the remaining
variant showed no gain. They were discarded. Instead the tiled shader now
evaluates up to four consecutive groups of four words with explicit calls.
The same running sum passes through all four groups in order, including the
zero-sum fallback. The portable and plasticity paths keep the previous loop.

At 1M in a short alternating screen the tiled loop took 23.88 ms and the
fixed groups took 22.32 ms. Unrolling just the deep rows took 22.91 ms and
unrolling just the output rows took 22.70 ms. The integrated version matched
all 68 saves against the original goal reference, including the 67,000-slot
case.

The same release test suite passed, including the Metal integration test.
The following paired runs used the same methodology as the tiled comparison.
All population and printed energy reports matched. The 1,000-tick runs ended
at tick 1,002 with 264,819 live agents.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.546 | 5.384 | 104.75 | 185.74 | 1.77× |
| 1M dense | 42.544 | 22.153 | 23.51 | 45.14 | 1.92× |
| 3M dense | 134.125 | 71.216 | 7.46 | 14.04 | 1.88× |
| 1M slots, growing, 240 ticks | 8.822 | 4.770 | 113.35 | 209.63 | 1.85× |
| 1M slots, growing, 1,000 ticks | 12.509 | 7.129 | 79.95 | 140.28 | 1.75× |
| 250K slots, division, 480 ticks | 1.489 | 0.598 | 671.79 | 1672.91 | 2.49× |

## Channel totals within a SIMD group

For the M5 Max Fraser defaults, the compiled agent pipeline reports 32 lanes
per subgroup. This lets one group combine push, absorbed energy and write cost
with five lane exchanges. Lane zero sees the original summation tree in the
same order, with offsets 16, 8, 4, 2 and 1. Its result is broadcast to all
channels. The default mode has a separate shader so its constant substitutions
cannot affect the compiler's handling of other configurations.

The accelerated path requires tiled weights, the Fraser modes, per-channel
sensing, dynamic absorption control and zero noise, sensing noise, brain cost,
excretion, lifespan limit and signed writes. The shared-memory path remains
available with `ALIFE_SIMD_TOTAL=0`, when these conditions change, or when
the device cannot confirm the required pipeline width.

All 80 checkpoint comparisons against the frozen reference matched byte for
byte. The release and Metal integration tests passed. All printed reports
matched in the alternating full-tick comparisons below.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.535 | 5.079 | 104.88 | 196.89 | 1.88× |
| 1M dense | 42.547 | 21.446 | 23.50 | 46.63 | 1.98× |
| 3M dense | 134.285 | 69.877 | 7.45 | 14.31 | 1.92× |
| 1M slots, growing, 240 ticks | 8.809 | 4.678 | 113.53 | 213.76 | 1.88× |
| 1M slots, growing, 1,000 ticks | 12.383 | 6.824 | 80.76 | 146.54 | 1.81× |
| 250K slots, division, 480 ticks | 1.482 | 0.599 | 674.94 | 1669.66 | 2.47× |

## Sunlight by channel

The world assigns sunlight sources cyclically when there are no mineral
sources. When the number of sunlight channels matches the number of field
lanes, each lane can step directly through its own sources in their original
order. With 57 sources and four lanes this means 14 or 15 visits per lane.
Other channel counts and mineral configurations retain the full traversal.

The 120-tick growth screen went from 3.99 to 3.80 ms/tick. Keeping the
sunlight accumulator in a register instead of writing each update back
changed the population and was discarded. Changing spawn workgroup sizes
and splitting the first-layer initialization gave no consistent speedup.

The release tests and explicit Metal integration test passed. All 85
checkpoint comparisons matched, including 57 elongated sources, zero sources,
one and three sunlight channels, mineral sources and 67,000 dense founders.
All printed population and energy reports matched in the paired runs below.
The 1M dense result is within 0.3% of 2×, so treat that crossing as marginal.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.542 | 5.089 | 104.80 | 196.49 | 1.875× |
| 1M dense | 42.831 | 21.355 | 23.35 | 46.83 | 2.006× |
| 3M dense | 133.706 | 70.171 | 7.48 | 14.25 | 1.905× |
| 1M slots, growing, 240 ticks | 8.842 | 4.536 | 113.09 | 220.48 | 1.950× |
| 1M slots, growing, 1,000 ticks | 12.393 | 6.622 | 80.69 | 151.01 | 1.871× |
| 250K slots, division, 480 ticks | 1.484 | 0.591 | 673.70 | 1690.94 | 2.510× |

### Further checks on the sunlight build

The frozen goal binary and the release build wrote identical 5,611,105,004-byte
checkpoints after 26 ticks with 250,000 founders at resolution 342. A growing
world with 25,000 slots, 2,000 founders, resolution 108 and a 4,096-slot buffer
limit ended at tick 1,500 with 15,683 live agents. Its two 368,920,732-byte
checkpoints also matched exactly. Both used Fraser 1 and seed 1.

At 250K, a diagnostic shader reusing just 32 genomes for the deeper and
output weights took 4.58 ms versus 5.12 ms. Making the field reads local
in a separate probe took 4.83 ms. Both change the computation and are
excluded from performance claims. The savings overlap and cannot be added.

The following short screens used 250K founders except for the field test.
None justified a change to the release build.

| Experiment | Elapsed time | Observation |
|---|---:|---|
| Page placement and separating first-layer data in groups of 2 to 4,096 slots | 5.22–5.34 ms vs 5.11 | No net speedup |
| Metal maximum threadgroup size from 32 to 1,024 with 32 actual lanes | 5.09–5.14 ms vs 5.09 | No useful change |
| Move absorption earlier or interleave it with the other outputs | 5.07–5.21 ms vs 5.10–5.11 | Smallest change within run variation |
| Groups of 1, 2, 3, 5 or 6 packed pairs instead of 4 | 5.16–5.71 ms vs 5.12 | All 15 variants slower |
| Unroll field loops or reject distant sunlight sources early, 1M slots with 714 initial agents and spawning disabled | 0.86–0.91 ms vs 0.86 | No improvement |

## Spatial bins in square blocks

Processing each 8×8 block of bins before moving to the next block keeps
nearby field samples close in dispatch order. The 64×64 bin grid, particle
slot numbers and genome buffer boundaries stay the same. Within a block,
bins are still visited row by row. Both the count and scatter kernels call
the same bin mapping. The prefix sum and indirect dispatches are unchanged.

In the 3M screen, the previous row order averaged 70.15 ms/tick and the
blocked order averaged 68.53 ms/tick. Reversing every other row inside the
block took 68.71 ms/tick, as did Morton order. Paired screens at 250K and
1M measured 5.16 to 5.12 and 21.44 to 21.19 ms/tick respectively. The
short growth screen moved from 4.55 to 4.53 ms/tick.

The release build passed 87 byte-for-byte comparisons against the frozen
reference. These include the 84 small cases, 67,000 founders with a buffer
limit of 65,537 slots, the full 250K case and the 1,500-tick growth test
described above. The release suite and explicit Metal integration test passed.

The same release comparison used the frozen reference and the current binary
in alternating order, with the current binary first and last. All reported
population and energy values matched.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.625 | 5.086 | 103.90 | 196.62 | 1.892× |
| 1M dense | 42.833 | 21.189 | 23.35 | 47.20 | 2.022× |
| 3M dense | 135.513 | 69.292 | 7.38 | 14.43 | 1.956× |
| 1M slots, growing, 240 ticks | 8.993 | 4.728 | 111.20 | 211.53 | 1.902× |
| 1M slots, growing, 1,000 ticks | 12.687 | 6.885 | 78.82 | 145.25 | 1.843× |
| 250K slots, division, 480 ticks | 1.484 | 0.602 | 673.95 | 1662.44 | 2.467× |

A direct comparison on the long growing world ran four trials of each
optimized build, alternating which ran first. The row order averaged
6.977 ms/tick and the blocked order averaged 7.061 ms/tick. The next build
therefore keeps row order for sparse starts.

## Indexing weights by agent and word

The M5 Max SIMD agent shader treats its bound genome storage as an array
of genomes, each containing a fixed number of packed words. The address
uses the local slot and then the word index. This keeps the same buffer
contents, layout, bounds checks and checkpoint conversion. The other
pipelines still index the flat array. Two- and four-word vector variants
failed checkpoint comparisons and were discarded.

The spatial kernels use square blocks when the initial population is at
least half the capacity and row order otherwise. The halfway cutoff is a
heuristic between the measured sparse and fully seeded starts. It does
not adapt to subsequent population changes.

A short alternating shader screen measured 5.09 to 4.97 ms/tick at 250K,
22.07 to 20.88 at 1M and 69.14 to 67.91 at 3M. The first 1M control run
had a slower interval at 23.58 ms/tick, so use the full release comparison
below for the cumulative speedup. All 87 checkpoint comparisons passed.

The release tests and Metal integration test passed. All population and
printed energy reports matched in both trials of each workload. The long
growing runs ended at tick 1,002 with 264,819 live agents.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.597 | 4.992 | 104.20 | 200.33 | 1.923× |
| 1M dense | 42.738 | 20.773 | 23.40 | 48.14 | 2.057× |
| 3M dense | 134.380 | 68.082 | 7.44 | 14.69 | 1.974× |
| 1M slots, growing, 240 ticks | 8.841 | 4.506 | 113.12 | 221.91 | 1.962× |
| 1M slots, growing, 1,000 ticks | 12.468 | 6.558 | 80.20 | 152.49 | 1.901× |
| 250K slots, division, 480 ticks | 1.484 | 0.598 | 673.91 | 1673.12 | 2.483× |

## Separate feedforward and recurrent widths

The two halves of a deeper layer need different numbers of inputs. For
example, if the preceding layer has eight active units and the current
one has 24, the previous kernel fetched weights for 24 inputs on both
sides. The new kernel uses eight feedforward inputs and 24 recurrent
inputs. It retains the four-pair grouping and the original accumulation
order. For an inactive group, the hidden values are all zero and the
weight address reuses the first four packed words in the same row.
A zero incoming sum keeps the original addresses to preserve the signed
zero fallback. This only applies to the existing trimmed path for
randomized genomes with a valid key and residual layers disabled.
Children, loaded genomes, and recipients of transferred or merged genes
still use the full row.

From the 66,115 living genomes saved after 24 ticks in the 67,000-slot
test, the estimated distinct weights for deeper and output layers fall
from 6.376 to 5.791 GB per million evaluations. This estimate assumes
all slots qualify for trimming and no zero fallback occurs. It counts
unique weight addresses, not physical memory transactions.

The initial paired screens measured 4.96 to 4.79 ms at 250K, 20.98 to
19.97 ms at 1M and 4.45 to 4.30 ms on the 240-tick growing workload.
The release build passed all 95 checkpoint comparisons. New cases include
recurrence scales 0 and 2, MLP initialization, zero initial weight scale
and additional hidden-unit ranges.

All release and Metal integration tests passed. The usual two trials per
binary, with the current binary first and last, matched on every reported
population and energy value.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.370 | 4.689 | 106.73 | 213.29 | 1.998× |
| 1M dense | 42.243 | 19.645 | 23.67 | 50.90 | 2.150× |
| 3M dense | 132.561 | 64.400 | 7.54 | 15.53 | 2.058× |
| 1M slots, growing, 240 ticks | 8.761 | 4.320 | 114.15 | 231.50 | 2.028× |
| 1M slots, growing, 1,000 ticks | 12.254 | 6.261 | 81.61 | 159.73 | 1.957× |
| 250K slots, division, 480 ticks | 1.474 | 0.580 | 678.48 | 1723.32 | 2.540× |

A repeat with the original binary first and last measured 9.479 versus
4.737 ms/tick at 250K (2.001×) and 13.143 versus 6.945 ms/tick in the
1,000-tick run (1.892×).

### Repeating the comparisons

Build the candidate and pass the path to the frozen scale executable to the
comparison tool. Run one benchmark process at a time. The default order is
candidate, reference, reference, candidate. The tool reports both trials,
pooled ticks/s and their throughput ratio. It aborts on a difference in
reported population or mean energy. The saved-state checks are separate.

```sh
cargo build --locked --release --example scale
python3 tools/metal_benchmark.py runs/tiles/original
python3 tools/metal_benchmark.py runs/tiles/original --reverse --case 250k --case long
```

The frozen executable is local to the benchmark machine under the ignored
runs directory. On another machine, supply a scale binary built from the
reference source for that machine.

## Reusing bin indices for division

The first spatial pass now saves each live slot's bin index in a temporary
array. Dead slots get zero. The scatter pass uses that index without
loading the particle again. Once scattering finishes, the agent update
reuses the same word to mark survivors that reach the division energy
threshold. The division pass checks the mark before loading the particle
and retains its existing eligibility checks, slot order and job limit.
The marks are overwritten on every tick and are never serialized.

This costs four bytes per slot and requires the M5 Max tiled path, spatial
ordering and enough room in the jobs buffer. Tempo and free-slot division
keep the previous path. Set `ALIFE_SLOT_MARKS=0` to turn it off. A direct
comparison across two trials per build showed a 1.0% slowdown at 250K
dense and a 0.8% gain in long growth. The optimization therefore applies
only to worlds initialized below half capacity.

In the 250K screen, changing bilinear sample address calculations or
moving the random key load took 4.72–4.79 ms/tick versus 4.76. Moving
recurrent loads earlier and using additional SIMD operations took
4.68–4.76 ms versus 4.73. These changes remain outside the release build.

The release and Metal integration tests passed, including a new division
test with repeated slot reuse. All 105 checkpoint comparisons matched the
frozen build byte for byte. The 102 small cases include both dense and
sparse starts with low division thresholds, replacement spawning, crowd
limits and cell clocks. The larger checks cover 67K and 250K founders
and 1,500 ticks of growth. All four trials per binary matched on every
reported population and energy value for each workload. For 1M and 3M
the checks used these reports only.

The candidate ran first and last in the first sweep (19.500 s reference,
9.664 s candidate, 2.018×). The reference ran first and last in the
second sweep (18.667 s reference, 9.330 s candidate, 2.001×).
The table pools all four trials per build using mean milliseconds per
tick. Each dense run timed 24 ticks. Timings include simulation statistics
and exclude two warmup ticks, startup, rendering and checkpoint I/O.
Dense 250K varied from 1.994× to 2.006× between sweeps.

| Workload | Reference ms/tick | Current ms/tick | Reference ticks/s | Current ticks/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 250K dense | 9.397 | 4.698 | 106.41 | 212.86 | 2.000× |
| 1M dense | 42.177 | 19.684 | 23.71 | 50.80 | 2.143× |
| 3M dense | 132.564 | 64.371 | 7.54 | 15.54 | 2.059× |
| 1M slots, growing, 240 ticks | 8.734 | 4.225 | 114.50 | 236.68 | 2.067× |
| 1M slots, growing, 1,000 ticks | 11.860 | 6.076 | 84.32 | 164.58 | 1.952× |
| 250K slots, division, 480 ticks | 1.475 | 0.577 | 678.01 | 1731.75 | 2.554× |
