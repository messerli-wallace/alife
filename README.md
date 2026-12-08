# alife

GPU-accelerated artificial life: particles with individual neural controllers,
an energy economy, replication with mutation, and death. No fitness function —
whatever survives, survives.

Phase 1 of a larger plan (see **Roadmap**). Runs on AMD through Vulkan/wgpu on
Windows today; the same crate is headless-capable for the T4 boxes later.

## What actually runs right now

* 1M particles at ~200–500 ticks/s on a Radeon AI PRO R9700 (≈4 ms/tick), so
  comfortably above 60 fps at 1M slots.
* Every particle carries its own genome (tiny MLP) held in a reference-counted
  genome pool.
* Energy in (sunlight, suppressed by crowding), energy out (upkeep + cost per
  brain parameter). Starve and you die.
* Reproduction splits energy with the child and mutates a fresh genome copy.
* Coherent particle-life structure from a shared 4×4 affinity matrix; the brain
  steers on top of it.

## Build / run

```powershell
cargo run --release                              # window, 1M slots
cargo run --release -- --particles 200000        # smaller, more headroom
cargo run --release -- --headless --frames 2000  # no window, prints stats
cargo run --release -- --headless --frames 900 --render-out shot.png
cargo test                                       # shader parse + validate
```

Useful flags: `--particles`, `--neighbours`, `--radius`, `--force-scale`,
`--brain-scale`, `--brain-interval`, `--mutation-rate`, `--seed`, `--backend`,
`--substeps`. `--help` lists them all.

## Architecture

```
src/
  config.rs        every tunable + the GPU parameter block (single source of truth)
  gpu.rs           device/queue acquisition, buffer helpers
  cli.rs           argument parsing
  sim/
    mod.rs         buffer layout, pass wiring, tick order, stats readback
    spawn.rs       CPU-side genomes + initial population
    wgsl.rs        generates the WGSL prelude (constants + Params struct) from Rust
    shaders/
      hash.wgsl        bucket live particles into a fixed-capacity spatial grid
      interaction.wgsl pairwise particle-life forces + perception gathering
      brain.wgsl       per-individual MLP -> steering force
      integrate.wgsl   velocity/position + boundary reflection
      life.wgsl        energy in/out, death, slot release
      reproduce.wgsl   birth, mutation, genome allocation
      gc.wgsl          rebuild the genome free list from refcounts
      prep.wgsl        compact render instances + indirect draw args
  render.rs        window, surface, sprite pipeline, camera
  capture.rs       offscreen render -> PNG (headless verification, T4 frames)
  headless.rs      windowless driver
```

Three separations are deliberate:

1. **Physics vs. brain.** `interaction` is genome-free (affinity rows are cached
   in the particle), so the hot neighbour loop never touches the 1 GB genome
   pool. `brain` runs on its own slower clock (`--brain-interval`).
2. **Sim vs. presentation.** `sim` knows nothing about surfaces. `render` and
   `capture` both call the same `Raster::record`.
3. **Rust vs. shader constants.** `sim/wgsl.rs` emits the WGSL `Params` struct
   and all layout constants from the Rust definitions, so a layout edit cannot
   silently desynchronise. `tests/shaders.rs` parses every module with naga.

### Tick order (load-bearing)

```
hash → interact → think → integrate → metabolise → reproduce → [gc] → prep
```

Deaths run before births so freed slots are available in the same tick, and GC
runs on its own dispatch so a genome freed this tick can never be handed out
again this tick.

### The genome pool

Each creature's genome lives in a pool slot, referenced by `genome_id`. A
mutated child gets a fresh slot; clones share the parent's id and bump a
refcount. GC rebuilds the free list from zero-refcount slots. This is what makes
"a neural net per individual" affordable at a million particles — the population
is mostly clonal, so distinct genomes stay below the population size.

Memory: one genome slot is 1 KB (`GENOME_STRIDE = 256` floats). The pool is
sized one slot per particle by default, so 1M particles ⇒ ~1 GB of genomes.
Override with `--genomes`.

## Two dials that matter more than the rest

**`--neighbours`** (default 22) sets the expected neighbour count inside the
interaction radius. It controls compute cost (linear) *and* the physical scale of
emergent structure. Because the arena is scaled from it, density is identical at
any particle count — so 1M particles look like 200k particles rendered smaller,
not like a different simulation. Want bigger blobs? Raise it (and pay for it).

**`--brain-scale`** (default 0.15) is the *maximum* neural influence. Each
individual also carries a `gain` gene in `[0, 2]` that scales its own brain, so
selection can amplify or mute the controller instead of you having to guess. An
untrained brain at high strength drowns the pairwise structure in noise — that
is exactly what the gain gene is there to evolve away from.

## Known limitations / next steps

* **Genome locality.** `brain` reads a cold ~1 KB per particle per evaluation.
  As the number of distinct genomes grows, this falls out of L2 and throughput
  decays (visible in the tick/s column). Fix: sort particles by genome id so a
  workgroup shares one genome. That is the single biggest remaining win.
* **Fixed genome size.** All genomes are the same width, so there is no
  selection pressure on brain size (the per-parameter metabolic cost is
  constant). Variable-size genomes need compression or a chunked layout.
* **No fields yet.** Interactions are pairwise. Phase 2 adds a coarse
  scatter/gather grid (diffusing chemicals, energy that can be eaten) — that is
  what turns "particles" into a trophic ecosystem.
* **Windowed path is untested on this machine.** The offscreen capture exercises
  the whole render pipeline; the surface acquire/present path has not been run
  (a hidden window never gets redraw events). Run `cargo run --release` once to
  confirm.
* Spatial hash overflow past `CELL_CAP = 64` per cell is dropped, not resized.

## Roadmap

| phase | focus |
|---|---|
| 1 ✅ | GPU particle system, per-individual MLP, energy, birth/mutation/death, particle-life structure |
| 2 | Field layer: scatter/gather chemical grid, diffusion, grazing, real predation |
| 3 | Scale: genome-sorted dispatch, f16 genomes, counting-sort hash, 4M+ |
| 4 | Long runs: headless checkpointing, lineage tracking, population statistics over time |
| 5 | CUDA backend for the T4 boxes behind the same pass interface |
