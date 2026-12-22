# alife

GPU artificial life in Rust + [wgpu](https://wgpu.rs): hundreds of thousands of particles, each with its own
evolving neural network, living on a shared multi-channel chemical field. They read the field, absorb energy
from it and write back into it; they divide, mutate and die. There is no fitness function: whatever
survives, survives.

The main engine (`alife neural`) is an independent reimplementation of the ideas Fraser Price has described
publicly for his emergent-evolution simulation (field tensor, heritable chemistry, aimed energy writes,
evolving networks). It is not affiliated with him; see [`DESIGN-fraser.md`](DESIGN-fraser.md) for the design
as he described it and [`docs/fraser-emergence.md`](docs/fraser-emergence.md) for what we have tested. Notes on the earlier engine are in [`docs/engine-v1-notes.md`](docs/engine-v1-notes.md).

See [controller assays](docs/controller-assays.md) to test how sensing, recurrence, decisions and energy feedback affect family survival and reproduction.

## Requirements

- Rust (stable, edition 2024): <https://rustup.rs>
- A GPU with Metal (macOS), Vulkan (Linux) or Vulkan/DX12 (Windows). Tested on Apple M5 Max, AMD Radeon AI PRO R9700 and NVIDIA Tesla T4.
- `ffmpeg` on `PATH` for videos, or set `ALIFE_FFMPEG` to its full path.

## Build and run

On macOS, install the Xcode Command Line Tools and, if needed, run `brew install rust ffmpeg`.
The default backend selects Metal automatically. For a quick GPU check after building, run
`./target/release/alife neural --fraser 1 --res 64 --particles 4096 --n-init 512 --ticks 10`.
Look for a positive population and no GPU validation errors. If the device cannot bind enough
genome buffers, reduce `--particles`. The optional cooperative brain falls back to per-lane
execution on devices that do not guarantee 32-wide subgroups.
See [Metal benchmarks](docs/metal-benchmark.md) for timings and commands from 250K to 3M cells.

```sh
cargo build --release
# a membraned-organism world (140k particles on a 256^2 field), 20k ticks, saving a replay of the last frames
./target/release/alife neural --fraser 1 --res 256 --particles 140000 --n-init 12000 --ticks 20000 --replay out.alr
# render the replay to a 1080p video
./target/release/render out.alr out.mp4 --dots voronoi --size 1080 --field-gain 0.25
```

Full, tuned recipes are in [`tools/colab/arms-colab.txt`](tools/colab/arms-colab.txt) (one per line, after
the `|`). `ALIFE_ADAPTER=<pci bus id>` picks a GPU when there are several. `cargo test` parses and validates
the shaders. The older particle-life engine is still the default (`cargo run --release`, `--help` for flags).

### High-resolution replay shots

Zoom before encoding so each particle gets more pixels. This example uses a 256 × 256
world and keeps the camera centered on the middle of the field.

```sh
./target/release/render out.alr shot.mp4 --center 128,128 --zoom 2 --dots voronoi \
  --dot-scale 1.25 --exposure 1.38 --field-gain 0.75 --size 3240 --film-size 2160 \
  --fps 30 --crf 14 --threads 6 --preset fast
```

- `--center x,y` uses field coordinates measured from the top left. Add `--pan dx,dy`
  for a linear move centered there, with total displacement in field units. Omit
  both to keep automatic tracking. On a 1024 × 1024 field the midpoint is `512,512`.
- For a world with periodic boundaries, pass `--wrap 1` to the renderer to follow
  particles and the field across the seam. Otherwise the camera stays inside the field.
- `--film-size N` enables a caption-free shot with fixed field gain, thinner
  Voronoi edges, Lanczos downsampling, BT.709 color and MP4 fast start. N must be
  even and no greater than `--size`. Lower both sizes or the thread count to save RAM.
  `--exposure` scales Voronoi particle brightness. Original render defaults still apply
  without these options.
- `--start 30 --stride 2 --frames 120` skips the first 30 recorded frames, then takes
  up to 120 frames at every other sample. No extra simulation ticks are generated.

### Numerical troubleshooting

If aggressive neural settings produce nonfinite motion on Metal, try adding
`--bounded-tanh 1` to `alife neural`. This experimental switch clamps scalar tanh inputs
to ±16 before evaluation. It is off by default. Record its use with the run settings
because it can change trajectories. Rendering an existing replay never requires it.

## Run on Google Colab

Open [`tools/colab/alife_colab.ipynb`](https://colab.research.google.com/github/messerli-wallace/alife/blob/master/tools/colab/alife_colab.ipynb)
in Colab, pick an NVIDIA GPU runtime (T4, L4, A100) and *Run all*. It installs the Vulkan driver, builds the
engine, runs the recipes in checkpointed chunks on Google Drive (a disconnect resumes where it stopped) and
renders videos. TPUs can't run it (no Vulkan).

## Layout

| path | what |
|---|---|
| `src/neural/` | the main engine: host code (`mod.rs`) and the WGSL compute shader |
| `src/pure/`, `src/sim/` | earlier engines |
| `src/bin/render.rs` | replay (`.alr`) to video |
| `tools/` | analysis scripts (lineage placement, knockouts, motion stats, ...), replay viewer, batch arms |
| `tools/colab/` | Colab notebook, Vulkan setup, chunked/resumable runner |

## Contributing

Issues and pull requests are welcome. Before committing, enable the repo's hook once with
`git config core.hooksPath tools/hooks`: it blocks API keys and anything matching your own
`.private-patterns` (a git-ignored list of names you never want published).

## License

[MIT](LICENSE)
