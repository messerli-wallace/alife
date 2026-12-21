# alife

GPU artificial life in Rust + [wgpu](https://wgpu.rs): hundreds of thousands of particles, each with its own
evolving neural network, living on a shared multi-channel chemical field. They read the field, absorb energy
from it and write back into it; they divide, mutate and die. There is no fitness function: whatever
survives, survives.

The main engine (`alife neural`) is an independent reimplementation of the ideas Fraser Price has described
publicly for his emergent-evolution simulation (field tensor, heritable chemistry, aimed energy writes,
evolving networks). It is not affiliated with him; see [`DESIGN-fraser.md`](DESIGN-fraser.md) for the design
as he described it and [`docs/fraser-emergence.md`](docs/fraser-emergence.md) for what we have tested. Notes on the earlier engine are in [`docs/engine-v1-notes.md`](docs/engine-v1-notes.md).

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
