//! End-to-end check of the field tensor: a value poked into a free channel must
//! diffuse into the neighbouring cells and fade from its origin.
//!
//! This is the acceptance test for TODO step 1 ("a particle can write 0.1 into a
//! channel and a neighbour reads it a tick later"). Channel 7 is the spare
//! diffusing channel — 4..6 are phase fields now — so a host poke is the only
//! writer, which makes the test unambiguous: anything the neighbours see came
//! through the diffusion pass.

use alife::config::{SimConfig, CH_FOOD, FIELD_CHANNELS};
use alife::gpu::{Backend, Gpu};
use alife::sim::Sim;

#[test]
fn free_channel_diffuses_to_neighbours() {
    let Ok(gpu) = Gpu::new(Backend::Auto) else {
        eprintln!("no GPU adapter, skipping");
        return;
    };

    let mut cfg = SimConfig::default();
    cfg.max_particles = 4096;
    cfg.initial_population = 4000;
    cfg.initial_genomes = 4000;
    cfg.genome_capacity = 4096;
    cfg.auto_size();
    let mut sim = Sim::new(&gpu, cfg);

    let res = sim.cfg.field_grid().0;
    let stride = FIELD_CHANNELS as usize;
    let ch = 7usize;
    let cx = res / 2;
    let cy = res / 2;
    let centre = cy * res + cx;

    sim.poke_field(centre, ch as u32, 1.0);
    for _ in 0..300 {
        sim.tick();
    }

    let field = sim.read_field_raw();
    assert_eq!(field.len(), (res * res) as usize * stride);

    let at = |x: u32, y: u32| field[(y * res + x) as usize * stride + ch];
    let here = at(cx, cy);
    let neighbours = [at(cx + 1, cy), at(cx - 1, cy), at(cx, cy + 1), at(cx, cy - 1)];

    assert!(here < 1.0, "spike never left the cell: {}", here);
    assert!(here > 0.0, "spike decayed to nothing before spreading");
    assert!(
        neighbours.iter().all(|v| *v > 0.0),
        "a neighbour saw nothing of the spike: {:?}",
        neighbours
    );
    assert!(
        neighbours.iter().all(|v| *v < here),
        "neighbour hotter than the source: {:?}",
        neighbours
    );
    assert_eq!(at(0, 0), 0.0, "write bled into an unrelated cell");
    let food: f32 = (0..res * res)
        .map(|c| field[c as usize * stride + CH_FOOD as usize])
        .sum();
    assert!(food > 0.0, "food channel was disturbed by the tensor layout");
}
