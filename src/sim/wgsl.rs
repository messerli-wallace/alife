//! WGSL prelude generation.
//!
//! Constants and the `Params` struct are emitted from the Rust definitions in
//! `config`, so a layout change is a single-place edit and shaders can never
//! silently disagree with the host.

use crate::config::*;
use std::fmt::Write as _;

pub fn prelude() -> String {
    let mut s = String::with_capacity(4096);
    s.push_str("// AUTO-GENERATED from src/config.rs — do not edit.\n");

    macro_rules! c {
        ($name:literal, $val:expr) => {
            let _ = writeln!(s, "const {}: u32 = {}u;", $name, $val);
        };
    }
    c!("N_SPECIES", N_SPECIES);
    c!("GENOME_STRIDE", GENOME_STRIDE);
    c!("GENOME_USED", GENOME_USED);
    c!("BRAIN_IN", BRAIN_IN);
    c!("BRAIN_HIDDEN", BRAIN_HIDDEN);
    c!("BRAIN_OUT", BRAIN_OUT);
    c!("OFF_SPECIES", OFF_SPECIES);
    c!("OFF_GAIN", OFF_GAIN);
    c!("OFF_W1", OFF_W1);
    c!("OFF_B1", OFF_B1);
    c!("OFF_W2", OFF_W2);
    c!("OFF_B2", OFF_B2);
    c!("CELL_CAP", crate::sim::CELL_CAP);
    c!("COUNTER_PFREE", crate::sim::COUNTER_PFREE);
    c!("COUNTER_GFREE", crate::sim::COUNTER_GFREE);
    c!("COUNTER_DRAW", crate::sim::COUNTER_DRAW);
    c!("STAT_BIRTHS", crate::sim::STAT_BIRTHS);
    c!("STAT_DEATHS", crate::sim::STAT_DEATHS);
    c!("STAT_ENERGY", crate::sim::STAT_ENERGY);
    c!("STAT_ALIVE", crate::sim::STAT_ALIVE);
    c!("STAT_SPECIES", crate::sim::STAT_SPECIES);
    c!("FLAG_ALIVE", crate::sim::FLAG_ALIVE);
    c!("INVALID_SLOT", crate::sim::INVALID_SLOT);

    s.push_str("\nstruct Params {\n");
    for (name, ty) in PARAM_FIELDS {
        let _ = writeln!(s, "  {name}: {ty},");
    }
    s.push_str("  attract: array<vec4f, 4>,\n");
    s.push_str("};\n");

    s.push_str(SHARED);
    s
}

/// Code shared by every pass: the data layouts, RNG and small utilities.
const SHARED: &str = r#"
struct Particle {
  pos: vec2f,
  vel: vec2f,
  attract: array<f32, 4>,   // this individual's affinity to each species
  energy: f32,
  genome: u32,
  seed: u32,
  flags: u32,
  species: u32,
  _pad: u32,
};

struct Instance {
  pos: vec2f,
  size: f32,
  color: u32,      // packed RGBA8, matches the vertex attribute format
};

fn hash_u32(x: u32) -> u32 {
  var h = x;
  h ^= h >> 16u;
  h *= 0x7feb352du;
  h ^= h >> 15u;
  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return h;
}

fn rand01(seed: u32) -> f32 {
  return f32(hash_u32(seed)) * (1.0 / 4294967296.0);
}

fn is_alive(p: Particle) -> bool {
  return (p.flags & FLAG_ALIVE) != 0u;
}
"#;
