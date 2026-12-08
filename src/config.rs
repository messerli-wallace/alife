//! Simulation configuration and the GPU parameter block.
//!
//! Everything that tunes behaviour lives here. The single source of truth for
//! GPU-side constants is [`params`] + [`PARAM_FIELDS`]; the WGSL prelude is
//! generated from them (see `sim::wgsl`), so shaders can never drift.

use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// Genome layout — one flat f32 array per genome.
//
// A genome is a tiny MLP plus a "chemical" identity:
//
//   [ species | attraction row (4) | W1 | b1 | W2 | b2 ]
//
// The attraction row is the classic particle-life matrix row for this
// individual's species, so the baseline behaviour is already evolvable before
// the brain has learned anything.
// ---------------------------------------------------------------------------

pub const GENOME_STRIDE: usize = 256;

pub const N_SPECIES: usize = 4;

pub const BRAIN_IN: usize = 12;
pub const BRAIN_HIDDEN: usize = 16;
pub const BRAIN_OUT: usize = 2;

pub const OFF_SPECIES: usize = 0;
/// Per-individual scale on its neural output. Lets selection amplify or
/// silence the brain instead of us guessing one global strength.
pub const OFF_GAIN: usize = 1;
pub const OFF_W1: usize = 8;
pub const OFF_B1: usize = OFF_W1 + BRAIN_IN * BRAIN_HIDDEN;
pub const OFF_W2: usize = OFF_B1 + BRAIN_HIDDEN;
pub const OFF_B2: usize = OFF_W2 + BRAIN_HIDDEN * BRAIN_OUT;

/// Number of genome floats that carry meaning (the rest of the stride is pad).
pub const GENOME_USED: usize = OFF_B2 + BRAIN_OUT;

const _: () = assert!(GENOME_USED <= GENOME_STRIDE);

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

/// World area per particle slot. Derived from [`SimConfig::target_neighbours`]:
/// the arena grows with the particle count so that density — and therefore
/// neighbour count, compute cost and the physical scale of structures — stays
/// the same whether you asked for 50k or 5M particles.
pub const AREA_PER_PARTICLE: f32 = 2.0e-5;

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub max_particles: u32,
    pub initial_population: u32,
    pub genome_capacity: u32,
    pub initial_genomes: u32,

    /// Half-extent of the world; particles live in `[-world, world]^2`.
    pub world_half: f32,
    /// Interaction radius. Cell size is pinned to this so a 3x3 cell scan is exact.
    pub radius: f32,
    /// Hard-core fraction of the radius (particle-life `beta`).
    pub beta: f32,

    pub force_scale: f32,
    pub brain_scale: f32,
    pub max_speed: f32,
    pub damping: f32,
    pub dt: f32,

    // --- energy economy -----------------------------------------------------
    /// Energy injected per second into a particle in an uncrowded region.
    pub sun_rate: f32,
    /// How strongly local density suppresses that income (competition).
    pub crowd_penalty: f32,
    /// Baseline upkeep per second.
    pub metabolic_base: f32,
    /// Additional upkeep per genome parameter per second (selection against big brains).
    pub metabolic_per_param: f32,
    /// Upkeep proportional to kinetic energy (moving is expensive).
    pub move_cost: f32,

    // --- reproduction -------------------------------------------------------
    pub repro_energy: f32,
    /// Probability per second of splitting when above `repro_energy`.
    pub repro_rate: f32,
    /// Energy burned by the act of dividing.
    pub repro_cost: f32,

    pub mutation_rate: f32,
    pub mutation_scale: f32,

    /// Ticks between genome-pool garbage collections.
    pub gc_interval: u32,
    /// Physics ticks per brain evaluation. Brains are expensive because each
    /// read is a cold 1 KB of genome, so they run slower than the physics.
    pub brain_interval: u32,
    pub seed: u32,
    /// Simulation ticks advanced per rendered frame.
    pub substeps: u32,
    /// Cap used for the spatial hash bucket size.
    pub cell_capacity: u32,
    /// How many neighbours each creature should perceive at the target density.
    /// This is the main knob for both compute cost (linear in it) and the
    /// physical scale of emergent structures.
    pub target_neighbours: f32,

    /// Global affinity matrix (see [`SimParams::attract`]). Regenerated from
    /// the seed by [`SimConfig::auto_size`].
    pub attract: [[f32; 4]; 4],
}

impl Default for SimConfig {
    fn default() -> Self {
        let mut cfg = Self {
            max_particles: 1_000_000,
            initial_population: 300_000,
            genome_capacity: 0, // 0 = derive from max_particles
            initial_genomes: 64,

            world_half: 1.0,
            radius: 0.012,
            beta: 0.3,

            force_scale: 0.4,
            brain_scale: 0.25,
            max_speed: 0.08,
            damping: 3.0,
            dt: 1.0 / 60.0,

            sun_rate: 0.55,
            crowd_penalty: 0.96,
            metabolic_base: 0.15,
            metabolic_per_param: 0.00025,
            move_cost: 0.5,

            repro_energy: 1.0,
            repro_rate: 1.0,
            repro_cost: 0.15,

            mutation_rate: 0.02,
            mutation_scale: 0.15,

            gc_interval: 10,
            brain_interval: 4,
            seed: 0x5EED_1234,
            substeps: 1,
            cell_capacity: 64,
            target_neighbours: 22.0,
            attract: [[0.0; 4]; 4],
        };
        cfg.auto_size();
        cfg
    }
}

impl SimConfig {
    /// Scale the arena and the genome pool from the requested capacity.
    ///
    /// The arena is scaled so density (and therefore neighbour counts) is
    /// independent of how many particles we asked for. The genome pool is sized
    /// one-slot-per-individual: with mutation on every birth, nearly every
    /// living creature carries a distinct genome, and a smaller pool silently
    /// degrades reproduction into cloning.
    pub fn auto_size(&mut self) {
        let area = self.area_per_particle() * self.max_particles as f32;
        self.world_half = (area * 0.25).sqrt().max(0.25);
        if self.genome_capacity == 0 {
            self.genome_capacity = self.max_particles.max(2048);
        }
        self.initial_genomes = self.initial_genomes.clamp(1, self.genome_capacity);

        // Deterministic random chemistry: asymmetric on purpose, because the
        // asymmetry (a != b for a pair) is what produces orbits and blobs
        // instead of symmetric collapse.
        let mut x = self.seed ^ 0xA77A_C710;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for row in self.attract.iter_mut() {
            for v in row.iter_mut() {
                *v = next();
            }
        }
    }

    pub fn grid_dim(&self) -> u32 {
        ((2.0 * self.world_half) / self.radius).ceil().max(1.0) as u32
    }

    /// Area each particle slot may occupy, chosen so that the expected
    /// neighbour count inside `radius` equals `target_neighbours`.
    pub fn area_per_particle(&self) -> f32 {
        let n = self.target_neighbours.max(1.0);
        (std::f32::consts::PI * self.radius * self.radius / n).max(1e-7)
    }

    /// Expected neighbours within `radius` at a given population.
    pub fn neighbours_at(&self, population: f32) -> f32 {
        let area = 4.0 * self.world_half * self.world_half;
        population * std::f32::consts::PI * self.radius * self.radius / area
    }
}

/// 1.2M / 980k style formatting for the window title.
pub fn fmt_count(n: u32) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f32 / 1e6)
    } else if n >= 1_000 {
        format!("{:.0}k", n as f32 / 1e3)
    } else {
        format!("{n}")
    }
}

// ---------------------------------------------------------------------------
// GPU parameter block
//
// Field order must match `PARAM_FIELDS` exactly. `sim::wgsl` regenerates the
// WGSL struct from the same list and asserts the byte size.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SimParams {
    pub dt: f32,
    pub time: f32,
    pub tick: u32,
    pub max_slots: u32,

    pub world: f32,
    pub cell_size: f32,
    pub inv_cell: f32,
    pub radius: f32,

    pub beta: f32,
    pub force_scale: f32,
    pub brain_scale: f32,
    pub max_speed: f32,

    pub damping: f32,
    pub sun_rate: f32,
    pub crowd_penalty: f32,
    pub metabolic_base: f32,

    pub metabolic_per_param: f32,
    pub repro_energy: f32,
    pub repro_rate: f32,
    pub repro_cost: f32,

    pub mutation_rate: f32,
    pub mutation_scale: f32,
    pub genome_capacity: u32,
    pub grid_w: u32,

    pub grid_h: u32,
    pub seed: u32,
    pub gc_interval: u32,
    pub move_cost: f32,

    /// Brain evaluations per physics tick (e.g. 4 = think every 4th tick).
    pub brain_interval: u32,
    /// 1 / target_neighbours: normalises perceived density so the crowding
    /// budget is expressed in units of the target density.
    pub inv_neighbours: f32,
    pub _pad2: f32,
    pub _pad3: f32,

    /// Global affinity matrix: row i is how species i feels about species j.
    /// Shared by everyone — this is the "chemistry" that makes coherent
    /// structures possible. Evolution acts on the brain, not on this table.
    pub attract: [[f32; 4]; 4],
}

/// `(name, wgsl_type)` pairs — order must mirror [`SimParams`].
pub const PARAM_FIELDS: &[(&str, &str)] = &[
    ("dt", "f32"),
    ("time", "f32"),
    ("tick", "u32"),
    ("max_slots", "u32"),
    ("world", "f32"),
    ("cell_size", "f32"),
    ("inv_cell", "f32"),
    ("radius", "f32"),
    ("beta", "f32"),
    ("force_scale", "f32"),
    ("brain_scale", "f32"),
    ("max_speed", "f32"),
    ("damping", "f32"),
    ("sun_rate", "f32"),
    ("crowd_penalty", "f32"),
    ("metabolic_base", "f32"),
    ("metabolic_per_param", "f32"),
    ("repro_energy", "f32"),
    ("repro_rate", "f32"),
    ("repro_cost", "f32"),
    ("mutation_rate", "f32"),
    ("mutation_scale", "f32"),
    ("genome_capacity", "u32"),
    ("grid_w", "u32"),
    ("grid_h", "u32"),
    ("seed", "u32"),
    ("gc_interval", "u32"),
    ("move_cost", "f32"),
    ("brain_interval", "u32"),
    ("inv_neighbours", "f32"),
    ("_pad2", "f32"),
    ("_pad3", "f32"),
];

const _: () = assert!(PARAM_FIELDS.len() * 4 + 64 == std::mem::size_of::<SimParams>());

impl SimParams {
    pub fn new(cfg: &SimConfig) -> Self {
        Self {
            dt: cfg.dt,
            time: 0.0,
            tick: 0,
            max_slots: cfg.max_particles,

            world: cfg.world_half,
            cell_size: cfg.radius,
            inv_cell: 1.0 / cfg.radius,
            radius: cfg.radius,

            beta: cfg.beta,
            force_scale: cfg.force_scale,
            brain_scale: cfg.brain_scale,
            max_speed: cfg.max_speed,

            damping: cfg.damping,
            sun_rate: cfg.sun_rate,
            crowd_penalty: cfg.crowd_penalty,
            metabolic_base: cfg.metabolic_base,

            metabolic_per_param: cfg.metabolic_per_param,
            repro_energy: cfg.repro_energy,
            repro_rate: cfg.repro_rate,
            repro_cost: cfg.repro_cost,

            mutation_rate: cfg.mutation_rate,
            mutation_scale: cfg.mutation_scale,
            genome_capacity: cfg.genome_capacity,
            grid_w: cfg.grid_dim(),

            grid_h: cfg.grid_dim(),
            seed: cfg.seed,
            gc_interval: cfg.gc_interval.max(1),
            move_cost: cfg.move_cost,

            brain_interval: cfg.brain_interval.max(1),
            inv_neighbours: 1.0 / cfg.target_neighbours.max(1.0),
            _pad2: 0.0,
            _pad3: 0.0,

            attract: cfg.attract,
        }
    }
}

