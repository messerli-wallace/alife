//! CPU-side genome construction and initial population spawning.
//!
//! The GPU owns mutation once the sim is running; this module only ever runs at
//! startup (and for tests).

use crate::config::*;
use bytemuck::{Pod, Zeroable};

/// 56 bytes, mirrors the WGSL `Particle` struct exactly.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Particle {
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub attract: [f32; 4],
    pub energy: f32,
    pub genome: u32,
    pub seed: u32,
    pub flags: u32,
    pub species: u32,
    /// Signal emission rate, scaled by this individual's emit gene.
    pub emit: f32,
    /// Ticks lived; drives ageing death.
    pub age: u32,
    pub _pad2: u32,
}

/// 16 bytes, mirrors the WGSL `Instance` struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Instance {
    pub pos: [f32; 2],
    pub size: f32,
    pub color: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<Particle>() == 64);
const _: () = assert!(std::mem::size_of::<Instance>() == 16);

/// Small, fast, deterministic RNG so runs are reproducible from `--seed`.
pub struct Rng(u32);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.f32() * (hi - lo)
    }

    /// Approximate standard normal (sum of uniforms is good enough here).
    pub fn normal(&mut self) -> f32 {
        let s = self.f32() + self.f32() + self.f32() + self.f32() - 2.0;
        s * 1.732
    }
}

/// One random genome: a species tag, an affinity row, and small MLP weights.
pub fn random_genome(rng: &mut Rng) -> Vec<f32> {
    let mut g = vec![0.0f32; GENOME_STRIDE];

    g[OFF_SPECIES] = rng.range(0.0, N_SPECIES as f32 - 0.001);
    g[OFF_GAIN] = 1.0;
    g[OFF_EMIT] = 1.0;

    // Small initial weights: an untrained brain should be a mild perturbation,
    // not a random walk. Scale with fan-in so tanh stays in its linear range.
    let s1 = (1.0 / (BRAIN_IN as f32).sqrt()) * 1.2;
    for w in &mut g[OFF_W1..OFF_B1] {
        *w = rng.normal() * s1;
    }
    for b in &mut g[OFF_B1..OFF_W2] {
        *b = 0.0;
    }
    let s2 = (1.0 / (BRAIN_HIDDEN as f32).sqrt()) * 1.2;
    for w in &mut g[OFF_W2..OFF_B2] {
        *w = rng.normal() * s2;
    }
    for b in &mut g[OFF_B2..GENOME_USED] {
        *b = 0.0;
    }

    g
}

pub struct InitialState {
    pub particles: Vec<Particle>,
    pub genomes: Vec<f32>,
    pub genome_refs: Vec<u32>,
    pub genome_free: Vec<u32>,
    pub genome_free_count: u32,
    pub pfree: Vec<u32>,
    pub pfree_count: u32,
    /// Chemistry grid, `vec4f` per cell, `fg = (food, signal, toxin, 0)`.
    pub field: Vec<f32>,
}

pub fn build(cfg: &SimConfig) -> InitialState {
    let mut rng = Rng::new(cfg.seed);
    let max = cfg.max_particles as usize;
    let cap = cfg.genome_capacity as usize;
    let pop = (cfg.initial_population as usize).min(max);
    let n_gen = (cfg.initial_genomes as usize).clamp(1, cap);

    // --- genomes ------------------------------------------------------------
    let mut genomes = vec![0.0f32; cap * GENOME_STRIDE];
    for g in 0..n_gen {
        let dna = random_genome(&mut rng);
        genomes[g * GENOME_STRIDE..(g + 1) * GENOME_STRIDE].copy_from_slice(&dna);
    }

    // --- particles ----------------------------------------------------------
    let mut particles = vec![Particle::zeroed(); max];
    let world = cfg.world_half * 0.98;
    for i in 0..pop {
        let gid = (i % n_gen) as u32;
        let gbase = gid as usize * GENOME_STRIDE;
        let species = genomes[gbase + OFF_SPECIES].clamp(0.0, N_SPECIES as f32 - 1.0) as u32;

        let mut attract = [0.0f32; 4];
        attract.copy_from_slice(&cfg.attract[species as usize]);

        let angle = rng.range(0.0, std::f32::consts::TAU);
        let speed = rng.range(0.0, cfg.max_speed * 0.5);

        particles[i] = Particle {
            pos: [rng.range(-world, world), rng.range(-world, world)],
            vel: [angle.cos() * speed, angle.sin() * speed],
            attract,
            energy: cfg.repro_energy * 0.5,
            genome: gid,
            seed: rng.next_u32(),
            flags: crate::sim::FLAG_ALIVE,
            species,
            emit: 1.0,
            age: rng.next_u32() % cfg.lifespan.max(1),
            _pad2: 0,
        };
    }

    // --- bookkeeping --------------------------------------------------------
    let mut genome_refs = vec![0u32; cap];
    for p in particles.iter().take(pop) {
        genome_refs[p.genome as usize] += 1;
    }
    let genome_free: Vec<u32> = (n_gen..cap as usize).map(|g| g as u32).collect();

    let pfree: Vec<u32> = (pop..max).map(|i| i as u32).collect();

    // Start in a riche world: every cell at full food, so the first generation
    // has something to eat while the chemistry settles.
    let cells = cfg.field_cells() as usize;
    let mut field = vec![0.0f32; cells * 4];
    for c in 0..cells {
        field[c * 4] = cfg.food_max * 0.5;
    }

    InitialState {
        particles,
        genomes,
        genome_refs,
        genome_free_count: genome_free.len() as u32,
        genome_free,
        pfree_count: pfree.len() as u32,
        pfree,
        field,
    }
}




