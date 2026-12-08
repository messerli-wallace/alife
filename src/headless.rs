//! Headless driver: the same simulation, no window.
//!
//! This is the entry point the T4 boxes will use for long unattended runs.
//! It must never depend on a surface, which is why `sim` and `render` are
//! separate modules.

use crate::cli::Args;
use crate::config::SimConfig;
use crate::gpu::{Backend, Gpu};
use crate::sim::Sim;
use anyhow::Result;
use std::time::Instant;

pub fn run(cfg: SimConfig, args: &Args) -> Result<()> {
    let backend = Backend::parse(args.backend.as_deref().unwrap_or("auto"))?;
    let gpu = Gpu::new(backend)?;

    log::info!(
        "headless: {} slots, {} genomes, grid {}x{}",
        cfg.max_particles,
        cfg.genome_capacity,
        cfg.grid_dim(),
        cfg.grid_dim()
    );

    let mut sim = Sim::new(&gpu, cfg.clone());
    let frames = args.frames.unwrap_or(2000);
    let every = args.stats_every.unwrap_or(60).max(1);

    let start = Instant::now();
    for i in 0..frames {
        for _ in 0..cfg.substeps.max(1) {
            sim.tick();
        }
        if (i + 1) % every == 0 {
            if let Some(s) = sim.read_stats() {
                let (food, signal, toxin) = sim.read_field_means();
                let (_force, attack, emit) = sim.read_intent_means();
                let elapsed = start.elapsed().as_secs_f64();
                let tps = (i + 1) as f64 / elapsed;
                println!(
                    "tick {:>7}  pop {:>8}  born {:>7}  died {:>7}  E {:.3}  \
                     food {:.2} tox {:.3} sig {:.3}  atk {:.2} emit {:.2}  species [{},{},{},{}]  {:.0} ticks/s",
                    i + 1,
                    s.alive,
                    s.births,
                    s.deaths,
                    s.mean_energy,
                    food,
                    toxin,
                    signal,
                    attack,
                    emit,
                    s.species[0],
                    s.species[1],
                    s.species[2],
                    s.species[3],
                    tps
                );
            }
        }
    }

    // Sanity report: are the particles actually moving?
    let parts = sim.read_particles();
    let alive: Vec<_> = parts
        .iter()
        .filter(|p| (p.flags & crate::sim::FLAG_ALIVE) != 0)
        .collect();
    if !alive.is_empty() {
        let (mut sx, mut sy, mut ss) = (0.0f64, 0.0f64, 0.0f64);
        let (mut emit, mut gain) = (0.0f64, 0.0f64);
        let mut distinct = std::collections::HashSet::new();
        for p in &alive {
            sx += p.pos[0] as f64;
            sy += p.pos[1] as f64;
            ss += (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]) as f64;
            emit += p.emit as f64;
            distinct.insert(p.genome);
        }
        let n = alive.len() as f64;
        let _ = &mut gain;
        println!(
            "final: pop {} centroid ({:.3}, {:.3}) mean |v| {:.4} distinct genomes {} \
             mean emit {:.3}",
            alive.len(),
            sx / n,
            sy / n,
            (ss / n).sqrt(),
            distinct.len(),
            emit / n
        );
    } else {
        println!("final: population extinct");
    }

    println!("ran {frames} ticks in {:.1}s", start.elapsed().as_secs_f64());

    if let Some(out) = &args.render_out {
        let (w, h) = args.render_size.unwrap_or((1600, 900));
        let path = std::path::Path::new(out);
        crate::capture::save_png(&gpu, &sim, w, h, path)?;
        println!("wrote {}", path.display());
    }

    Ok(())
}

