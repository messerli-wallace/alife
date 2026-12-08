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
                let (_force, attack, emit, _diet, _crawl) = sim.read_intent_means();
                let elapsed = start.elapsed().as_secs_f64();
                let tps = (i + 1) as f64 / elapsed;
                println!(
                    "tick {:>7}  pop {:>8}  born {:>7}  died {:>7}  E {:.3}  \
                     food {:.2} tox {:.3} sig {:.3}  atk {:.2} emit {:.2}  div {:.2}  {:.0} ticks/s",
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
                    s.diversity(),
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
        let (mut emit, mut crawl) = (0.0f64, 0.0f64);
        let mut distinct = std::collections::HashSet::new();
        for p in &alive {
            sx += p.pos[0] as f64;
            sy += p.pos[1] as f64;
            ss += (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1]) as f64;
            emit += p.emit as f64;
            crawl += p.crawl as f64;
            distinct.insert(p.genome);
        }
        let n = alive.len() as f64;
        println!(
            "final: pop {} centroid ({:.3}, {:.3}) mean |v| {:.4} distinct genomes {} \
             mean emit {:.3} crawl {:.3}",
            alive.len(),
            sx / n,
            sy / n,
            (ss / n).sqrt(),
            distinct.len(),
            emit / n,
            crawl / n
        );

        // Are creatures actually sitting on the good ground? Fertility is the
        // 4th channel of the field. `bias` is occupancy-weighted fertility minus
        // the global mean: positive means habitat selection has evolved.
        let field = sim.read_field_raw();
        let res = sim.cfg.field_grid().0 as usize;
        if field.len() >= res * res * 4 && res > 0 {
            let mut fert_sum = 0.0f64;
            for c in 0..res * res {
                fert_sum += field[c * 4 + 3] as f64;
            }
            let fert_mean = fert_sum / (res * res) as f64;

            let mut occ = 0.0f64;
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                occ += field[(cy * res + cx) * 4 + 3] as f64;
            }
            let occ_mean = occ / n;
            println!(
                "habitat: mean fertility {:.3}  occupied {:.3}  bias {:+.3}",
                fert_mean,
                occ_mean,
                occ_mean - fert_mean
            );

            // Clumping: what share of the population sits in the densest 5% of
            // occupied cells? Uniform dispersal gives ~5%; real aggregation is
            // 3-10x that.
            let mut counts = vec![0u32; res * res];
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                counts[cy * res + cx] += 1;
            }
            let mut occupied: Vec<u32> = counts.iter().copied().filter(|c| *c > 0).collect();
            occupied.sort_unstable_by(|a, b| b.cmp(a));
            let top = (occupied.len() / 20).max(1);
            let in_top: u64 = occupied.iter().take(top).map(|c| *c as u64).sum();
            println!(
                "clumping: {:.1}% of particles in the densest {:.0}% of cells \
                 (uniform would be {:.1}%)",
                100.0 * in_top as f64 / n,
                100.0 * top as f64 / res as f64 / res as f64,
                100.0 * top as f64 / res as f64 / res as f64
            );

            // Diet specialisation: does foraging strategy track the local toxin
            // it has to live in? That is the agent doing the selecting.
            let (mut hot_diet, mut hot_n, mut cool_diet, mut cool_n) = (0.0f64, 0.0, 0.0f64, 0.0);
            let mut diet_total = 0.0f64;
            let mut hot_toxin = 0.0f64;
            let mut cool_toxin = 0.0f64;
            for p in &alive {
                let cx = (((p.pos[0] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let cy = (((p.pos[1] + sim.cfg.world_half) / (2.0 * sim.cfg.world_half))
                    * res as f32)
                    .clamp(0.0, (res - 1) as f32) as usize;
                let tox = field[(cy * res + cx) * 4 + 2] as f64;
                diet_total += p.diet as f64;
                // Split at the mean toxin the population actually experiences.
                if tox >= 0.12 {
                    hot_diet += p.diet as f64;
                    hot_toxin += tox;
                    hot_n += 1.0;
                } else {
                    cool_diet += p.diet as f64;
                    cool_toxin += tox;
                    cool_n += 1.0;
                }
            }
            if hot_n > 0.0 && cool_n > 0.0 {
                println!(
                    "diet: mean {:.3}  in hot ground {:.3} (tox {:.3}, n={})  \
                     in cool ground {:.3} (tox {:.3}, n={})  split {:+.3}",
                    diet_total / n,
                    hot_diet / hot_n,
                    hot_toxin / hot_n,
                    hot_n as u32,
                    cool_diet / cool_n,
                    cool_toxin / cool_n,
                    cool_n as u32,
                    hot_diet / hot_n - cool_diet / cool_n
                );
            }
        }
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






