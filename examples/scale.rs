use alife::neural::{Cfg, Engine};
use anyhow::{Result, ensure};
use std::time::Instant;

fn main() -> Result<()> {
    env_logger::init();
    let cfg = Cfg::parse(std::env::args().skip(1))?;
    ensure!(cfg.ticks > 0 && cfg.report_every > 0);
    let end = cfg.ticks;
    let interval = cfg.report_every;
    let mut engine = Engine::new(cfg)?;
    engine.step(2);
    let mut pop = engine.stats().alive;
    ensure!(pop > 0, "empty population after warm-up");
    let mut remaining = end;
    while remaining > 0 {
        let n = interval.min(remaining);
        let start = Instant::now();
        engine.step(n);
        let stats = engine.stats();
        let elapsed = start.elapsed().as_secs_f64();
        ensure!(stats.alive > 0, "empty population at tick {}", engine.tick);
        println!(
            "tick={} steps={n} start={pop} end={} ms={:.3} tps={:.3} energy={:.5}",
            engine.tick,
            stats.alive,
            elapsed * 1000.0 / n as f64,
            n as f64 / elapsed,
            stats.energy
        );
        remaining -= n;
        pop = stats.alive;
    }
    Ok(())
}
