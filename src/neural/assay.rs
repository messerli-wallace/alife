use super::{Cfg, Engine, Particle, pcg};
use anyhow::{Result, ensure};
use std::io::{BufWriter, Write};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Assay {
    #[default]
    Off,
    Capture,
    Decisions,
    Feedback,
    Sham,
}

impl Assay {
    pub(super) fn active(self) -> bool {
        matches!(self, Self::Decisions | Self::Feedback | Self::Sham)
    }

    pub(super) fn validate(self, cfg: &Cfg) -> Result<()> {
        if !self.active() {
            ensure!(
                cfg.assay_output.is_none() && cfg.assay_rotation == 0,
                "assay output and rotation require a trial"
            );
            ensure!(
                self != Self::Capture || cfg.save.is_some(),
                "--assay capture requires --save"
            );
            return Ok(());
        }
        ensure!(cfg.assay_rotation < 8, "--assay-rotation must be 0..7");
        ensure!(
            cfg.load.is_some() && cfg.assay_output.is_some(),
            "trials require --load and --assay-output"
        );
        ensure!(
            cfg.spawn_n == 0 && cfg.merge == 0.0 && cfg.hgt == 0.0,
            "trials require --spawn-n 0, --merge 0 and --hgt 0"
        );
        ensure!(
            cfg.gate_static == 0.0 && cfg.save.is_none(),
            "trials cannot use --gate-static or --save"
        );
        ensure!(
            cfg.report_every > 0 && cfg.ticks > 0,
            "trials require positive ticks and report interval"
        );
        ensure!(
            self != Self::Feedback || cfg.plast > 0.0,
            "feedback trials require positive --plast"
        );
        Ok(())
    }
}

fn arm(slot: u32, rotation: u32) -> usize {
    ((pcg(slot ^ 4139183) ^ rotation) & 7) as usize
}

fn cohort(p: &Particle, slot: u32, rotation: u32) -> usize {
    let tile = |v: f32| ((v + 1.) * 8.).clamp(0., 15.) as usize;
    (tile(p.pos[0]) + 16 * tile(p.pos[1])) * 8 + arm(slot, rotation)
}

const GROUPS: usize = 256 * 8;

fn count(
    founders: &[Particle],
    labels: &[u32],
    particles: &[Particle],
    elapsed: u32,
    rotation: u32,
) -> Result<Vec<[u32; 3]>> {
    let mut seen = vec![false; founders.len()];
    let mut counts = vec![[0; 3]; GROUPS];
    for (i, p) in particles.iter().enumerate().filter(|(_, p)| p.alive != 0) {
        let j = labels[i] as usize;
        ensure!(
            j < founders.len() && founders[j].alive != 0,
            "invalid founder for slot {i}"
        );
        ensure!(
            p.energy.is_finite()
                && p.pos.iter().all(|x| x.is_finite())
                && p.vel.iter().all(|x| x.is_finite()),
            "nonfinite particle at slot {i}"
        );
        let row = &mut counts[cohort(&founders[j], j as u32, rotation)];
        row[0] += 1;
        row[1] += u32::from(i == j && founders[j].age.checked_add(elapsed) == Some(p.age));
        row[2] += u32::from(!seen[j]);
        seen[j] = true;
    }
    Ok(counts)
}

pub(super) struct Trial {
    founders: Vec<Particle>,
    start: u32,
    file: BufWriter<std::fs::File>,
}

impl Trial {
    pub(super) fn start(engine: &Engine) -> Result<Option<Self>> {
        let Some(path) = &engine.cfg.assay_output else {
            return Ok(None);
        };
        let mut trial = Self {
            founders: engine.particles(),
            start: engine.tick,
            file: BufWriter::new(std::fs::File::create_new(path)?),
        };
        writeln!(trial.file, "elapsed,tile,arm,living,originals,represented")?;
        trial.sample(engine)?;
        Ok(Some(trial))
    }

    pub(super) fn sample(&mut self, engine: &Engine) -> Result<()> {
        let bytes = engine.read_at(
            &engine.jobs,
            engine.assay_offset * 4,
            engine.cfg.n_max as u64 * 4,
        );
        let elapsed = engine.tick - self.start;
        let counts = count(
            &self.founders,
            bytemuck::cast_slice(&bytes),
            &engine.particles(),
            elapsed,
            engine.cfg.assay_rotation,
        )?;
        for (i, [live, original, lines]) in counts.into_iter().enumerate() {
            if live > 0 || i == 0 {
                writeln!(
                    self.file,
                    "{elapsed},{},{},{live},{original},{lines}",
                    i / 8,
                    i % 8
                )?;
            }
        }
        self.file.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_trials_are_rejected_before_gpu_setup() {
        let mut cfg = Cfg {
            assay: Assay::Feedback,
            load: Some("capture".into()),
            assay_output: Some("counts".into()),
            spawn_n: 0,
            plast: 0.1,
            ticks: 10,
            ..Cfg::default()
        };
        assert!(cfg.assay.validate(&cfg).is_ok());
        cfg.assay_rotation = 8;
        assert!(cfg.assay.validate(&cfg).is_err());
        cfg.assay_rotation = 0;
        cfg.plast = 0.;
        assert!(cfg.assay.validate(&cfg).is_err());
        cfg.assay = Assay::Decisions;
        cfg.spawn_n = 1;
        assert!(cfg.assay.validate(&cfg).is_err());
    }

    #[test]
    fn every_founder_visits_every_arm() {
        for slot in 0..500 {
            let mut arms: Vec<_> = (0..8).map(|r| arm(slot, r)).collect();
            arms.sort();
            assert_eq!(arms, (0..8).collect::<Vec<_>>());
        }
    }

    #[test]
    fn children_follow_the_founders_tile_and_reused_slots_are_not_originals() {
        let p = Particle {
            alive: 1,
            age: 4,
            pos: [-1., -1.],
            ..Default::default()
        };
        let child = Particle {
            age: 1,
            pos: [1., 1.],
            ..p
        };
        let founders = [p, Particle::default()];
        let k = arm(0, 0);
        let rows = count(&founders, &[0, 0], &[Particle { age: 6, ..p }, child], 2, 0).unwrap();
        assert_eq!(rows[k], [2, 1, 1]);
        assert_eq!(
            count(&founders, &[0, 0], &[child, child], 2, 0).unwrap()[k],
            [2, 0, 1]
        );
        assert!(count(&founders, &[0, 1], &[p, child], 2, 0).is_err());
    }
}
