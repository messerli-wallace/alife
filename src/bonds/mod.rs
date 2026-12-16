//! Paradigm 3: ALIEN-Inspired Clonal Soft-Body Neural Organisms.
//!
//! Multicellular bodies physically bound by elastic springs formed during cell division,
//! with gap-junction neural signaling waves along bonds, vascular nutrient sharing across
//! tissues, muscle undulation + ciliary swimming, cell differentiation (autotroph, muscle,
//! predator mouth), and budding/detachment reproduction.
//!
//! Run with: `alife bonds [options]`
//! Options: --n N --ticks N --seed N --world F --video PATH --snap PATH --frames N --frame-every N --size N

use anyhow::{Context, Result, bail};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const MAX_BONDS: usize = 6;
const FOOD_RES: usize = 160;

#[derive(Clone, Copy)]
struct Genome {
    // Morphology & developmental rules
    max_bonds: f32,     // 1.5..5.5 -> chains/worms (2), branching fins (3), solid fish/plates (4-5)
    body_cap: f32,      // target organism bond depth / generation cap (3..22)
    triangulate: f32,   // 0..1 probability of cross-linking child to neighbor (rigid body vs flexible worm)
    branch_ang: f32,    // preferred division angle offset (-1.2..1.2 rad)
    rest_len: f32,      // equilibrium bond length (1.05..1.55)
    // Physiology & neural oscillator / chemotaxis
    osc_freq: f32,      // internal pacemaker frequency (0.04..0.28)
    wave_coup: f32,     // gap-junction coupling along bonds (0.2..1.2)
    muscle_amp: f32,    // rhythmic bond contraction amplitude (0.0..0.32)
    cilia_gain: f32,    // directional swimming thrust along body axis (0.0..0.45)
    food_steer: f32,    // chemotactic steering gain toward nutrient gradients (0.0..1.6)
    pred_bias: f32,     // tendency for tip/mouth cells to differentiate into predators (-1..1)
    auto_bias: f32,     // tendency for core cells to specialize in photosynthesis/grazing (-1..1)
    hue: f32,           // lineage hue [0, 1)
}

#[derive(Clone, Copy)]
struct Cell {
    pos: [f32; 2],
    vel: [f32; 2],
    dir: [f32; 2],      // unit orientation vector (for body-frame sensing & ciliary swimming)
    energy: f32,
    state: [f32; 2],    // 2D neural oscillator / gap-junction signal (s0 = muscle/wave, s1 = phase/turn)
    gen_depth: u8,      // developmental step inside organism (0 = root/head, increases toward tail/rim)
    role: u8,           // 0 = autotroph/digestive (emerald/gold), 1 = muscle/fin (cyan/blue), 2 = mouth/predator (magenta/crimson)
    age: u32,
    alive: bool,
    bonds: [i32; MAX_BONDS],
    nbonds: usize,
    g: Genome,
}

impl Default for Cell {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0],
            vel: [0.0, 0.0],
            dir: [1.0, 0.0],
            energy: 0.0,
            state: [0.0, 0.0],
            gen_depth: 0,
            role: 0,
            age: 0,
            alive: false,
            bonds: [-1; MAX_BONDS],
            nbonds: 0,
            g: Genome {
                max_bonds: 3.0,
                body_cap: 10.0,
                triangulate: 0.5,
                branch_ang: 0.0,
                rest_len: 1.25,
                osc_freq: 0.14,
                wave_coup: 0.6,
                muscle_amp: 0.2,
                cilia_gain: 0.22,
                food_steer: 0.8,
                pred_bias: 0.0,
                auto_bias: 0.3,
                hue: 0.5,
            },
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) ^ self.0) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn sym(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
}

fn find_ffmpeg() -> String {
    if let Ok(p) = std::env::var("ALIFE_FFMPEG") {
        if !p.trim().is_empty() {
            return p;
        }
    }
    "ffmpeg".to_string()
}

fn hsv_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i.rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[inline]
fn torus_delta(a: [f32; 2], b: [f32; 2], world: f32) -> [f32; 2] {
    let mut dx = b[0] - a[0];
    let mut dy = b[1] - a[1];
    let hw = world * 0.5;
    if dx > hw { dx -= world; }
    if dx < -hw { dx += world; }
    if dy > hw { dy -= world; }
    if dy < -hw { dy += world; }
    [dx, dy]
}

fn add_bond(cells: &mut [Cell], a: usize, b: usize) -> bool {
    if a == b || !cells[a].alive || !cells[b].alive {
        return false;
    }
    if cells[a].nbonds >= MAX_BONDS || cells[b].nbonds >= MAX_BONDS {
        return false;
    }
    for k in 0..cells[a].nbonds {
        if cells[a].bonds[k] == b as i32 {
            return false;
        }
    }
    let na = cells[a].nbonds;
    cells[a].bonds[na] = b as i32;
    cells[a].nbonds += 1;
    let nb = cells[b].nbonds;
    cells[b].bonds[nb] = a as i32;
    cells[b].nbonds += 1;
    true
}

fn remove_all_bonds(cells: &mut [Cell], i: usize) {
    let n = cells[i].nbonds;
    let mut nbrs = [-1i32; MAX_BONDS];
    nbrs[..n].copy_from_slice(&cells[i].bonds[..n]);
    cells[i].nbonds = 0;
    for &jb in &nbrs[..n] {
        if jb < 0 { continue; }
        let j = jb as usize;
        let nj = cells[j].nbonds;
        for k in 0..nj {
            if cells[j].bonds[k] == i as i32 {
                cells[j].bonds[k] = cells[j].bonds[nj - 1];
                cells[j].bonds[nj - 1] = -1;
                cells[j].nbonds -= 1;
                break;
            }
        }
    }
}

fn assign_role(c: &Cell) -> u8 {
    // Developmental differentiation from local topology (tip/head vs core vs tail/fin):
    // Head/tip cells (gen_depth <= 1 or nbonds == 1) with high pred_bias become predator mouths (2);
    // Mid/tail cells with cilia_gain > 0.14 become muscle/fin thrusters (1);
    // Core/high-bond cells become autotroph/digestive engines (0).
    if (c.gen_depth <= 1 || c.nbonds <= 1) && c.g.pred_bias > 0.15 {
        2
    } else if c.nbonds <= 2 && c.g.cilia_gain > 0.14 && c.gen_depth >= 1 {
        1
    } else if c.g.auto_bias >= -0.1 {
        0
    } else {
        1
    }
}

fn mutate_genome(g: Genome, rng: &mut Rng) -> Genome {
    let mut m = g;
    let j = |v: f32, s: f32, lo: f32, hi: f32, r: &mut Rng| -> f32 {
        if r.f() < 0.25 { (v + r.sym() * s).clamp(lo, hi) } else { v }
    };
    m.max_bonds = j(m.max_bonds, 0.45, 1.5, 5.5, rng);
    m.body_cap = j(m.body_cap, 2.0, 3.0, 24.0, rng);
    m.triangulate = j(m.triangulate, 0.18, 0.0, 1.0, rng);
    m.branch_ang = j(m.branch_ang, 0.22, -1.2, 1.2, rng);
    m.rest_len = j(m.rest_len, 0.08, 1.05, 1.55, rng);
    m.osc_freq = j(m.osc_freq, 0.04, 0.04, 0.28, rng);
    m.wave_coup = j(m.wave_coup, 0.15, 0.2, 1.2, rng);
    m.muscle_amp = j(m.muscle_amp, 0.06, 0.0, 0.34, rng);
    m.cilia_gain = j(m.cilia_gain, 0.07, 0.0, 0.48, rng);
    m.food_steer = j(m.food_steer, 0.20, 0.0, 1.8, rng);
    m.pred_bias = j(m.pred_bias, 0.22, -1.0, 1.0, rng);
    m.auto_bias = j(m.auto_bias, 0.22, -1.0, 1.0, rng);
    m.hue = (m.hue + rng.sym() * 0.025).rem_euclid(1.0);
    m
}

fn draw_line(rgb: &mut [u8], size: usize, x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 3], alpha: f32) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    if steps > (size as i32) / 4 {
        return; // skip wrapped torus edge lines
    }
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let px = (x0 + dx * t).round() as i32;
        let py = (y0 + dy * t).round() as i32;
        for oy in -1..=1 {
            for ox in -1..=1 {
                let w = if ox == 0 && oy == 0 { alpha } else { alpha * 0.35 };
                let x = (px + ox).rem_euclid(size as i32) as usize;
                let y = (py + oy).rem_euclid(size as i32) as usize;
                let o = (y * size + x) * 3;
                rgb[o] = (rgb[o] as f32 + col[0] * 255.0 * w).min(255.0) as u8;
                rgb[o + 1] = (rgb[o + 1] as f32 + col[1] * 255.0 * w).min(255.0) as u8;
                rgb[o + 2] = (rgb[o + 2] as f32 + col[2] * 255.0 * w).min(255.0) as u8;
            }
        }
    }
}

fn render_frame(cells: &[Cell], food: &[f32], world: f32, out_size: usize, rgb: &mut [u8]) {
    // 1. Calm deep-indigo nutrient background (grazing trails show pitch-black!)
    let fscale = FOOD_RES as f32 / out_size as f32;
    for py in 0..out_size {
        let fy = ((py as f32 * fscale) as usize).min(FOOD_RES - 1);
        for px in 0..out_size {
            let fx = ((px as f32 * fscale) as usize).min(FOOD_RES - 1);
            let nf = food[fy * FOOD_RES + fx].clamp(0.0, 1.0);
            let o = (py * out_size + px) * 3;
            rgb[o] = (nf * 8.0) as u8;
            rgb[o + 1] = (nf * 18.0) as u8;
            rgb[o + 2] = (nf * 28.0) as u8;
        }
    }

    let pscale = out_size as f32 / world;
    // 2. Draw glowing elastic tissue bonds first (illuminated by neural muscle wave s0!)
    for (i, c) in cells.iter().enumerate() {
        if !c.alive { continue; }
        let x0 = c.pos[0] * pscale;
        let y0 = c.pos[1] * pscale;
        let wave = 0.55 + 0.45 * c.state[0].abs().min(1.0);
        let bcol = hsv_rgb(c.g.hue, 0.55, 0.85 * wave);
        for k in 0..c.nbonds {
            let j = c.bonds[k] as usize;
            if j <= i || !cells[j].alive { continue; }
            let d = torus_delta(c.pos, cells[j].pos, world);
            let x1 = x0 + d[0] * pscale;
            let y1 = y0 + d[1] * pscale;
            draw_line(rgb, out_size, x0, y0, x1, y1, bcol, 0.55);
        }
    }

    // 3. Draw differentiated multicellular cells (size & crisp core + membrane glow)
    let rad_px = (0.56 * pscale).clamp(2.2, 7.0);
    let r_i = rad_px.ceil() as i32;
    for c in cells {
        if !c.alive { continue; }
        let cx = c.pos[0] * pscale;
        let cy = c.pos[1] * pscale;
        let ef = (c.energy / 1.4).clamp(0.0, 1.0);
        let pulse = 0.72 + 0.28 * c.state[0].tanh();
        // Color blends lineage hue with anatomical role:
        // role 0 = lush emerald/gold digestive, role 1 = electric cyan/violet fin/muscle, role 2 = vivid crimson/magenta mouth
        let role_col = match c.role {
            0 => [0.20, 0.95, 0.55],
            1 => [0.20, 0.72, 1.00],
            _ => [1.00, 0.18, 0.55],
        };
        let lin_col = hsv_rgb(c.g.hue, 0.80, 1.0);
        let bright = (0.38 + 0.62 * ef) * pulse;
        let col = [
            (0.55 * role_col[0] + 0.45 * lin_col[0]) * bright,
            (0.55 * role_col[1] + 0.45 * lin_col[1]) * bright,
            (0.55 * role_col[2] + 0.45 * lin_col[2]) * bright,
        ];
        let ix = cx.floor() as i32;
        let iy = cy.floor() as i32;
        for dy in -r_i..=r_i {
            let py = (iy + dy).rem_euclid(out_size as i32) as usize;
            let fdy = (iy + dy) as f32 + 0.5 - cy;
            for dx in -r_i..=r_i {
                let px = (ix + dx).rem_euclid(out_size as i32) as usize;
                let fdx = (ix + dx) as f32 + 0.5 - cx;
                let d = (fdx * fdx + fdy * fdy).sqrt() / rad_px;
                if d >= 1.0 { continue; }
                let core = if d < 0.55 { 1.0 } else { (1.0 - (d - 0.55) / 0.45).powf(1.5) };
                let rim = if d > 0.62 && d < 0.92 { 0.35 } else { 0.0 };
                let o = (py * out_size + px) * 3;
                rgb[o] = (rgb[o] as f32 * (1.0 - core * 0.6) + (col[0] * core + rim) * 255.0).min(255.0) as u8;
                rgb[o + 1] = (rgb[o + 1] as f32 * (1.0 - core * 0.6) + (col[1] * core + rim) * 255.0).min(255.0) as u8;
                rgb[o + 2] = (rgb[o + 2] as f32 * (1.0 - core * 0.6) + (col[2] * core + rim) * 255.0).min(255.0) as u8;
            }
        }
    }
}

fn save_png(path: &Path, size: usize, rgb: &[u8]) -> Result<()> {
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), size as u32, size as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    w.write_image_data(rgb)?;
    Ok(())
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let mut n_max: usize = 6500;
    let mut world: f32 = 160.0;
    let mut ticks: u32 = 3600;
    let mut seed: u32 = 19;
    let mut video: Option<String> = None;
    let mut snap: Option<String> = None;
    let mut frames: u32 = 240;
    let mut frame_every: u32 = 3;
    let mut out_size: usize = 1080;

    let mut it = args.peekable();
    while let Some(a) = it.next() {
        let k = a.trim_start_matches('-').replace('-', "_");
        let v = it.next().with_context(|| format!("missing value for {a}"))?;
        match k.as_str() {
            "n" | "particles" => n_max = v.parse()?,
            "world" => world = v.parse()?,
            "ticks" => ticks = v.parse()?,
            "seed" => seed = v.parse()?,
            "video" => video = Some(v),
            "snap" => snap = Some(v),
            "frames" => frames = v.parse()?,
            "frame_every" => frame_every = v.parse::<u32>()?.max(1),
            "size" => out_size = v.parse()?,
            _ => bail!("unknown bonds option --{k}"),
        }
    }

    let mut rng = Rng((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBEEF_CAFE_1234_5678);
    let mut cells = vec![Cell::default(); n_max];
    let mut free_slots: Vec<usize> = (0..n_max).rev().collect();

    // Seed 90 diverse initial clonal proto-organisms (segmented worms, finned swimmers, sessile plant carpets, hunters)
    for k in 0..90usize {
        if let Some(slot) = free_slots.pop() {
            let archetype = k % 4;
            let (max_b, bcap, tri, osc, mus, cil, pred, auto_b, hue) = match archetype {
                // Segmented undulating worm
                0 => (2.1, 14.0, 0.05, 0.16, 0.26, 0.30, 0.25, 0.35, 0.52 + 0.08 * rng.f()),
                // Triangulated solid swimming fish with predator head & muscular fins
                1 => (4.2, 16.0, 0.85, 0.14, 0.22, 0.34, 0.65, 0.10, 0.88 + 0.08 * rng.f()),
                // Calm sessile photosynthetic plant/carpet colony (low cilia, high autotroph!)
                2 => (3.8, 12.0, 0.70, 0.06, 0.05, 0.03, -0.60, 0.85, 0.28 + 0.08 * rng.f()),
                // Fast branching jellyfish / starburst hunter
                _ => (3.2, 13.0, 0.35, 0.20, 0.28, 0.28, 0.45, 0.20, 0.08 + 0.08 * rng.f()),
            };
            let ang = rng.f() * std::f32::consts::TAU;
            let g = Genome {
                max_bonds: max_b + rng.sym() * 0.3,
                body_cap: bcap + rng.sym() * 2.0,
                triangulate: tri,
                branch_ang: rng.sym() * 0.5,
                rest_len: 1.25 + rng.sym() * 0.10,
                osc_freq: osc,
                wave_coup: 0.65,
                muscle_amp: mus,
                cilia_gain: cil,
                food_steer: 0.95 + rng.sym() * 0.3,
                pred_bias: pred,
                auto_bias: auto_b,
                hue: hue.rem_euclid(1.0),
            };
            let mut c = Cell {
                pos: [rng.f() * world, rng.f() * world],
                vel: [0.0, 0.0],
                dir: [ang.cos(), ang.sin()],
                energy: 1.0 + 0.4 * rng.f(),
                state: [rng.sym() * 0.5, rng.sym() * 0.5],
                gen_depth: 0,
                role: 0,
                age: 0,
                alive: true,
                bonds: [-1; MAX_BONDS],
                nbonds: 0,
                g,
            };
            c.role = assign_role(&c);
            cells[slot] = c;
        }
    }

    let mut food = vec![1.0f32; FOOD_RES * FOOD_RES];
    let mut food_next = vec![1.0f32; FOOD_RES * FOOD_RES];
    let cell_sz = 2.6f32;
    let gw = (world / cell_sz).ceil() as usize;
    let mut grid: Vec<Vec<usize>> = vec![Vec::with_capacity(8); gw * gw];
    let mut forces = vec![[0f32; 2]; n_max];
    let mut next_state = vec![[0f32; 2]; n_max];
    let mut de_share = vec![0f32; n_max];
    let mut bite_dmg = vec![0f32; n_max];
    let mut bite_gain = vec![0f32; n_max];
    let mut div_list: Vec<usize> = Vec::with_capacity(256);

    let mut step_one = |tick: u32, cells: &mut [Cell], free_slots: &mut Vec<usize>, food: &mut Vec<f32>, food_next: &mut Vec<f32>, rng: &mut Rng| -> (usize, usize, usize, usize) {
        for b in &mut grid { b.clear(); }
        for (i, c) in cells.iter().enumerate() {
            if !c.alive { continue; }
            let gx = ((c.pos[0] / cell_sz) as usize).min(gw - 1);
            let gy = ((c.pos[1] / cell_sz) as usize).min(gw - 1);
            grid[gy * gw + gx].push(i);
            forces[i] = [0.0, 0.0];
            de_share[i] = 0.0;
            bite_dmg[i] = 0.0;
            bite_gain[i] = 0.0;
        }

        // 1. Gap-junction neural wave propagation + vascular energy sharing + Hookean muscle springs
        let mut total_bonds = 0usize;
        let mut snap_pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..n_max {
            if !cells[i].alive { continue; }
            let ci = cells[i];
            let mut s_nbr = [0.0f32; 2];
            let nb = ci.nbonds;
            total_bonds += nb;

            for k in 0..nb {
                let j = ci.bonds[k] as usize;
                let cj = cells[j];
                s_nbr[0] += cj.state[0];
                s_nbr[1] += cj.state[1];

                // Vascular nutrient transport along bonds (autotrophs & predator mouths feed the whole organism!)
                let diff_e = (cj.energy - ci.energy) * 0.075;
                de_share[i] += diff_e;

                // Elastic muscle spring with neural wave contraction
                let d = torus_delta(ci.pos, cj.pos, world);
                let dist = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-5);
                if dist > ci.g.rest_len * 2.8 && i < j {
                    snap_pairs.push((i, j));
                }
                let phase = 0.5 * (ci.state[0] + cj.state[0]);
                let target_r = ci.g.rest_len * (1.0 + ci.g.muscle_amp * phase.tanh());
                let stretch = dist - target_r;
                let fmag = (stretch * 0.52).clamp(-1.8, 1.8);
                forces[i][0] += (d[0] / dist) * fmag;
                forces[i][1] += (d[1] / dist) * fmag;

                // Gentle bending stiffness for 2-bond spines so worms stay sleek & undulate smoothly
                if nb == 2 && k == 1 {
                    let j0 = ci.bonds[0] as usize;
                    let d0 = torus_delta(ci.pos, cells[j0].pos, world);
                    let l0 = (d0[0] * d0[0] + d0[1] * d0[1]).sqrt().max(1e-5);
                    // Push midpoint toward chord average (smooth spinal elasticity + wave curvature)
                    let mid = [(d0[0] / l0 + d[0] / dist), (d0[1] / l0 + d[1] / dist)];
                    forces[i][0] += mid[0] * 0.08;
                    forces[i][1] += mid[1] * 0.08;
                }
            }

            // Coupled Stuart-Landau neural oscillator (generates smooth traveling waves along bonded bodies!)
            let (s0, s1) = (ci.state[0], ci.state[1]);
            let r2 = s0 * s0 + s1 * s1;
            let w = ci.g.osc_freq;
            let coup = if nb > 0 { ci.g.wave_coup / nb as f32 } else { 0.0 };
            let ns0 = s0 + (0.25 * (1.0 - r2) * s0 - w * s1 + coup * (s_nbr[0] - nb as f32 * s0) * 0.25);
            let ns1 = s1 + (0.25 * (1.0 - r2) * s1 + w * s0 + coup * (s_nbr[1] - nb as f32 * s1) * 0.25);
            next_state[i] = [ns0.clamp(-2.0, 2.0), ns1.clamp(-2.0, 2.0)];
        }
        // Snap overstretched bonds cleanly (prevents long tethers when swimmers tear past plants)
        for (a, b) in snap_pairs {
            let na = cells[a].nbonds;
            for k in 0..na {
                if cells[a].bonds[k] == b as i32 {
                    cells[a].bonds[k] = cells[a].bonds[na - 1];
                    cells[a].bonds[na - 1] = -1;
                    cells[a].nbonds -= 1;
                    break;
                }
            }
            let nb = cells[b].nbonds;
            for k in 0..nb {
                if cells[b].bonds[k] == a as i32 {
                    cells[b].bonds[k] = cells[b].bonds[nb - 1];
                    cells[b].bonds[nb - 1] = -1;
                    cells[b].nbonds -= 1;
                    break;
                }
            }
        }

        // 2. Spatial-hash non-bonded hard-core collision + predator biting on stranger contact
        for i in 0..n_max {
            if !cells[i].alive { continue; }
            let ci = cells[i];
            let gx = ((ci.pos[0] / cell_sz) as isize).clamp(0, gw as isize - 1);
            let gy = ((ci.pos[1] / cell_sz) as isize).clamp(0, gw as isize - 1);
            for dy in -1..=1 {
                let ny = (gy + dy).rem_euclid(gw as isize) as usize;
                for dx in -1..=1 {
                    let nx = (gx + dx).rem_euclid(gw as isize) as usize;
                    for &j in &grid[ny * gw + nx] {
                        if j <= i { continue; }
                        let cj = cells[j];
                        let d = torus_delta(ci.pos, cj.pos, world);
                        let d2 = d[0] * d[0] + d[1] * d[1];
                        if d2 >= 2.25 || d2 < 1e-8 { continue; }
                        let dist = d2.sqrt();
                        let dir = [d[0] / dist, d[1] / dist];
                        // Check if bonded
                        let mut bonded = false;
                        for k in 0..ci.nbonds {
                            if ci.bonds[k] == j as i32 { bonded = true; break; }
                        }
                        if !bonded && dist < 1.25 {
                            let rep = (1.25 - dist) * 0.95;
                            forces[i][0] -= dir[0] * rep;
                            forces[i][1] -= dir[1] * rep;
                            forces[j][0] += dir[0] * rep;
                            forces[j][1] += dir[1] * rep;
                        }
                        // Predator mouth biting strangers (non-bonded & distinct hue)
                        if !bonded && dist < 1.45 {
                            let hdiff = (ci.g.hue - cj.g.hue).abs();
                            let hdist = hdiff.min(1.0 - hdiff);
                            if hdist > 0.08 {
                                if ci.role == 2 && cj.energy > 0.05 {
                                    let bite = (cj.energy * 0.25).min(0.14);
                                    bite_dmg[j] += bite;
                                    bite_gain[i] += bite * 0.85;
                                }
                                if cj.role == 2 && ci.energy > 0.05 {
                                    let bite = (ci.energy * 0.25).min(0.14);
                                    bite_dmg[i] += bite;
                                    bite_gain[j] += bite * 0.85;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Chemotaxis, ciliary swimming thrust, overdamped integration, eating & death
        let mut alive_cnt = 0usize;
        let mut died_cnt = 0usize;
        div_list.clear();
        let fscale = FOOD_RES as f32 / world;

        for i in 0..n_max {
            if !cells[i].alive { continue; }
            cells[i].state = next_state[i];
            let fx_i = ((cells[i].pos[0] * fscale) as isize).rem_euclid(FOOD_RES as isize);
            let fy_i = ((cells[i].pos[1] * fscale) as isize).rem_euclid(FOOD_RES as isize);
            let fl = food[(fy_i as usize) * FOOD_RES + (fx_i - 1).rem_euclid(FOOD_RES as isize) as usize];
            let fr = food[(fy_i as usize) * FOOD_RES + (fx_i + 1).rem_euclid(FOOD_RES as isize) as usize];
            let ft = food[(fy_i - 1).rem_euclid(FOOD_RES as isize) as usize * FOOD_RES + fx_i as usize];
            let fb = food[(fy_i + 1).rem_euclid(FOOD_RES as isize) as usize * FOOD_RES + fx_i as usize];
            let grad_f = [fr - fl, fb - ft];

            // Steer body heading smoothly toward nutrient gradient + gentle neural turning
            let mut dx = cells[i].dir[0] + grad_f[0] * cells[i].g.food_steer * 0.45 - cells[i].dir[1] * cells[i].state[1] * 0.04;
            let mut dy = cells[i].dir[1] + grad_f[1] * cells[i].g.food_steer * 0.45 + cells[i].dir[0] * cells[i].state[1] * 0.04;
            // Align softly with bonded neighbors so the whole creature swims as ONE unified organism!
            for k in 0..cells[i].nbonds {
                let j = cells[i].bonds[k] as usize;
                dx += cells[j].dir[0] * 0.14;
                dy += cells[j].dir[1] * 0.14;
            }
            let dl = (dx * dx + dy * dy).sqrt().max(1e-5);
            cells[i].dir = [dx / dl, dy / dl];

            // Ciliary/muscular thrust (muscle/fin role gets 1.8x propulsion, sessile plants barely move!)
            let role_thrust = match cells[i].role { 1 => 1.8, 2 => 1.1, _ => 0.35 };
            let thrust = cells[i].g.cilia_gain * role_thrust * (0.65 + 0.35 * cells[i].state[0].tanh());
            forces[i][0] += cells[i].dir[0] * thrust;
            forces[i][1] += cells[i].dir[1] * thrust;

            // Overdamped viscous swimming
            let drag = if cells[i].role == 0 && cells[i].g.cilia_gain < 0.08 { 0.72 } else { 0.48 };
            let mut vx = cells[i].vel[0] * (1.0 - drag) + forces[i][0] * 0.22;
            let mut vy = cells[i].vel[1] * (1.0 - drag) + forces[i][1] * 0.22;
            let spd = (vx * vx + vy * vy).sqrt();
            if spd > 0.65 { vx *= 0.65 / spd; vy *= 0.65 / spd; }
            cells[i].vel = [vx, vy];
            cells[i].pos[0] = (cells[i].pos[0] + vx).rem_euclid(world);
            cells[i].pos[1] = (cells[i].pos[1] + vy).rem_euclid(world);

            // Eat local ambient nutrients (autotroph/digestive cells harvest 2.3x efficiently!)
            let fid = (fy_i as usize) * FOOD_RES + (fx_i as usize);
            let f_here = food[fid];
            let eat_eff = match cells[i].role { 0 => 0.028, 1 => 0.011, _ => 0.008 };
            let eat = (f_here * 0.35).min(eat_eff * f_here);
            food[fid] = (food[fid] - eat).max(0.0);

            let cost = 0.0048 + 0.012 * thrust * thrust;
            cells[i].energy = (cells[i].energy + eat + de_share[i] + bite_gain[i] - bite_dmg[i] - cost).min(2.4);
            cells[i].age += 1;

            if cells[i].energy <= 0.0 || cells[i].age > 5500 {
                cells[i].alive = false;
                cells[i].energy = 0.0;
                remove_all_bonds(cells, i);
                free_slots.push(i);
                died_cnt += 1;
            } else {
                alive_cnt += 1;
                if cells[i].energy > 1.55 {
                    div_list.push(i);
                }
            }
        }

        // 4. Clonal division: grow physically bonded body up to body_cap/max_bonds, then bud free embryos!
        let mut born_cnt = 0usize;
        for &pi in &div_list {
            if !cells[pi].alive || cells[pi].energy < 1.55 { continue; }
            let Some(ci) = free_slots.pop() else { break; };
            let p = cells[pi];
            let stay_bonded = (p.nbonds as f32) < p.g.max_bonds
                && (p.gen_depth as f32) < p.g.body_cap
                && p.nbonds < MAX_BONDS;

            // Place daughter cleanly away from existing bonds (extends worm spine or grows body shell!)
            let mut avg = [0.0f32; 2];
            for k in 0..p.nbonds {
                let d = torus_delta(p.pos, cells[p.bonds[k] as usize].pos, world);
                avg[0] += d[0];
                avg[1] += d[1];
            }
            let base_ang = if p.nbonds > 0 && (avg[0] * avg[0] + avg[1] * avg[1]) > 1e-4 {
                (-avg[1]).atan2(-avg[0]) + p.g.branch_ang
            } else {
                p.dir[1].atan2(p.dir[0]) + std::f32::consts::PI + rng.sym() * 0.4
            };
            let spawn_r = if stay_bonded { p.g.rest_len * 0.92 } else { 1.65 };
            let cpos = [
                (p.pos[0] + base_ang.cos() * spawn_r).rem_euclid(world),
                (p.pos[1] + base_ang.sin() * spawn_r).rem_euclid(world),
            ];

            cells[pi].energy *= 0.48;
            let cg = if stay_bonded { p.g } else { mutate_genome(p.g, rng) };
            let mut child = Cell {
                pos: cpos,
                vel: p.vel,
                dir: p.dir,
                energy: cells[pi].energy,
                state: [p.state[0] * 0.8, p.state[1] * 0.8],
                gen_depth: if stay_bonded { p.gen_depth.saturating_add(1) } else { 0 },
                role: 0,
                age: 0,
                alive: true,
                bonds: [-1; MAX_BONDS],
                nbonds: 0,
                g: cg,
            };
            cells[ci] = child;
            if stay_bonded {
                add_bond(cells, pi, ci);
                // Optional triangulation: cross-link daughter to closest neighbor of parent -> solid rigid fish body!
                if rng.f() < p.g.triangulate {
                    let mut best = None;
                    let mut best_d = (p.g.rest_len * 1.65).powi(2);
                    for k in 0..cells[pi].nbonds {
                        let nb = cells[pi].bonds[k] as usize;
                        if nb == ci { continue; }
                        let d = torus_delta(cpos, cells[nb].pos, world);
                        let d2 = d[0] * d[0] + d[1] * d[1];
                        if d2 < best_d && (cells[nb].nbonds as f32) < cells[nb].g.max_bonds + 1.0 {
                            best_d = d2;
                            best = Some(nb);
                        }
                    }
                    if let Some(nb) = best {
                        add_bond(cells, ci, nb);
                    }
                }
            }
            cells[ci].role = assign_role(&cells[ci]);
            cells[pi].role = assign_role(&cells[pi]);
            born_cnt += 1;
        }

        // 5. Ambient food diffusion & slow regrowth
        for y in 0..FOOD_RES {
            let ym = (y + FOOD_RES - 1) % FOOD_RES;
            let yp = (y + 1) % FOOD_RES;
            for x in 0..FOOD_RES {
                let xm = (x + FOOD_RES - 1) % FOOD_RES;
                let xp = (x + 1) % FOOD_RES;
                let c = food[y * FOOD_RES + x];
                let lap = food[y * FOOD_RES + xm] + food[y * FOOD_RES + xp] + food[ym * FOOD_RES + x] + food[yp * FOOD_RES + x] - 4.0 * c;
                food_next[y * FOOD_RES + x] = (c + 0.06 * lap + 0.0038 * (1.0 - c)).clamp(0.0, 1.0);
            }
        }
        std::mem::swap(food, food_next);

        let _ = tick;
        (alive_cnt, born_cnt, died_cnt, total_bonds / 2)
    };

    let t0 = Instant::now();
    println!("bonds: n_max={n_max} world={world} ticks={ticks}");
    let report = (ticks / 4).max(1);
    for t in 0..ticks {
        let (alive, born, died, nb) = step_one(t, &mut cells, &mut free_slots, &mut food, &mut food_next, &mut rng);
        if (t + 1) % report == 0 || t + 1 == ticks {
            let mut roles = [0usize; 3];
            let mut spd_s = 0f64;
            for c in &cells {
                if c.alive {
                    roles[c.role as usize] += 1;
                    spd_s += ((c.vel[0] * c.vel[0] + c.vel[1] * c.vel[1]).sqrt()) as f64;
                }
            }
            let rate = (t + 1) as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "tick {:5}  pop {:5}  bonds {:5} (avg {:.2})  born {:3}  died {:3}  roles A/M/P {}/{}/{}  spd {:.3}  {:.0} t/s",
                t + 1, alive, nb, 2.0 * nb as f64 / alive.max(1) as f64,
                born, died, roles[0], roles[1], roles[2],
                spd_s / alive.max(1) as f64, rate
            );
        }
    }

    let mut rgb = vec![0u8; out_size * out_size * 3];
    if let Some(sp) = &snap {
        render_frame(&cells, &food, world, out_size, &mut rgb);
        save_png(Path::new(sp), out_size, &rgb)?;
        println!("saved {sp}");
    }

    if let Some(vp) = &video {
        let mut child = Command::new(find_ffmpeg())
            .args([
                "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", &format!("{out_size}x{out_size}"),
                "-framerate", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
                vp,
            ])
            .stdin(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .context("failed to spawn ffmpeg")?;
        let mut stdin = child.stdin.take().unwrap();
        let mut tick_cur = ticks;
        for _ in 0..frames {
            for _ in 0..frame_every {
                step_one(tick_cur, &mut cells, &mut free_slots, &mut food, &mut food_next, &mut rng);
                tick_cur += 1;
            }
            render_frame(&cells, &food, world, out_size, &mut rgb);
            stdin.write_all(&rgb)?;
        }
        drop(stdin);
        let st = child.wait()?;
        if !st.success() { bail!("ffmpeg exited with {st}"); }
        println!("wrote {vp} ({frames} frames, every {frame_every} ticks)");
    }

    Ok(())
}
