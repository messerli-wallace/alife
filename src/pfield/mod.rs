//! Pure Particle-Over-Field Physics & Chemistry Engine (`alife pfield`).
//!
//! ZERO direct particle-particle forces, ZERO spatial hash, ZERO spring bonds.
//! Particles interact EXCLUSIVELY via a 16-channel toroidal reaction-diffusion PDE field.
//!
//! Modes:
//!   --random 0 (default): Seeded chemistry verification (fishes + multi-layer cells + calm carpet)
//!   --random 1:           100% de-novo evolution from random genomes (zero hardcoded species or carpet!)
//!   --rnn 1:              Per-particle 8-unit recurrent neural network modulating emissions & signed forces
//!   --spawn-n K:          Random newcomer rain per tick into empty slots (default 48 in random mode, 0 in seeded)

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const F: usize = 16;
const M_CH: usize = 14;
const GEN_W: usize = 48;
const RNN_H: usize = 12;
const RNN_W: usize = 737;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_max: u32,
    res: u32,
    tick: u32,
    seed: u32,
    dt: f32,
    drag: f32,
    food_grow: f32,
    food_eat: f32,
    upkeep: f32,
    div_e: f32,
    mut_s: f32,
    rho_0: f32,
    mode_flags: u32,
    spawn_n: u32,
    brain_cost: f32,
    _pad1: u32,
    diff: [[f32; 4]; 4],
    decay: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Particle {
    pos: [f32; 2],
    vel: [f32; 2],
    energy: f32,
    hue: f32,
    alive: u32,
    age: u32,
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

fn chem_hue_host(g: &[f32]) -> f32 {
    let (mut px, mut py) = (0f32, 0f32);
    for m in 0..M_CH {
        let ang = m as f32 * 2.3999632 + 0.5;
        let sig_m = 2.2 * g[m] + 0.45 * g[14 + m];
        px += ang.cos() * sig_m;
        py += ang.sin() * sig_m;
    }
    (py.atan2(px) / std::f32::consts::TAU).rem_euclid(1.0)
}

fn render_frame(pts: &[Particle], gens: &[f32], res: usize, out_size: usize, random_mode: bool, rgb: &mut [u8]) {
    rgb.fill(0);
    let pscale = out_size as f32 / res as f32;
    for (idx, pt) in pts.iter().enumerate() {
        if pt.alive == 0 {
            continue;
        }
        let g = &gens[idx * GEN_W..(idx + 1) * GEN_W];
        let is_carpet = !random_mode && g[47] > 0.5;
        let mob = g[45];
        let cx = pt.pos[0] * pscale;
        let cy = pt.pos[1] * pscale;
        let ef = (pt.energy / 1.15).clamp(0.0, 1.0);

        let (rad_px, col, al_mul) = if is_carpet {
            let v = 0.16 + 0.14 * ef;
            (1.45f32, hsv_rgb(pt.hue, 0.68, v), 0.70f32)
        } else if random_mode {
            // Vivid clonal organisms: low-energy / slow mats velvety dim, well-fed active bodies blazing!
            let active_f = ((mob - 0.12) / 0.85).clamp(0.0, 1.0);
            let r = 1.65 + 0.85 * active_f;
            let v = (0.24 + 0.28 * active_f + 0.48 * ef).min(1.0);
            let s = 0.82 + 0.12 * active_f - 0.12 * ef * ef;
            (r, hsv_rgb(pt.hue, s.clamp(0.35, 0.96), v), 0.88f32)
        } else {
            let v = 0.40 + 0.60 * ef;
            (2.45f32, hsv_rgb(pt.hue, 0.88 - 0.18 * ef * ef, v), 0.90f32)
        };
        let r_i = rad_px.ceil() as i32;
        let ix = cx.floor() as i32;
        let iy = cy.floor() as i32;
        for dy in -r_i..=r_i {
            let py = (iy + dy).rem_euclid(out_size as i32) as usize;
            let fdy = (iy + dy) as f32 + 0.5 - cy;
            for dx in -r_i..=r_i {
                let px = (ix + dx).rem_euclid(out_size as i32) as usize;
                let fdx = (ix + dx) as f32 + 0.5 - cx;
                let d = (fdx * fdx + fdy * fdy).sqrt() / rad_px;
                if d >= 1.0 {
                    continue;
                }
                let a = (1.0 - d * d).powf(1.3);
                let al = a * al_mul;
                let o = (py * out_size + px) * 3;
                rgb[o] = (rgb[o] as f32 * (1.0 - al) + col[0] * 255.0 * al).min(255.0) as u8;
                rgb[o + 1] = (rgb[o + 1] as f32 * (1.0 - al) + col[1] * 255.0 * al).min(255.0) as u8;
                rgb[o + 2] = (rgb[o + 2] as f32 * (1.0 - al) + col[2] * 255.0 * al).min(255.0) as u8;
            }
        }
    }
}

fn save_png(path: &Path, size: usize, rgb: &[u8]) -> Result<()> {
    if let Some(par) = path.parent() {
        std::fs::create_dir_all(par)?;
    }
    let f = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), size as u32, size as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    w.write_image_data(rgb)?;
    Ok(())
}

pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    let mut n_max: u32 = 48000;
    let mut res: u32 = 384;
    let mut ticks: u32 = 4000;
    let mut seed: u32 = 23;
    let mut random_mode = false;
    let mut use_rnn = false;
    let mut pred_mode = false;
    let mut spawn_n: Option<u32> = None;
    let mut food_grow: Option<f32> = None;
    let mut upkeep: f32 = 0.0060;
    let mut brain_cost: f32 = 0.00018;
    let mut mut_s: Option<f32> = None;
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
            "res" => res = v.parse()?,
            "ticks" => ticks = v.parse()?,
            "seed" => seed = v.parse()?,
            "random" => random_mode = v.parse::<u32>()? != 0,
            "rnn" => use_rnn = v.parse::<u32>()? != 0,
            "pred" => pred_mode = v.parse::<u32>()? != 0,
            "spawn_n" => spawn_n = Some(v.parse()?),
            "food_grow" => food_grow = Some(v.parse()?),
            "upkeep" => upkeep = v.parse()?,
            "brain_cost" => brain_cost = v.parse()?,
            "mut_s" | "mut_scale" => mut_s = Some(v.parse()?),
            "video" => video = Some(v),
            "snap" => snap = Some(v),
            "frames" => frames = v.parse()?,
            "frame_every" => frame_every = v.parse::<u32>()?.max(1),
            "size" => out_size = v.parse()?,
            _ => bail!("unknown pfield option --{k}"),
        }
    }

    let spawn_n = spawn_n.unwrap_or(if random_mode { 48 } else { 0 });
    let food_grow = food_grow.unwrap_or(if random_mode { 0.00075 } else { 0.0012 });
    let mut_s = mut_s.unwrap_or(if random_mode { 0.14 } else { 0.03 });
    let mode_flags = (u32::from(random_mode)) | (u32::from(use_rnn) << 1) | (u32::from(pred_mode) << 2);

    let gpu = Gpu::new(Backend::Auto)?;
    let mut rng = Rng((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95);

    // Multi-scale PDE channel parameters (4 substeps per tick -> total effective D = 4*diff):
    // ch 0:     food / ambient sunlight (D=0.08, decay=0.001)
    // ch 1:     short-range crowding pressure (L ~ 1.6 sq: D=0.16, decay=0.22)
    // ch 2..7:  6 crisp solid-tissue morphogen channels (L ~ 2.2 sq: D=0.14, decay=0.12)
    // ch 8..13: 6 medium-long chase/flee/shell channels (L ~ 4.8 sq: D=0.20, decay=0.038)
    // ch 14:    long-range Turing size-limiter / inter-fish spacing channel (L ~ 7.5 sq: D=0.22, decay=0.015)
    // ch 15:    universal exclusion / medium signal channel (L ~ 4.2 sq: D=0.21, decay=0.048)
    let mut diff_arr = [0f32; F];
    let mut decay_arr = [0f32; F];
    diff_arr[0] = 0.08; decay_arr[0] = 0.001;
    diff_arr[1] = 0.16; decay_arr[1] = 0.22;
    for c in 2..8 { diff_arr[c] = 0.14; decay_arr[c] = 0.12; }
    for c in 8..14 { diff_arr[c] = 0.20; decay_arr[c] = 0.038; }
    diff_arr[14] = 0.22; decay_arr[14] = 0.015;
    diff_arr[15] = if pred_mode { 0.14 } else { 0.21 };
    decay_arr[15] = if pred_mode { 0.085 } else { 0.048 };

    let mut diff = [[0f32; 4]; 4];
    let mut decay = [[0f32; 4]; 4];
    for c in 0..F {
        diff[c / 4][c % 4] = diff_arr[c];
        decay[c / 4][c % 4] = decay_arr[c];
    }

    let mut pts_init = vec![Particle::default(); n_max as usize];
    let mut gen_init = vec![0f32; n_max as usize * GEN_W];

    if random_mode {
        // 100% DE-NOVO RANDOM INITIALIZATION: zero hardcoded species, zero carpet class!
        let n_init = ((n_max as usize * 7) / 10).min(n_max as usize);
        for i in 0..n_init {
            let mut g = [0f32; GEN_W];
            for m in 0..M_CH {
                g[m] = if rng.f() < 0.22 { 0.15 + 0.50 * rng.f() } else { 0.0 };
                g[14 + m] = if rng.f() < 0.45 { (rng.f() * 2.0 - 1.0) * 2.2 } else { 0.0 };
                g[28 + m] = if g[14 + m] > 0.1 && rng.f() < 0.50 { 0.45 + 2.6 * rng.f() } else { 0.0 };
            }
            g[42] = 0.30 + 0.80 * rng.f();
            g[43] = 0.05 + 1.15 * rng.f();
            g[44] = 0.80 + 1.50 * rng.f();
            g[45] = 0.06 + 1.35 * rng.f();
            let hue = chem_hue_host(&g);
            g[46] = hue;
            // Start across full evolvable NN-width range [0..RNN_H] so varied brain sizes emerge naturally!
            g[47] = if use_rnn { (rng.f() * (RNN_H as f32 + 1.0)).floor() } else { 0.0 };
            pts_init[i] = Particle {
                pos: [rng.f() * res as f32, rng.f() * res as f32],
                vel: [0.0, 0.0],
                energy: 0.55 + 0.45 * rng.f(),
                hue,
                alive: 1,
                age: rng.next() % 1500,
            };
            gen_init[i * GEN_W..(i + 1) * GEN_W].copy_from_slice(&g);
        }
    } else {
        // Seeded verification mode (3 concrete archetypes + calm carpet)
        let n_sp = 6usize;
        let mut sp_gen = vec![[0f32; GEN_W]; n_sp];
        let sp_hues = [0.51f32, 0.89, 0.12, 0.74, 0.34, 0.01];
        for pair in 0..3 {
            let head = pair * 2;
            let tail = pair * 2 + 1;
            if pair < 2 {
                let mut gh = [0f32; GEN_W];
                gh[head] = 0.44;
                gh[6 + head] = 0.42;
                gh[12] = 0.12;
                gh[13] = 0.75;
                gh[14 + head] = 2.40;
                gh[28 + head] = 2.60;
                gh[14 + 12] = -0.85;
                gh[14 + 6 + tail] = -1.55;
                gh[14 + tail] = -0.60;
                for op in 0..3 {
                    if op != pair {
                        gh[14 + 6 + op * 2] = -0.95;
                        gh[14 + 6 + op * 2 + 1] = -0.95;
                    }
                }
                gh[42] = 0.90;
                gh[43] = 0.95;
                gh[44] = 1.60;
                gh[45] = 1.45;
                gh[46] = sp_hues[head];
                sp_gen[head] = gh;

                let mut gt = [0f32; GEN_W];
                gt[tail] = 0.44;
                gt[6 + tail] = 0.48;
                gt[12] = 0.12;
                gt[13] = 0.75;
                gt[14 + tail] = 2.30;
                gt[28 + tail] = 2.40;
                gt[14 + 12] = -0.85;
                gt[14 + head] = 1.85;
                gt[14 + 6 + head] = 1.75;
                for op in 0..3 {
                    if op != pair {
                        gt[14 + 6 + op * 2] = -0.95;
                        gt[14 + 6 + op * 2 + 1] = -0.95;
                    }
                }
                gt[42] = 0.90;
                gt[43] = 0.30;
                gt[44] = 1.60;
                gt[45] = 1.50;
                gt[46] = sp_hues[tail];
                sp_gen[tail] = gt;
            } else {
                let mut gn = [0f32; GEN_W];
                gn[head] = 0.44;
                gn[6 + head] = 0.55;
                gn[12] = 0.12;
                gn[13] = 0.80;
                gn[14 + head] = 2.40;
                gn[28 + head] = 2.65;
                gn[14 + 12] = -0.85;
                gn[14 + tail] = -0.45;
                for op in 0..2 {
                    gn[14 + 6 + op * 2] = -0.90;
                    gn[14 + 6 + op * 2 + 1] = -0.90;
                }
                gn[42] = 0.90;
                gn[43] = 0.45;
                gn[44] = 1.70;
                gn[45] = 0.65;
                gn[46] = sp_hues[head];
                sp_gen[head] = gn;

                let mut gm = [0f32; GEN_W];
                gm[tail] = 0.36;
                gm[6 + tail] = 0.35;
                gm[12] = 0.08;
                gm[13] = 0.70;
                gm[14 + 6 + head] = 2.40;
                gm[28 + 6 + head] = 1.35;
                gm[14 + tail] = 1.20;
                gm[28 + tail] = 1.45;
                gm[14 + 12] = -0.60;
                for op in 0..2 {
                    gm[14 + 6 + op * 2] = -0.85;
                    gm[14 + 6 + op * 2 + 1] = -0.85;
                }
                gm[42] = 0.45;
                gm[43] = 0.25;
                gm[44] = 1.65;
                gm[45] = 0.85;
                gm[46] = sp_hues[tail];
                sp_gen[tail] = gm;
            }
        }

        let mut carpet_gen = [0f32; GEN_W];
        carpet_gen[14 + 13] = -2.40;
        carpet_gen[42] = 0.5;
        carpet_gen[43] = 0.04;
        carpet_gen[44] = 1.50;
        carpet_gen[45] = 0.16;
        carpet_gen[46] = 0.83;
        carpet_gen[47] = 1.0;

        let n_carpet = 22000usize.min((n_max as usize * 5) / 10);
        for i in 0..n_carpet {
            pts_init[i] = Particle {
                pos: [rng.f() * res as f32, rng.f() * res as f32],
                vel: [0.0, 0.0],
                energy: 0.50 + 0.30 * rng.f(),
                hue: (carpet_gen[46] + (rng.f() - 0.5) * 0.05).rem_euclid(1.0),
                alive: 1,
                age: rng.next() % 4000,
            };
            gen_init[i * GEN_W..(i + 1) * GEN_W].copy_from_slice(&carpet_gen);
        }

        let n_active = 10000usize.min(n_max as usize - n_carpet);
        let n_cl = 30usize;
        let mut cpos = Vec::with_capacity(n_cl);
        for _ in 0..n_cl {
            cpos.push([rng.f() * res as f32, rng.f() * res as f32]);
        }
        for k in 0..n_active {
            let i = n_carpet + k;
            let cl = k % n_cl;
            let pair = cl % 3;
            let is_second = (k / n_cl) % 2 == 1;
            let s = pair * 2 + usize::from(is_second);
            let ang = rng.f() * std::f32::consts::TAU;
            let (dx, dy) = if pair < 2 {
                let head_ang = (cl as f32) * 2.39996;
                let shift = if !is_second { 3.5 } else { -3.5 };
                let rad = rng.f().sqrt() * 5.0;
                (shift * head_ang.cos() + rad * ang.cos(), shift * head_ang.sin() + rad * ang.sin())
            } else if !is_second {
                let rad = rng.f().sqrt() * 4.5;
                (rad * ang.cos(), rad * ang.sin())
            } else {
                let rad = 7.5 + (rng.f() - 0.5) * 2.0;
                (rad * ang.cos(), rad * ang.sin())
            };
            pts_init[i] = Particle {
                pos: [
                    (cpos[cl][0] + dx).rem_euclid(res as f32),
                    (cpos[cl][1] + dy).rem_euclid(res as f32),
                ],
                vel: [0.0, 0.0],
                energy: 0.70 + 0.35 * rng.f(),
                hue: sp_hues[s],
                alive: 1,
                age: rng.next() % 1800,
            };
            gen_init[i * GEN_W..(i + 1) * GEN_W].copy_from_slice(&sp_gen[s]);
        }
    }

    let rnn_w_init: Vec<f32> = if use_rnn {
        (0..(n_max as usize * RNN_W)).map(|_| (rng.f() * 2.0 - 1.0) * 0.45).collect()
    } else {
        vec![0f32; 4]
    };
    let rnn_h_len = if use_rnn { n_max as usize * RNN_H } else { 4 };

    let cells = (res * res) as usize;
    let mut field_init = vec![0f32; cells * F];
    for id in 0..cells {
        field_init[id * F] = 1.0;
    }

    let device = &gpu.device;
    let queue = &gpu.queue;
    let pt_a = storage_init(device, queue, "pf_pt_a", bytemuck::cast_slice(&pts_init), 0);
    let pt_b = storage_init(device, queue, "pf_pt_b", bytemuck::cast_slice(&pts_init), 0);
    let gen_buf = storage_init(device, queue, "pf_gen", bytemuck::cast_slice(&gen_init), 0);
    let f_a = storage_init(device, queue, "pf_f_a", bytemuck::cast_slice(&field_init), 0);
    let f_b = storage_init(device, queue, "pf_f_b", &[], (cells * F * 4) as u64);
    let delta_buf = storage_init(device, queue, "pf_delta", &[], (cells * F * 4) as u64);
    let stats_buf = storage_init(device, queue, "pf_stats", &[], 16);
    let rnn_w_buf = storage_init(device, queue, "pf_rnn_w", bytemuck::cast_slice(&rnn_w_init), 0);
    let rnn_h_buf = storage_init(device, queue, "pf_rnn_h", &[], (rnn_h_len * 4) as u64);
    let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pf_params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_pt = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pf_rb_pt"),
        size: (n_max as usize * std::mem::size_of::<Particle>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_gen = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pf_rb_gen"),
        size: (n_max as usize * GEN_W * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_stats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pf_rb_stats"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_rnnh = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pf_rb_rnnh"),
        size: (rnn_h_len * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let vis = wgpu::ShaderStages::COMPUTE;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pf_bgl"),
        entries: &[
            uniform_entry(0, vis),
            storage_entry(1, false, vis),
            storage_entry(2, false, vis),
            storage_entry(3, false, vis),
            storage_entry(4, true, vis),
            storage_entry(5, false, vis),
            storage_entry(6, false, vis),
            storage_entry(7, false, vis),
            storage_entry(8, false, vis),
            storage_entry(9, false, vis),
        ],
    });
    let mk_bg = |pa: &wgpu::Buffer, pb: &wgpu::Buffer, fa: &wgpu::Buffer, fb: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pf_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pa.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gen_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: fa.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: fb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: delta_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: stats_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: rnn_w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: rnn_h_buf.as_entire_binding() },
            ],
        })
    };
    let bg_00 = mk_bg(&pt_a, &pt_b, &f_a, &f_b);
    let bg_01 = mk_bg(&pt_a, &pt_b, &f_b, &f_a);
    let bg_10 = mk_bg(&pt_b, &pt_a, &f_a, &f_b);
    let bg_11 = mk_bg(&pt_b, &pt_a, &f_b, &f_a);

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pf_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = gpu.shader("pfield", include_str!("pfield.wgsl"));
    let mk_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let p_step = mk_pipe("pass_step");
    let p_div = mk_pipe("pass_divide");
    let p_spawn = mk_pipe("pass_spawn");
    let p_fupd = mk_pipe("pass_field_update");
    let p_fdiff = mk_pipe("pass_field_diffuse");

    let wg_p = (n_max + 127) / 128;
    let wg_f = (res + 15) / 16;
    let wg_sp = (spawn_n + 63) / 64;
    let mut p_ping = false;
    let mut f_ping = false;

    let get_bg = |pp: bool, fp: bool| match (pp, fp) {
        (false, false) => &bg_00,
        (false, true) => &bg_01,
        (true, false) => &bg_10,
        (true, true) => &bg_11,
    };

    let step_one = |tick: u32, p_ping: &mut bool, f_ping: &mut bool| {
        let par = Params {
            n_max,
            res,
            tick,
            seed,
            dt: if pred_mode { 0.38 } else { 0.30 },
            drag: 0.64,
            food_grow,
            food_eat: 0.065,
            upkeep,
            div_e: 1.25,
            mut_s,
            rho_0: 0.75,
            mode_flags,
            spawn_n,
            brain_cost,
            _pad1: 0,
            diff,
            decay,
        };
        queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&par));
        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&delta_buf, 0, None);
        enc.clear_buffer(&stats_buf, 0, Some(12));
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, get_bg(*p_ping, *f_ping), &[]);
            pass.set_pipeline(&p_step);
            pass.dispatch_workgroups(wg_p, 1, 1);
            pass.set_pipeline(&p_div);
            pass.dispatch_workgroups(wg_p, 1, 1);
            if spawn_n > 0 {
                pass.set_pipeline(&p_spawn);
                pass.dispatch_workgroups(wg_sp, 1, 1);
            }
            pass.set_pipeline(&p_fupd);
            pass.dispatch_workgroups(wg_f, wg_f, 1);
        }
        *p_ping = !*p_ping;
        *f_ping = !*f_ping;
        for _ in 0..3 {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, get_bg(*p_ping, *f_ping), &[]);
            pass.set_pipeline(&p_fdiff);
            pass.dispatch_workgroups(wg_f, wg_f, 1);
            *f_ping = !*f_ping;
        }
        queue.submit(Some(enc.finish()));
    };

    let read_state = |p_ping: bool, dst_p: &mut [Particle], dst_g: &mut [f32], dst_s: &mut [u32; 4], dst_h: &mut [f32]| -> Result<()> {
        let ps = if !p_ping { &pt_a } else { &pt_b };
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(ps, 0, &rb_pt, 0, (n_max as usize * std::mem::size_of::<Particle>()) as u64);
        enc.copy_buffer_to_buffer(&gen_buf, 0, &rb_gen, 0, (n_max as usize * GEN_W * 4) as u64);
        enc.copy_buffer_to_buffer(&stats_buf, 0, &rb_stats, 0, 16);
        if use_rnn {
            enc.copy_buffer_to_buffer(&rnn_h_buf, 0, &rb_rnnh, 0, (rnn_h_len * 4) as u64);
        }
        queue.submit(Some(enc.finish()));
        let sp = rb_pt.slice(..);
        let sg = rb_gen.slice(..);
        let ss = rb_stats.slice(..);
        let sh = rb_rnnh.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        let tx2 = tx.clone();
        let tx3 = tx.clone();
        let tx4 = tx.clone();
        sp.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        sg.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        ss.map_async(wgpu::MapMode::Read, move |r| { let _ = tx3.send(r); });
        if use_rnn {
            sh.map_async(wgpu::MapMode::Read, move |r| { let _ = tx4.send(r); });
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??; rx.recv()??; rx.recv()??;
        if use_rnn { rx.recv()??; }
        dst_p.copy_from_slice(bytemuck::cast_slice(&sp.get_mapped_range()?));
        dst_g.copy_from_slice(bytemuck::cast_slice(&sg.get_mapped_range()?));
        dst_s.copy_from_slice(bytemuck::cast_slice(&ss.get_mapped_range()?));
        if use_rnn {
            dst_h.copy_from_slice(bytemuck::cast_slice(&sh.get_mapped_range()?));
            rb_rnnh.unmap();
        }
        rb_pt.unmap(); rb_gen.unmap(); rb_stats.unmap();
        Ok(())
    };

    let mut host_p = vec![Particle::default(); n_max as usize];
    let mut host_g = vec![0f32; n_max as usize * GEN_W];
    let mut host_s = [0u32; 4];
    let mut host_h = vec![0f32; rnn_h_len];
    let mut rgb = vec![0u8; out_size * out_size * 3];

    let t0 = Instant::now();
    println!(
        "pfield (pure particle-over-field): n_max={n_max} res={res} ticks={ticks} random={random_mode} rnn={use_rnn} pred={pred_mode} spawn_n={spawn_n} food_grow={food_grow:.4}"
    );
    let report = (ticks / 8).max(1);
    for t in 0..ticks {
        step_one(t, &mut p_ping, &mut f_ping);
        if (t + 1) % report == 0 || t + 1 == ticks {
            read_state(p_ping, &mut host_p, &mut host_g, &mut host_s, &mut host_h)?;
            let (mut slow_cnt, mut fast_cnt) = (0usize, 0usize);
            let (mut slow_spd, mut fast_spd, mut e_sum, mut _mob_sum, mut em_sum, mut tox_sum, mut h_abs) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            let (mut slow_hid, mut fast_hid, mut hid_sq) = (0f64, 0f64, 0f64);
            let mut hue_bins = [0usize; 12];
            for (idx, pt) in host_p.iter().enumerate() {
                if pt.alive == 0 { continue; }
                let g = &host_g[idx * GEN_W..(idx + 1) * GEN_W];
                let spd = ((pt.vel[0] * pt.vel[0] + pt.vel[1] * pt.vel[1]).sqrt()) as f64;
                e_sum += pt.energy as f64;
                _mob_sum += g[45] as f64;
                let hb_i = ((pt.hue.rem_euclid(1.0) * 12.0) as usize).min(11);
                hue_bins[hb_i] += 1;
                let mut em = 0f32;
                let mut tox = 0f32;
                for m in 0..6 { em += g[m]; }
                for m in 6..12 { tox += g[m]; em += g[m]; }
                em_sum += em as f64;
                tox_sum += tox as f64;
                let ha = if random_mode && use_rnn { g[47].clamp(0.0, RNN_H as f32) as f64 } else { 0.0 };
                hid_sq += ha * ha;
                if use_rnn {
                    let hb = idx * RNN_H;
                    let mut hs = 0f32;
                    for j in 0..RNN_H { hs += host_h[hb + j].abs(); }
                    h_abs += (hs / RNN_H as f32) as f64;
                }
                let is_slow = if random_mode { g[45] < 0.35 } else { g[47] > 0.5 };
                if is_slow {
                    slow_cnt += 1; slow_spd += spd; slow_hid += ha;
                } else {
                    fast_cnt += 1; fast_spd += spd; fast_hid += ha;
                }
            }
            let tot = slow_cnt + fast_cnt;
            let mean_hid = (slow_hid + fast_hid) / tot.max(1) as f64;
            let sd_hid = (hid_sq / tot.max(1) as f64 - mean_hid * mean_hid).max(0.0).sqrt();
            // Effective number of distinct hue-species (inverse Simpson index across 12 hue bins)
            let mut h2 = 0f64;
            for &c in &hue_bins {
                let p_b = c as f64 / tot.max(1) as f64;
                h2 += p_b * p_b;
            }
            let n_eff_hue = if h2 > 0.0 { 1.0 / h2 } else { 0.0 };
            let rate = (t + 1) as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "tick {:5}  pop {:5} (slow {:5} spd {:.3} hid {:.1} | fast {:5} spd {:.3} hid {:.1})  hid_sd {:.1} rnn|h| {:.2} sp {:.1}  em {:.2} tox {:.2}  born {:3} died {:3}  E {:.2}  {:.0} t/s",
                t + 1, tot, slow_cnt, slow_spd / slow_cnt.max(1) as f64, slow_hid / slow_cnt.max(1) as f64,
                fast_cnt, fast_spd / fast_cnt.max(1) as f64, fast_hid / fast_cnt.max(1) as f64,
                sd_hid, h_abs / tot.max(1) as f64, n_eff_hue,
                em_sum / tot.max(1) as f64, tox_sum / tot.max(1) as f64,
                host_s[1], host_s[2], e_sum / tot.max(1) as f64, rate
            );
        }
    }

    if let Some(sp) = &snap {
        read_state(p_ping, &mut host_p, &mut host_g, &mut host_s, &mut host_h)?;
        render_frame(&host_p, &host_g, res as usize, out_size, random_mode, &mut rgb);
        save_png(Path::new(sp), out_size, &rgb)?;
        println!("saved {sp}");
    }

    if let Some(vp) = &video {
        if let Some(par) = Path::new(vp).parent() {
            std::fs::create_dir_all(par)?;
        }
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
                step_one(tick_cur, &mut p_ping, &mut f_ping);
                tick_cur += 1;
            }
            read_state(p_ping, &mut host_p, &mut host_g, &mut host_s, &mut host_h)?;
            render_frame(&host_p, &host_g, res as usize, out_size, random_mode, &mut rgb);
            stdin.write_all(&rgb)?;
        }
        drop(stdin);
        let st = child.wait()?;
        if !st.success() { bail!("ffmpeg exited with {st}"); }
        println!("wrote {vp} ({frames} frames, every {frame_every} ticks)");
    }

    Ok(())
}
