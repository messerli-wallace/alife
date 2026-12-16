//! Paradigm 1: Mass-Conservative Evolutionary Flow-Lenia (Plantec et al. 2024/2025).
//!
//! Run with: `alife flowlenia [options]`
//! Options: --res N --ticks N --seed N --dt F --food 0|1 --video PATH --snap PATH --frames N --frame-every N --size N

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const KR: i32 = 10;
const KD: usize = 21;
const K: usize = 9;
const GEN_W: usize = 18;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    res: u32,
    tick: u32,
    seed: u32,
    _p0: u32,
    dt: f32,
    theta_a: f32,
    n_exp: f32,
    sigma_scale: f32,
    food_grow: f32,
    food_eat: f32,
    mass_decay: f32,
    food_pull: f32,
    mut_p: f32,
    mut_s: f32,
    food_cap: f32,
    _p1: f32,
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

fn build_kernels(rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    // 9 diverse multi-ring Lenia kernels (self-kernels compact/ringed, cross-kernels broader for swimming)
    let mut kernels = vec![0f32; K * KD * KD];
    let mut sigmas = vec![0f32; K];
    for k in 0..K {
        let cin = k / 3;
        let cout = k % 3;
        let is_self = cin == cout;
        // Self-interactions favor tight solid-body + shell rings; cross-interactions have slightly wider rings
        let r0 = if is_self { 0.42 + 0.15 * rng.f() } else { 0.55 + 0.25 * rng.f() };
        let w0 = 0.14 + 0.08 * rng.f();
        let has_second = rng.f() < 0.45;
        let r1 = 0.78 + 0.12 * rng.f();
        let w1 = 0.11 + 0.05 * rng.f();
        let a1 = 0.55;
        sigmas[k] = if is_self { 0.045 + 0.025 * rng.f() } else { 0.055 + 0.035 * rng.f() };

        let mut sum = 0f32;
        for dy in -KR..=KR {
            for dx in -KR..=KR {
                let d = ((dx * dx + dy * dy) as f32).sqrt() / (KR as f32);
                if d > 1.0 {
                    continue;
                }
                let mut v = (-(d - r0).powi(2) / (2.0 * w0 * w0)).exp();
                if has_second {
                    v += a1 * (-(d - r1).powi(2) / (2.0 * w1 * w1)).exp();
                }
                let idx = k * KD * KD + ((dy + KR) as usize) * KD + ((dx + KR) as usize);
                kernels[idx] = v;
                sum += v;
            }
        }
        if sum > 0.0 {
            for i in 0..(KD * KD) {
                kernels[k * KD * KD + i] /= sum;
            }
        }
    }
    (kernels, sigmas)
}

fn render_rgb(mass: &[[f32; 4]], res: usize, out_size: usize, rgb: &mut [u8]) {
    let scale = res as f32 / out_size as f32;
    for py in 0..out_size {
        let fy = (py as f32 + 0.5) * scale - 0.5;
        let y0 = (fy.floor() as isize).rem_euclid(res as isize) as usize;
        let y1 = (y0 + 1) % res;
        let ty = fy - fy.floor();
        for px in 0..out_size {
            let fx = (px as f32 + 0.5) * scale - 0.5;
            let x0 = (fx.floor() as isize).rem_euclid(res as isize) as usize;
            let x1 = (x0 + 1) % res;
            let tx = fx - fx.floor();

            let m00 = mass[y0 * res + x0];
            let m10 = mass[y0 * res + x1];
            let m01 = mass[y1 * res + x0];
            let m11 = mass[y1 * res + x1];
            let mut m = [0f32; 4];
            for c in 0..4 {
                let top = m00[c] * (1.0 - tx) + m10[c] * tx;
                let bot = m01[c] * (1.0 - tx) + m11[c] * tx;
                m[c] = top * (1.0 - ty) + bot * ty;
            }

            // Crisp bioluminescent dark-field palette:
            // Channel 0 -> electric magenta/coral, Channel 1 -> vivid cyan/emerald, Channel 2 -> warm gold/amber
            // Plus subtle dark teal background from ambient food N so eaten wakes look pitch-black!
            let bg = (m[3] * 0.065).clamp(0.0, 0.09);
            let a0 = m[0].max(0.0);
            let a1 = m[1].max(0.0);
            let a2 = m[2].max(0.0);
            let tot = a0 + a1 + a2;
            let rim = (tot * 2.2).clamp(0.0, 1.0);
            let core = ((tot - 0.85).max(0.0) * 0.55).clamp(0.0, 0.45);

            let r = bg * 0.25 + a0 * 1.15 + a2 * 0.95 + a1 * 0.08 + core * 0.7;
            let g = bg * 0.55 + a1 * 1.15 + a2 * 0.65 + a0 * 0.14 + core * 0.8;
            let b = bg * 0.80 + a0 * 0.85 + a1 * 0.85 + a2 * 0.12 + core * 0.9;

            // Tone-map smoothly so dense organisms glow solidly without washing out to flat white
            let tm = |v: f32| -> u8 {
                let x = (1.0 - (-v * 1.35).exp()).powf(0.92) * (0.15 + 0.85 * rim.max(bg * 4.0).min(1.0));
                (x.clamp(0.0, 1.0) * 255.0) as u8
            };
            let o = (py * out_size + px) * 3;
            rgb[o] = tm(r);
            rgb[o + 1] = tm(g);
            rgb[o + 2] = tm(b);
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
    let mut res: u32 = 384;
    let mut ticks: u32 = 2400;
    let mut seed: u32 = 42;
    let mut dt: f32 = 0.22;
    let mut food_mode: bool = true;
    let mut mut_p: f32 = 0.0015;
    let mut mut_s: f32 = 0.18;
    let mut video: Option<String> = None;
    let mut snap: Option<String> = None;
    let mut frames: u32 = 240;
    let mut frame_every: u32 = 3;
    let mut out_size: usize = 1080;
    let mut n_seeds: usize = 55;

    let mut it = args.peekable();
    while let Some(a) = it.next() {
        let k = a.trim_start_matches('-').replace('-', "_");
        let v = it.next().with_context(|| format!("missing value for {a}"))?;
        match k.as_str() {
            "res" => res = v.parse()?,
            "ticks" => ticks = v.parse()?,
            "seed" => seed = v.parse()?,
            "dt" => dt = v.parse()?,
            "food" => food_mode = v.parse::<u32>()? != 0,
            "mut_p" => mut_p = v.parse()?,
            "mut_s" => mut_s = v.parse()?,
            "video" => video = Some(v),
            "snap" => snap = Some(v),
            "frames" => frames = v.parse()?,
            "frame_every" => frame_every = v.parse::<u32>()?.max(1),
            "size" => out_size = v.parse()?,
            "seeds" => n_seeds = v.parse()?,
            _ => bail!("unknown flowlenia option --{k}"),
        }
    }

    let gpu = Gpu::new(Backend::Auto)?;
    let cells = (res as usize) * (res as usize);
    let mut rng = Rng((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
    let (kernels, sigmas) = build_kernels(&mut rng);

    // Seed initial localized multi-species organisms across the torus, each with its own
    // non-reciprocal 3x3 genome (self-cohesive + asymmetric chase/flee cross-couplings!)
    let mut mass_init = vec![[0f32, 0.0, 0.0, 1.0f32]; cells];
    let mut gen_init = vec![0f32; cells * GEN_W];

    // Background default genome
    for i in 0..cells {
        let gb = i * GEN_W;
        for k in 0..K {
            gen_init[gb + k] = if k / 3 == k % 3 { 0.8 } else { 0.0 };
            gen_init[gb + 9 + k] = 0.22;
        }
    }

    let r_seed = 14i32;
    for s in 0..n_seeds {
        let cx = (rng.f() * res as f32) as i32;
        let cy = (rng.f() * res as f32) as i32;
        let mut g = [0f32; GEN_W];
        // Construct rich non-reciprocal organism genome:
        // Positive self-affinity + strong asymmetric cross-channel push/pull -> swimming gliders!
        for k in 0..K {
            let cin = k / 3;
            let cout = k % 3;
            g[k] = if cin == cout {
                0.65 + 0.75 * rng.f()
            } else {
                (rng.f() * 2.0 - 1.0) * 1.15
            };
            g[9 + k] = 0.14 + 0.24 * rng.f();
        }
        // Choose channel composition for this seed (1, 2, or 3 active organs!)
        let style = s % 4;
        for dy in -r_seed..=r_seed {
            for dx in -r_seed..=r_seed {
                let d2 = (dx * dx + dy * dy) as f32;
                let rad = (r_seed as f32) * (0.65 + 0.35 * rng.f());
                if d2 > rad * rad {
                    continue;
                }
                let wx = (cx + dx).rem_euclid(res as i32) as usize;
                let wy = (cy + dy).rem_euclid(res as i32) as usize;
                let id = wy * (res as usize) + wx;
                let env = (1.0 - d2 / (rad * rad)).sqrt();
                let (m0, m1, m2) = match style {
                    0 => (env * (0.5 + 0.5 * rng.f()), env * (0.2 + 0.5 * (dx as f32 / rad).max(0.0)), 0.05),
                    1 => (0.05, env * (0.5 + 0.5 * rng.f()), env * (0.2 + 0.5 * (dy as f32 / rad).max(0.0))),
                    2 => (env * (0.2 + 0.5 * (-dx as f32 / rad).max(0.0)), 0.05, env * (0.5 + 0.5 * rng.f())),
                    _ => (
                        env * (0.35 + 0.35 * rng.f()),
                        env * (0.35 + 0.35 * rng.f()),
                        env * (0.35 + 0.35 * rng.f()),
                    ),
                };
                mass_init[id] = [m0, m1, m2, 0.3];
                gen_init[id * GEN_W..(id + 1) * GEN_W].copy_from_slice(&g);
            }
        }
    }

    let device = &gpu.device;
    let queue = &gpu.queue;
    let mass_a = storage_init(device, queue, "fl_mass_a", bytemuck::cast_slice(&mass_init), 0);
    let mass_b = storage_init(device, queue, "fl_mass_b", &[], (cells * 16) as u64);
    let gen_a = storage_init(device, queue, "fl_gen_a", bytemuck::cast_slice(&gen_init), 0);
    let gen_b = storage_init(device, queue, "fl_gen_b", &[], (cells * GEN_W * 4) as u64);
    let aff = storage_init(device, queue, "fl_aff", &[], (cells * 16) as u64);
    let flow = storage_init(device, queue, "fl_flow", &[], (cells * 32) as u64);
    let kbuf = storage_init(device, queue, "fl_kernels", bytemuck::cast_slice(&kernels), 0);
    let sbuf = storage_init(device, queue, "fl_sigmas", bytemuck::cast_slice(&sigmas), 0);
    let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fl_params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fl_readback"),
        size: (cells * 16) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let vis = wgpu::ShaderStages::COMPUTE;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fl_bgl"),
        entries: &[
            uniform_entry(0, vis),
            storage_entry(1, true, vis),
            storage_entry(2, false, vis),
            storage_entry(3, true, vis),
            storage_entry(4, false, vis),
            storage_entry(5, false, vis),
            storage_entry(6, false, vis),
            storage_entry(7, true, vis),
            storage_entry(8, true, vis),
        ],
    });
    let mk_bg = |ma: &wgpu::Buffer, mb: &wgpu::Buffer, ga: &wgpu::Buffer, gb: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fl_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ma.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ga.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: gb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: aff.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: flow.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: kbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: sbuf.as_entire_binding() },
            ],
        })
    };
    let bg_ab = mk_bg(&mass_a, &mass_b, &gen_a, &gen_b);
    let bg_ba = mk_bg(&mass_b, &mass_a, &gen_b, &gen_a);

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("fl_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = gpu.shader("flowlenia", include_str!("flowlenia.wgsl"));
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
    let p_aff = mk_pipe("pass_affinity");
    let p_flow = mk_pipe("pass_flow");
    let p_reint = mk_pipe("pass_reintegrate");

    let wg = (res + 15) / 16;
    let mut ping = false;
    let mut host_mass = vec![[0f32; 4]; cells];
    let mut rgb = vec![0u8; out_size * out_size * 3];

    let step_one = |tick: u32, ping: &mut bool| {
        let par = Params {
            res,
            tick,
            seed,
            _p0: 0,
            dt,
            theta_a: 0.95,
            n_exp: 2.0,
            sigma_scale: 1.25,
            food_grow: if food_mode { 0.0028 } else { 0.0 },
            food_eat: if food_mode { 0.014 } else { 0.0 },
            mass_decay: if food_mode { 0.0062 } else { 0.0 },
            food_pull: if food_mode { 0.45 } else { 0.0 },
            mut_p,
            mut_s,
            food_cap: 1.0,
            _p1: 0.0,
        };
        queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&par));
        let bg = if !*ping { &bg_ab } else { &bg_ba };
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&p_aff);
            pass.dispatch_workgroups(wg, wg, 1);
            pass.set_pipeline(&p_flow);
            pass.dispatch_workgroups(wg, wg, 1);
            pass.set_pipeline(&p_reint);
            pass.dispatch_workgroups(wg, wg, 1);
        }
        queue.submit(Some(enc.finish()));
        *ping = !*ping;
    };

    let read_mass = |ping: bool, dst: &mut [[f32; 4]]| -> Result<()> {
        let src = if !ping { &mass_a } else { &mass_b };
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &readback, 0, (cells * 16) as u64);
        queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??;
        let data = slice.get_mapped_range()?;
        dst.copy_from_slice(bytemuck::cast_slice(&data));
        drop(data);
        readback.unmap();
        Ok(())
    };

    let t0 = Instant::now();
    println!("flowlenia: res={res} ticks={ticks} food={food_mode} dt={dt} seeds={n_seeds}");
    let report = (ticks / 4).max(1);
    for t in 0..ticks {
        step_one(t, &mut ping);
        if (t + 1) % report == 0 || t + 1 == ticks {
            read_mass(ping, &mut host_mass)?;
            let mut sum_m = [0f64; 3];
            let mut occupied = 0usize;
            let mut max_m = 0f32;
            let mut sum_n = 0f64;
            for m in &host_mass {
                let mt = m[0] + m[1] + m[2];
                for c in 0..3 { sum_m[c] += m[c] as f64; }
                if mt > 0.15 { occupied += 1; }
                if mt > max_m { max_m = mt; }
                sum_n += m[3] as f64;
            }
            let tot = sum_m[0] + sum_m[1] + sum_m[2];
            let rate = (t + 1) as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "tick {:5}  mass {:8.1} (R/G/B {:.0}/{:.0}/{:.0}%)  occ {:4.1}%  max {:.2}  food {:.3}  {:.0} t/s",
                t + 1, tot,
                100.0 * sum_m[0] / tot.max(1e-6),
                100.0 * sum_m[1] / tot.max(1e-6),
                100.0 * sum_m[2] / tot.max(1e-6),
                100.0 * occupied as f64 / cells as f64,
                max_m,
                sum_n / cells as f64,
                rate
            );
        }
    }

    if let Some(sp) = &snap {
        read_mass(ping, &mut host_mass)?;
        render_rgb(&host_mass, res as usize, out_size, &mut rgb);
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
                step_one(tick_cur, &mut ping);
                tick_cur += 1;
            }
            read_mass(ping, &mut host_mass)?;
            render_rgb(&host_mass, res as usize, out_size, &mut rgb);
            stdin.write_all(&rgb)?;
        }
        drop(stdin);
        let st = child.wait()?;
        if !st.success() { bail!("ffmpeg exited with {st}"); }
        println!("wrote {vp} ({frames} frames, every {frame_every} ticks)");
    }

    Ok(())
}
