//! Paradigm 2: Evolving Multi-Species Particle-Lenia + Non-Reciprocal Swimming Hybrid.
//!
//! Run with: `alife plenia [options]`
//! Options: --n N --ticks N --seed N --world F --video PATH --snap PATH --frames N --frame-every N --size N

use crate::gpu::{Backend, Gpu, storage_entry, storage_init, uniform_entry};
use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

const BUCKET_CAP: usize = 48;
const CELL_SIZE: f32 = 4.0;
const GEN_W: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_max: u32,
    grid_w: u32,
    food_res: u32,
    tick: u32,
    seed: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    world: f32,
    dt: f32,
    drag: f32,
    food_grow: f32,
    food_eat: f32,
    upkeep: f32,
    div_e: f32,
    mut_s: f32,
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

fn render_frame(pts: &[Particle], food: &[f32], food_res: usize, world: f32, out_size: usize, rgb: &mut [u8]) {
    // 1. Subtle deep-navy ambient nutrient background (eaten moats behind swimming fish show pitch-black!)
    let fscale = food_res as f32 / out_size as f32;
    for py in 0..out_size {
        let fy = ((py as f32 * fscale) as usize).min(food_res - 1);
        for px in 0..out_size {
            let fx = ((px as f32 * fscale) as usize).min(food_res - 1);
            let nf = food[fy * food_res + fx].clamp(0.0, 1.0);
            let o = (py * out_size + px) * 3;
            rgb[o] = (nf * 8.0) as u8;
            rgb[o + 1] = (nf * 16.0) as u8;
            rgb[o + 2] = (nf * 26.0) as u8;
        }
    }
    // 2. Crisp anti-aliased glowing particles with smooth physical radius
    let pscale = out_size as f32 / world;
    let rad_px = (0.48 * pscale).clamp(1.6, 5.5);
    let r_i = rad_px.ceil() as i32;
    for pt in pts {
        if pt.alive == 0 {
            continue;
        }
        let cx = pt.pos[0] * pscale;
        let cy = pt.pos[1] * pscale;
        let ef = (pt.energy / 1.1).clamp(0.0, 1.0);
        let spd = (pt.vel[0] * pt.vel[0] + pt.vel[1] * pt.vel[1]).sqrt();
        let bright = (0.28 + 0.62 * ef + 0.25 * (spd * 3.0).min(1.0)).clamp(0.0, 1.0);
        let col = hsv_rgb(pt.hue, 0.85 - 0.25 * ef * ef, bright);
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
                let a = (1.0 - d * d).powf(1.35);
                let o = (py * out_size + px) * 3;
                // Smooth alpha-over blend so packed solid organisms keep vivid distinct organ colors (no white blowout!)
                let al = (a * 0.88).clamp(0.0, 0.92);
                rgb[o] = (rgb[o] as f32 * (1.0 - al) + col[0] * 255.0 * al).min(255.0) as u8;
                rgb[o + 1] = (rgb[o + 1] as f32 * (1.0 - al) + col[1] * 255.0 * al).min(255.0) as u8;
                rgb[o + 2] = (rgb[o + 2] as f32 * (1.0 - al) + col[2] * 255.0 * al).min(255.0) as u8;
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
    let mut n_max: u32 = 24000;
    let mut n_init: u32 = 12000;
    let mut world: f32 = 160.0;
    let mut ticks: u32 = 3000;
    let mut seed: u32 = 7;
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
            "n_init" => n_init = v.parse()?,
            "world" => world = v.parse()?,
            "ticks" => ticks = v.parse()?,
            "seed" => seed = v.parse()?,
            "video" => video = Some(v),
            "snap" => snap = Some(v),
            "frames" => frames = v.parse()?,
            "frame_every" => frame_every = v.parse::<u32>()?.max(1),
            "size" => out_size = v.parse()?,
            _ => bail!("unknown plenia option --{k}"),
        }
    }
    let grid_w = (world / CELL_SIZE).round().max(8.0) as u32;
    world = grid_w as f32 * CELL_SIZE;
    let food_res: u32 = 160;

    let gpu = Gpu::new(Backend::Auto)?;
    let mut rng = Rng((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_1234_5678_9ABCu64);

    // Seed 6 distinct archetypal species in a rich non-reciprocal cyclic web + Particle-Lenia ring cohesion!
    // (They will immediately form concrete swimming composite fishes, cells, & rings, and mutate open-endedly!)
    let n_species = 6usize;
    let mut sp_gen = vec![[0f32; GEN_W]; n_species];
    let mut sp_hue = vec![0f32; n_species];
    for s in 0..n_species {
        sp_hue[s] = (s as f32 + 0.15) / n_species as f32;
        let mut g = [0f32; GEN_W];
        g[0] = 1.9 + 0.7 * rng.f();  // mu_k (ring kernel radius)
        g[1] = 0.50 + 0.25 * rng.f(); // sig_k
        g[2] = 0.26 + 0.22 * rng.f(); // mu_g (preferred Goldilocks density)
        g[3] = 0.11 + 0.06 * rng.f(); // sig_g
        g[4] = 1.45 + 0.45 * rng.f(); // c_rep (incompressible core)
        g[5] = 0.85 + 0.45 * rng.f(); // w_lenia
        g[6] = 0.90 + 0.45 * rng.f(); // w_nr
        g[7] = 0.35 + 0.45 * rng.f(); // food_pull
        // Emit signature: unique unit direction in R^4
        let ang1 = sp_hue[s] * std::f32::consts::TAU;
        let ang2 = sp_hue[s] * 2.0 * std::f32::consts::TAU;
        let em = [ang1.cos(), ang1.sin(), ang2.cos() * 0.7, ang2.sin() * 0.7];
        for k in 0..4 { g[8 + k] = em[k]; }
        // Non-reciprocal receptor: strong self-cohesion + chases next species (+60 deg) + flees previous (-60 deg)!
        let chase = (sp_hue[s] + 1.0 / n_species as f32) * std::f32::consts::TAU;
        let flee = (sp_hue[s] - 1.0 / n_species as f32) * std::f32::consts::TAU;
        g[12] = 0.95 * em[0] + 0.85 * chase.cos() - 0.70 * flee.cos();
        g[13] = 0.95 * em[1] + 0.85 * chase.sin() - 0.70 * flee.sin();
        g[14] = 0.65 * em[2] + (rng.f() - 0.5) * 0.8;
        g[15] = 0.65 * em[3] + (rng.f() - 0.5) * 0.8;
        sp_gen[s] = g;
    }

    let mut pts_init = vec![Particle::default(); n_max as usize];
    let mut gen_init = vec![0f32; n_max as usize * GEN_W];
    // Seed initial particles in ~60 localized multi-species clusters so organisms assemble quickly
    let n_clusters = 60usize;
    let mut cpos = Vec::with_capacity(n_clusters);
    for _ in 0..n_clusters {
        cpos.push([rng.f() * world, rng.f() * world]);
    }
    for i in 0..(n_init as usize).min(n_max as usize) {
        let cl = i % n_clusters;
        let s = (cl + (i / n_clusters) % 2) % n_species; // 2-species composite clusters + mixed seeds
        let rad = rng.f().sqrt() * 8.5;
        let ang = rng.f() * std::f32::consts::TAU;
        pts_init[i] = Particle {
            pos: [
                (cpos[cl][0] + rad * ang.cos()).rem_euclid(world),
                (cpos[cl][1] + rad * ang.sin()).rem_euclid(world),
            ],
            vel: [0.0, 0.0],
            energy: 0.65 + 0.35 * rng.f(),
            hue: sp_hue[s],
            alive: 1,
            age: (rng.next() % 1000),
        };
        gen_init[i * GEN_W..(i + 1) * GEN_W].copy_from_slice(&sp_gen[s]);
    }
    let food_init = vec![1.0f32; (food_res * food_res) as usize];

    let device = &gpu.device;
    let queue = &gpu.queue;
    let pt_a = storage_init(device, queue, "pl_pt_a", bytemuck::cast_slice(&pts_init), 0);
    let pt_b = storage_init(device, queue, "pl_pt_b", bytemuck::cast_slice(&pts_init), 0);
    let gen_buf = storage_init(device, queue, "pl_gen", bytemuck::cast_slice(&gen_init), 0);
    let n_buckets = (grid_w * grid_w) as usize;
    let bcount = storage_init(device, queue, "pl_bcount", &[], (n_buckets * 4) as u64);
    let buckets = storage_init(device, queue, "pl_buckets", &[], (n_buckets * BUCKET_CAP * 4) as u64);
    let food_a = storage_init(device, queue, "pl_food_a", bytemuck::cast_slice(&food_init), 0);
    let food_b = storage_init(device, queue, "pl_food_b", bytemuck::cast_slice(&food_init), 0);
    let food_acc = storage_init(device, queue, "pl_food_acc", &[], (food_res * food_res * 4) as u64);
    let stats = storage_init(device, queue, "pl_stats", &[], 16);
    let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pl_params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_pt = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pl_rb_pt"),
        size: (n_max as usize * std::mem::size_of::<Particle>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_food = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pl_rb_food"),
        size: (food_res * food_res * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_stats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pl_rb_stats"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let vis = wgpu::ShaderStages::COMPUTE;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pl_bgl"),
        entries: &[
            uniform_entry(0, vis),
            storage_entry(1, false, vis),
            storage_entry(2, false, vis),
            storage_entry(3, false, vis),
            storage_entry(4, false, vis),
            storage_entry(5, false, vis),
            storage_entry(6, true, vis),
            storage_entry(7, false, vis),
            storage_entry(8, false, vis),
            storage_entry(9, false, vis),
        ],
    });
    let mk_bg = |pa: &wgpu::Buffer, pb: &wgpu::Buffer, fa: &wgpu::Buffer, fb: &wgpu::Buffer| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pl_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pa.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: gen_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: bcount.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: buckets.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: fa.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: fb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: food_acc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: stats.as_entire_binding() },
            ],
        })
    };
    let bg_ab = mk_bg(&pt_a, &pt_b, &food_a, &food_b);
    let bg_ba = mk_bg(&pt_b, &pt_a, &food_b, &food_a);

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = gpu.shader("plenia", include_str!("plenia.wgsl"));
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
    let p_hash = mk_pipe("pass_hash");
    let p_step = mk_pipe("pass_step");
    let p_div = mk_pipe("pass_divide");
    let p_food = mk_pipe("pass_food");

    let wg_p = (n_max + 127) / 128;
    let wg_f = (food_res + 15) / 16;
    let mut ping = false;

    let step_one = |tick: u32, ping: &mut bool| {
        let par = Params {
            n_max,
            grid_w,
            food_res,
            tick,
            seed,
            _p0: 0,
            _p1: 0,
            _p2: 0,
            world,
            dt: 0.085,
            drag: 0.62,
            food_grow: 0.0045,
            food_eat: 0.026,
            upkeep: 0.0042,
            div_e: 1.25,
            mut_s: 0.10,
        };
        queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&par));
        let bg = if !*ping { &bg_ab } else { &bg_ba };
        let mut enc = device.create_command_encoder(&Default::default());
        enc.clear_buffer(&bcount, 0, None);
        enc.clear_buffer(&food_acc, 0, None);
        enc.clear_buffer(&stats, 0, Some(12)); // keep cursor stats[3] advancing!
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(&p_hash);
            pass.dispatch_workgroups(wg_p, 1, 1);
            pass.set_pipeline(&p_step);
            pass.dispatch_workgroups(wg_p, 1, 1);
            pass.set_pipeline(&p_div);
            pass.dispatch_workgroups(wg_p, 1, 1);
            pass.set_pipeline(&p_food);
            pass.dispatch_workgroups(wg_f, wg_f, 1);
        }
        queue.submit(Some(enc.finish()));
        *ping = !*ping;
    };

    let read_state = |ping: bool, dst_p: &mut [Particle], dst_f: &mut [f32], dst_s: &mut [u32; 4]| -> Result<()> {
        let (ps, fs) = if !ping { (&pt_a, &food_a) } else { (&pt_b, &food_b) };
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(ps, 0, &rb_pt, 0, (n_max as usize * std::mem::size_of::<Particle>()) as u64);
        enc.copy_buffer_to_buffer(fs, 0, &rb_food, 0, (food_res * food_res * 4) as u64);
        enc.copy_buffer_to_buffer(&stats, 0, &rb_stats, 0, 16);
        queue.submit(Some(enc.finish()));
        let sp = rb_pt.slice(..);
        let sf = rb_food.slice(..);
        let ss = rb_stats.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        let tx2 = tx.clone();
        let tx3 = tx.clone();
        sp.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        sf.map_async(wgpu::MapMode::Read, move |r| { let _ = tx2.send(r); });
        ss.map_async(wgpu::MapMode::Read, move |r| { let _ = tx3.send(r); });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()??; rx.recv()??; rx.recv()??;
        dst_p.copy_from_slice(bytemuck::cast_slice(&sp.get_mapped_range()?));
        dst_f.copy_from_slice(bytemuck::cast_slice(&sf.get_mapped_range()?));
        dst_s.copy_from_slice(bytemuck::cast_slice(&ss.get_mapped_range()?));
        rb_pt.unmap(); rb_food.unmap(); rb_stats.unmap();
        Ok(())
    };

    let mut host_p = vec![Particle::default(); n_max as usize];
    let mut host_f = vec![0f32; (food_res * food_res) as usize];
    let mut host_s = [0u32; 4];
    let mut rgb = vec![0u8; out_size * out_size * 3];

    let t0 = Instant::now();
    println!("plenia: n_max={n_max} n_init={n_init} world={world} grid={grid_w}x{grid_w} ticks={ticks}");
    let report = (ticks / 4).max(1);
    for t in 0..ticks {
        step_one(t, &mut ping);
        if (t + 1) % report == 0 || t + 1 == ticks {
            read_state(ping, &mut host_p, &mut host_f, &mut host_s)?;
            let mut spd_sum = 0f64;
            let mut e_sum = 0f64;
            let mut cnt = 0usize;
            for pt in &host_p {
                if pt.alive != 0 {
                    spd_sum += ((pt.vel[0] * pt.vel[0] + pt.vel[1] * pt.vel[1]).sqrt()) as f64;
                    e_sum += pt.energy as f64;
                    cnt += 1;
                }
            }
            let fmean: f64 = host_f.iter().map(|&x| x as f64).sum::<f64>() / host_f.len() as f64;
            let rate = (t + 1) as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "tick {:5}  pop {:5}  born {:3}  died {:3}  E {:.2}  spd {:.3}  food {:.3}  {:.0} t/s",
                t + 1, cnt, host_s[1], host_s[2],
                e_sum / cnt.max(1) as f64,
                spd_sum / cnt.max(1) as f64,
                fmean, rate
            );
        }
    }

    if let Some(sp) = &snap {
        read_state(ping, &mut host_p, &mut host_f, &mut host_s)?;
        render_frame(&host_p, &host_f, food_res as usize, world, out_size, &mut rgb);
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
            read_state(ping, &mut host_p, &mut host_f, &mut host_s)?;
            render_frame(&host_p, &host_f, food_res as usize, world, out_size, &mut rgb);
            stdin.write_all(&rgb)?;
        }
        drop(stdin);
        let st = child.wait()?;
        if !st.success() { bail!("ffmpeg exited with {st}"); }
        println!("wrote {vp} ({frames} frames, every {frame_every} ticks)");
    }

    Ok(())
}
