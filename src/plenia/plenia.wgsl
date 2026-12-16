// Paradigm 2: Evolving Multi-Species Particle-Lenia + Non-Reciprocal Swimming Hybrid
// True continuous 2D spatial-hash pairwise physics (zero grid aliasing):
//   1. Hard-core short-range repulsion (d < beta) -> incompressible physical volume & calm carpets
//   2. Non-monotonic Particle-Lenia Goldilocks potential G'(U)*grad(U) -> finite-size cells & rings
//   3. Non-reciprocal Particle-Life outer shell M_ij = tanh(recv_i . emit_j) -> self-propelled gliders/fishes
//   4. Overdamped viscous dynamics ("swimming in honey") + nutrient field wakes + evolution

const BUCKET_CAP: u32 = 48u;
const CELL_SIZE: f32 = 4.0;
const R_MAX: f32 = 4.0;
const BETA: f32 = 1.05;
const GEN_W: u32 = 16u;
// Genome layout (16 f32 per particle):
//  0: mu_k (1.4..3.2)   1: sig_k (0.40..0.95)
//  2: mu_g (0.12..0.75) 3: sig_g (0.08..0.28)
//  4: c_rep (1.0..2.4)  5: w_lenia (0.2..1.6)
//  6: w_nr (0.2..1.5)   7: food_pull (0.0..1.2)
//  8..11: emit[4] (chemical signature broadcast to neighbors)
// 12..15: recv[4] (non-reciprocal attraction/repulsion receptor vector)

struct Params {
  n_max: u32,
  grid_w: u32,     // world_size / CELL_SIZE (e.g. 40 for 160x160 world)
  food_res: u32,   // e.g. 160
  tick: u32,
  seed: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
  world: f32,      // e.g. 160.0
  dt: f32,         // e.g. 0.14
  drag: f32,       // e.g. 0.55 (overdamped: swimming in honey)
  food_grow: f32,  // e.g. 0.004
  food_eat: f32,   // e.g. 0.032
  upkeep: f32,     // e.g. 0.0045
  div_e: f32,      // e.g. 1.2
  mut_s: f32,      // e.g. 0.12
};

struct Particle {
  pos: vec2f,
  vel: vec2f,
  energy: f32,
  hue: f32,
  alive: u32,
  age: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> pt: array<Particle>;
@group(0) @binding(2) var<storage, read_write> pt_next: array<Particle>;
@group(0) @binding(3) var<storage, read_write> gen: array<f32>;
@group(0) @binding(4) var<storage, read_write> bcount: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> buckets: array<u32>;
@group(0) @binding(6) var<storage, read> food_in: array<f32>;
@group(0) @binding(7) var<storage, read_write> food_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> food_eat_acc: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> stats: array<atomic<u32>>; // [0]=alive, [1]=born, [2]=died, [3]=free_cursor

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }

fn wrap_pos(v: vec2f) -> vec2f {
  var r = v;
  if (r.x < 0.0) { r.x += p.world; }
  if (r.x >= p.world) { r.x -= p.world; }
  if (r.y < 0.0) { r.y += p.world; }
  if (r.y >= p.world) { r.y -= p.world; }
  return r;
}

fn torus_delta(a: vec2f, b: vec2f) -> vec2f {
  // vector from a to b on torus [-world/2, world/2]
  var d = b - a;
  let hw = p.world * 0.5;
  if (d.x > hw) { d.x -= p.world; }
  if (d.x < -hw) { d.x += p.world; }
  if (d.y > hw) { d.y -= p.world; }
  if (d.y < -hw) { d.y += p.world; }
  return d;
}

fn wrap_i(a: i32, m: i32) -> u32 {
  var x = a % m;
  if (x < 0) { x += m; }
  return u32(x);
}

fn fidx(x: i32, y: i32) -> u32 {
  let m = i32(p.food_res);
  return wrap_i(y, m) * p.food_res + wrap_i(x, m);
}

fn sample_food(pos: vec2f) -> f32 {
  let g = pos * (f32(p.food_res) / p.world);
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = food_in[fidx(i.x, i.y)];
  let b = food_in[fidx(i.x + 1, i.y)];
  let c = food_in[fidx(i.x, i.y + 1)];
  let d = food_in[fidx(i.x + 1, i.y + 1)];
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Pass 1: Insert alive particles into 2D spatial hash grid
@compute @workgroup_size(128)
fn pass_hash(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  let me = pt[i];
  if (me.alive == 0u) { return; }
  let cx = min(u32(me.pos.x / CELL_SIZE), p.grid_w - 1u);
  let cy = min(u32(me.pos.y / CELL_SIZE), p.grid_w - 1u);
  let bi = cy * p.grid_w + cx;
  let slot = atomicAdd(&bcount[bi], 1u);
  if (slot < BUCKET_CAP) {
    buckets[bi * BUCKET_CAP + slot] = i;
  }
}

// Pass 2: Exact continuous pairwise Particle-Lenia + Non-Reciprocal forces + overdamped motion + eating
@compute @workgroup_size(128)
fn pass_step(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var me = pt[i];
  if (me.alive == 0u) {
    pt_next[i] = me;
    return;
  }

  let gb = i * GEN_W;
  let mu_k = gen[gb + 0u];
  let sig_k = gen[gb + 1u];
  let mu_g = gen[gb + 2u];
  let sig_g = gen[gb + 3u];
  let c_rep = gen[gb + 4u];
  let w_lenia = gen[gb + 5u];
  let w_nr = gen[gb + 6u];
  let food_pull = gen[gb + 7u];
  let recv = vec4f(gen[gb + 12u], gen[gb + 13u], gen[gb + 14u], gen[gb + 15u]);

  let cx = i32(min(u32(me.pos.x / CELL_SIZE), p.grid_w - 1u));
  let cy = i32(min(u32(me.pos.y / CELL_SIZE), p.grid_w - 1u));
  let gw = i32(p.grid_w);

  var u_val = 0.0;
  var grad_u = vec2f(0.0);
  var f_rep = vec2f(0.0);
  var f_nr = vec2f(0.0);
  var prey_gain = 0.0;
  var crowd_cnt = 0.0;

  let inv_2sk2 = 0.5 / max(sig_k * sig_k, 0.04);
  let k_norm = 0.095; // normalizes typical ring neighborhood U into [0.1..0.9]

  for (var dy = -1; dy <= 1; dy++) {
    let ny = wrap_i(cy + dy, gw);
    for (var dx = -1; dx <= 1; dx++) {
      let nx = wrap_i(cx + dx, gw);
      let bi = ny * p.grid_w + nx;
      let cnt = min(atomicLoad(&bcount[bi]), BUCKET_CAP);
      let base = bi * BUCKET_CAP;
      for (var s = 0u; s < cnt; s++) {
        let j = buckets[base + s];
        if (j == i) { continue; }
        let other = pt[j];
        let dv = torus_delta(me.pos, other.pos); // points i -> j
        let d2 = dot(dv, dv);
        if (d2 >= R_MAX * R_MAX || d2 < 1e-8) { continue; }
        let d = sqrt(d2);
        let dir = dv / d; // unit vector i -> j

        // 1. Short-range hard-core repulsion (smooth incompressible volume)
        if (d < BETA) {
          let pen = 1.0 - d / BETA;
          f_rep -= dir * (c_rep * pen * 2.2);
          crowd_cnt += 1.0;
        }

        // 2. Particle-Lenia smooth ring kernel K(d) and its exact derivative K'(d)
        let dk = d - mu_k;
        let kv = exp(-dk * dk * inv_2sk2) * k_norm;
        u_val += kv;
        // dK/d(p_i) = K'(d) * (-dir) = (-(d - mu_k)/sig_k^2 * K) * (-dir) = (+dk/sig_k^2 * kv) * dir
        grad_u += dir * (dk * (2.0 * inv_2sk2) * kv);

        // 3. Non-reciprocal Particle-Life outer-shell attraction/repulsion (violates Newton's 3rd law!)
        if (d >= BETA * 0.75) {
          let jb = j * GEN_W;
          let emit_j = vec4f(gen[jb + 8u], gen[jb + 9u], gen[jb + 10u], gen[jb + 11u]);
          let m_ij = tanh(dot(recv, emit_j));
          // Smooth triangular/bell outer shell peaking around d = 2.25
          let phi = max(0.0, 1.0 - abs(d - 2.25) / 1.75);
          f_nr += dir * (m_ij * phi * 0.42);
          // Mild contact predation when strongly chasing a distinct species at close range
          if (d < 1.35 && m_ij > 0.35 && abs(me.hue - other.hue) > 0.12) {
            prey_gain += 0.0022 * m_ij;
          }
        }
      }
    }
  }

  // Non-monotonic Particle-Lenia Goldilocks force: +G'(U) * grad_U
  // G(U) = exp(-(U - mu_g)^2 / (2*sig_g^2)), G'(U) = -(U - mu_g)/sig_g^2 * G(U)
  // When U < mu_g: G'(U) > 0 -> pulls along grad_U (toward ring-optimal density)
  // When U > mu_g: G'(U) < 0 -> pushes away from crowding -> finite-size cells & rings!
  let du = u_val - mu_g;
  let inv_sg2 = 1.0 / max(sig_g * sig_g, 0.004);
  let g_val = exp(-0.5 * du * du * inv_sg2);
  let g_prime = -du * inv_sg2 * g_val;
  let f_lenia = grad_u * clamp(g_prime * w_lenia, -4.5, 4.5);

  // Chemotaxis toward fresh ambient food (guides swimming fishes out of their own eaten dark moats!)
  let fx = sample_food(wrap_pos(me.pos + vec2f(1.5, 0.0))) - sample_food(wrap_pos(me.pos - vec2f(1.5, 0.0)));
  let fy = sample_food(wrap_pos(me.pos + vec2f(0.0, 1.5))) - sample_food(wrap_pos(me.pos - vec2f(0.0, 1.5)));
  let f_food = vec2f(fx, fy) * (food_pull * 1.4);

  var f_tot = f_rep + f_lenia + f_nr * w_nr + f_food;
  let fl = length(f_tot);
  if (fl > 4.5) { f_tot *= 4.5 / fl; }

  // Overdamped viscous dynamics ("swimming in honey"): calm still bodies unless actively propelled!
  let v_new = me.vel * (1.0 - p.drag) + f_tot * p.dt;
  let pos_new = wrap_pos(me.pos + v_new);

  // Metabolism: eat ambient food field (carves pitch-black trails/moats behind active swimmers!)
  let fg = vec2i(floor(pos_new * (f32(p.food_res) / p.world)));
  let fid = fidx(fg.x, fg.y);
  let f_here = food_in[fid];
  // Cooperative Goldilocks bonus: particles sitting near their preferred Lenia density (g_val ~ 1) harvest 2.2x better!
  let body_bonus = 0.45 + 1.75 * g_val;
  let eat = min(f_here * 0.25, p.food_eat * f_here * body_bonus / (1.0 + 0.35 * crowd_cnt));
  if (eat > 1e-6) {
    atomicAdd(&food_eat_acc[fid], u32(eat * 65536.0));
  }

  let speed2 = dot(v_new, v_new);
  var e_new = me.energy + eat + prey_gain - p.upkeep - 0.002 * speed2;
  e_new = min(e_new, p.div_e * 1.6);

  me.pos = pos_new;
  me.vel = v_new;
  me.energy = e_new;
  me.age += 1u;

  if (e_new <= 0.0 || me.age > 6000u) {
    me.alive = 0u;
    me.energy = 0.0;
    atomicAdd(&stats[2], 1u);
  } else {
    atomicAdd(&stats[0], 1u);
  }
  pt_next[i] = me;
}

// Pass 3: Division with mutation + rare spontaneous seeding + update food grid
@compute @workgroup_size(128)
fn pass_divide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var me = pt_next[i];
  if (me.alive == 0u || me.energy < p.div_e) { return; }

  // Find a dead slot using wrapping probe cursor
  let start = atomicAdd(&stats[3], 7u) % p.n_max;
  var child_slot = 0xFFFFFFFFu;
  for (var k = 0u; k < 24u; k++) {
    let cand = (start + k * 131u) % p.n_max;
    if (pt_next[cand].alive == 0u && pt[cand].alive == 0u) {
      child_slot = cand;
      break;
    }
  }
  if (child_slot == 0xFFFFFFFFu) { return; }

  let rng = pcg(i * 0x9E3779B9u ^ p.tick * 0x85EBCA77u ^ p.seed);
  let ang = rnd(rng) * 6.2831853;
  let off = vec2f(cos(ang), sin(ang)) * 0.75;

  me.energy *= 0.48;
  pt_next[i] = me;

  var ch: Particle;
  ch.pos = wrap_pos(me.pos + off);
  ch.vel = me.vel;
  ch.energy = me.energy;
  let dh = (rnd(rng ^ 19u) - 0.5) * 0.025;
  ch.hue = fract(me.hue + dh + 1.0);
  ch.alive = 1u;
  ch.age = 0u;
  pt_next[child_slot] = ch;

  let pg = i * GEN_W;
  let cg = child_slot * GEN_W;
  for (var k = 0u; k < GEN_W; k++) {
    var v = gen[pg + k];
    let rk = pcg(rng ^ (k * 0x632BE5ABu));
    if (rnd(rk) < 0.25) {
      let d = (rnd(rk ^ 7u) + rnd(rk ^ 13u) - 1.0) * p.mut_s;
      v += d;
    }
    if (k == 0u) { v = clamp(v, 1.3, 3.2); }
    else if (k == 1u) { v = clamp(v, 0.35, 0.95); }
    else if (k == 2u) { v = clamp(v, 0.12, 0.75); }
    else if (k == 3u) { v = clamp(v, 0.07, 0.28); }
    else if (k == 4u) { v = clamp(v, 1.0, 2.5); }
    else if (k == 5u) { v = clamp(v, 0.2, 1.8); }
    else if (k == 6u) { v = clamp(v, 0.2, 1.8); }
    else if (k == 7u) { v = clamp(v, 0.0, 1.4); }
    else { v = clamp(v, -1.6, 1.6); }
    gen[cg + k] = v;
  }
  atomicAdd(&stats[1], 1u);
}

@compute @workgroup_size(16, 16)
fn pass_food(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.food_res || gid.y >= p.food_res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.food_res + gid.x;
  let c = food_in[id];
  let lap = food_in[fidx(x - 1, y)] + food_in[fidx(x + 1, y)]
          + food_in[fidx(x, y - 1)] + food_in[fidx(x, y + 1)] - 4.0 * c;
  let eaten = f32(atomicLoad(&food_eat_acc[id])) / 65536.0;
  let n = clamp(c + 0.08 * lap + p.food_grow * (1.0 - c) - eaten, 0.0, 1.0);
  food_out[id] = n;
}
