// Mass-Conservative Evolutionary Flow-Lenia (Plantec et al. 2024/2025)
// Exact non-monotonic Goldilocks growth G(K * A) + mass-conserving semi-Lagrangian
// reintegration + stochastic localized genome advection + nutrient metabolism.

const C: u32 = 3u;     // matter channels (R, G, B)
const K: u32 = 9u;     // 3x3 directed interaction kernels (c_in * 3 + c_out)
const KR: i32 = 10;    // kernel radius in grid cells (21x21 support)
const KD: u32 = 21u;   // 2 * KR + 1
const GEN_W: u32 = 18u; // 9 coupling weights h[0..9] + 9 growth centers mu[0..9]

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
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> mass_in: array<vec4f>;       // xyz = A[0..3], w = food N
@group(0) @binding(2) var<storage, read_write> mass_out: array<vec4f>;
@group(0) @binding(3) var<storage, read> gen_in: array<f32>;          // res*res * GEN_W
@group(0) @binding(4) var<storage, read_write> gen_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> aff: array<vec4f>;     // xyz = U[0..3], w = A_tot
@group(0) @binding(6) var<storage, read_write> flow: array<vec4f>;    // 2 vec4f per cell: [0]=F0.xy,F1.xy; [1]=F2.xy,0,0
@group(0) @binding(7) var<storage, read> kernels: array<f32>;         // K * KD * KD normalized ring kernels
@group(0) @binding(8) var<storage, read> ksigma: array<f32>;          // K base sigmas

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }

fn wrap_i(a: i32, r: i32) -> u32 {
  var x = a % r;
  if (x < 0) { x += r; }
  return u32(x);
}
fn idx(x: i32, y: i32) -> u32 {
  let r = i32(p.res);
  return wrap_i(y, r) * p.res + wrap_i(x, r);
}

// Pass 1: Convolve 3 channels with 9 ring kernels and evaluate non-monotonic Goldilocks growth G(u)
@compute @workgroup_size(16, 16)
fn pass_affinity(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.res || gid.y >= p.res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.res + gid.x;

  var conv: array<f32, 9>;
  for (var k = 0u; k < K; k++) { conv[k] = 0.0; }

  for (var dy = -KR; dy <= KR; dy++) {
    let wy = wrap_i(y + dy, i32(p.res)) * p.res;
    let ky = u32(dy + KR) * KD;
    for (var dx = -KR; dx <= KR; dx++) {
      let wx = wrap_i(x + dx, i32(p.res));
      let m = mass_in[wy + wx];
      if (m.x + m.y + m.z < 1e-6) { continue; }
      let ki = ky + u32(dx + KR);
      let ks = KD * KD;
      // c_in = 0 -> kernels 0,1,2
      if (m.x > 1e-6) {
        conv[0] += m.x * kernels[0u * ks + ki];
        conv[1] += m.x * kernels[1u * ks + ki];
        conv[2] += m.x * kernels[2u * ks + ki];
      }
      // c_in = 1 -> kernels 3,4,5
      if (m.y > 1e-6) {
        conv[3] += m.y * kernels[3u * ks + ki];
        conv[4] += m.y * kernels[4u * ks + ki];
        conv[5] += m.y * kernels[5u * ks + ki];
      }
      // c_in = 2 -> kernels 6,7,8
      if (m.z > 1e-6) {
        conv[6] += m.z * kernels[6u * ks + ki];
        conv[7] += m.z * kernels[7u * ks + ki];
        conv[8] += m.z * kernels[8u * ks + ki];
      }
    }
  }

  let gb = id * GEN_W;
  var u = vec3f(0.0);
  for (var k = 0u; k < K; k++) {
    let h = gen_in[gb + k];
    let mu = gen_in[gb + 9u + k];
    let sig = max(ksigma[k] * p.sigma_scale, 0.015);
    let d = (conv[k] - mu) / sig;
    let g = 2.0 * exp(-0.5 * d * d) - 1.0;
    let cout = k % 3u;
    if (cout == 0u) { u.x += h * g; }
    else if (cout == 1u) { u.y += h * g; }
    else { u.z += h * g; }
  }
  let m0 = mass_in[id];
  aff[id] = vec4f(u, m0.x + m0.y + m0.z);
}

// Pass 2: Compute Flow-Lenia velocity field F^c = (1 - alpha) grad(U^c) - alpha grad(A_tot) + food_pull grad(N)
@compute @workgroup_size(16, 16)
fn pass_flow(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.res || gid.y >= p.res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.res + gid.x;

  // Sobel 3x3 isotropic gradient for smooth rotational symmetry
  let a_tl = aff[idx(x - 1, y - 1)]; let a_t = aff[idx(x, y - 1)]; let a_tr = aff[idx(x + 1, y - 1)];
  let a_l  = aff[idx(x - 1, y)];     let a_c = aff[id];            let a_r  = aff[idx(x + 1, y)];
  let a_bl = aff[idx(x - 1, y + 1)]; let a_b = aff[idx(x, y + 1)]; let a_br = aff[idx(x + 1, y + 1)];

  let gx = ((a_tr - a_tl) + 2.0 * (a_r - a_l) + (a_br - a_bl)) * 0.125;
  let gy = ((a_bl - a_tl) + 2.0 * (a_b - a_t) + (a_br - a_tr)) * 0.125;

  let alpha = clamp(pow(max(a_c.w, 0.0) / p.theta_a, p.n_exp), 0.0, 1.0);
  let ga_raw = vec2f(gx.w, gy.w);
  let grad_a = ga_raw * (1.2 / (1.0 + length(ga_raw)));

  var grad_n = vec2f(0.0);
  if (p.food_pull > 0.0) {
    let n_l = mass_in[idx(x - 1, y)].w; let n_r = mass_in[idx(x + 1, y)].w;
    let n_t = mass_in[idx(x, y - 1)].w; let n_b = mass_in[idx(x, y + 1)].w;
    grad_n = vec2f(n_r - n_l, n_b - n_t) * (0.5 * p.food_pull);
  }

  var f0 = (1.0 - alpha) * vec2f(gx.x, gy.x) - alpha * grad_a + grad_n;
  var f1 = (1.0 - alpha) * vec2f(gx.y, gy.y) - alpha * grad_a + grad_n;
  var f2 = (1.0 - alpha) * vec2f(gx.z, gy.z) - alpha * grad_a + grad_n;

  // Smooth CFL clamp (<= 0.90 cells/tick) so advection is buttery smooth with zero grid streaks
  let max_f = 0.90 / max(p.dt, 1e-4);
  let l0 = length(f0); if (l0 > max_f) { f0 *= max_f / l0; }
  let l1 = length(f1); if (l1 > max_f) { f1 *= max_f / l1; }
  let l2 = length(f2); if (l2 > max_f) { f2 *= max_f / l2; }

  flow[id * 2u]      = vec4f(f0, f1);
  flow[id * 2u + 1u] = vec4f(f2, 0.0, 0.0);
}

// Pass 3: Strictly mass-conserving semi-Lagrangian reintegration + stochastic genome advection + metabolism
@compute @workgroup_size(16, 16)
fn pass_reintegrate(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.res || gid.y >= p.res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.res + gid.x;

  var m_new = vec3f(0.0);
  var w_sum = 0.0;
  var win_id = id;
  var rng = pcg(id * 0x9E3779B9u ^ p.tick * 0x85EBCA77u ^ p.seed * 0xC2B2AE3Du);

  // Exact gather over [-3, +3]^2: every source parcel displaced by <= 2.2 cells overlaps only within radius 3
  for (var dy = -3; dy <= 3; dy++) {
    for (var dx = -3; dx <= 3; dx++) {
      let sid = idx(x + dx, y + dy);
      let ms = mass_in[sid];
      if (ms.x + ms.y + ms.z < 1e-7) { continue; }
      let fl0 = flow[sid * 2u];
      let fl1 = flow[sid * 2u + 1u];

      // Position of advected parcel relative to destination cell (x, y)
      let rel = vec2f(f32(dx), f32(dy));
      let q0 = rel + p.dt * fl0.xy;
      let q1 = rel + p.dt * fl0.zw;
      let q2 = rel + p.dt * fl1.xy;

      // Exact unit-square + tiny sub-pixel diffusion (95% advected parcel + 5% isotropic neighbor blur)
      let w0 = max(0.0, 1.0 - abs(q0.x)) * max(0.0, 1.0 - abs(q0.y));
      let w1 = max(0.0, 1.0 - abs(q1.x)) * max(0.0, 1.0 - abs(q1.y));
      let w2 = max(0.0, 1.0 - abs(q2.x)) * max(0.0, 1.0 - abs(q2.y));

      // Tiny isotropic 3x3 smoothing kernel (sums to 1.0, exact mass conservation, eliminates 1px streaks)
      let d2 = dx * dx + dy * dy;
      var wb = 0.0;
      if (d2 == 0) { wb = 0.80; }
      else if (d2 == 1) { wb = 0.04; }
      else if (d2 == 2) { wb = 0.01; }
      let inc = vec3f(ms.x * (0.90 * w0 + 0.10 * wb), ms.y * (0.90 * w1 + 0.10 * wb), ms.z * (0.90 * w2 + 0.10 * wb));
      let itot = inc.x + inc.y + inc.z;
      if (itot > 1e-7) {
        m_new += inc;
        w_sum += itot;
        // Reservoir sampling: picks source genome with exact probability itot / total_incoming_mass
        rng = pcg(rng);
        let u = f32(rng >> 8u) / 16777216.0;
        if (u * w_sum < itot) { win_id = sid; }
      }
    }
  }

  // Ambient nutrient field N: slow diffusion + regrowth - consumption by matter (creates dark trails behind swimmers!)
  let n_c = mass_in[id].w;
  let n_lap = (mass_in[idx(x - 1, y)].w + mass_in[idx(x + 1, y)].w
             + mass_in[idx(x, y - 1)].w + mass_in[idx(x, y + 1)].w - 4.0 * n_c);
  var n_new = n_c + 0.08 * n_lap + p.food_grow * max(p.food_cap - n_c, 0.0);

  let mtot = m_new.x + m_new.y + m_new.z;
  if (p.food_eat > 0.0 && mtot > 1e-5) {
    let eaten = min(n_new * 0.5, p.food_eat * mtot * n_new);
    n_new -= eaten;
    // Growth from eaten food minus metabolic decay -> swimming foragers grow & split, static blobs slowly starve!
    let scale = max(0.0, 1.0 + (eaten / mtot) - p.mass_decay);
    m_new *= scale;
  } else if (p.mass_decay > 0.0) {
    m_new *= max(0.0, 1.0 - p.mass_decay);
  }
  n_new = clamp(n_new, 0.0, p.food_cap);
  mass_out[id] = vec4f(m_new, n_new);

  // Copy winning genome + occasional mutation in living cells
  let dst_g = id * GEN_W;
  let src_g = win_id * GEN_W;
  let do_mut = (mtot > 0.08) && (rnd(rng ^ 0x51ED2701u) < p.mut_p);
  for (var k = 0u; k < GEN_W; k++) {
    var v = gen_in[src_g + k];
    if (do_mut) {
      let rk = pcg(rng ^ (k * 0x632BE5ABu));
      if (rnd(rk) < 0.25) {
        let delta = (rnd(rk ^ 17u) + rnd(rk ^ 31u) - 1.0) * p.mut_s;
        if (k < 9u) {
          v = clamp(v + delta, -1.6, 1.6);
        } else {
          v = clamp(v + delta * 0.25, 0.06, 0.48);
        }
      }
    }
    gen_out[dst_g + k] = v;
  }
}
