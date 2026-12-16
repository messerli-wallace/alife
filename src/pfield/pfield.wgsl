// Pure Particle-Over-Field Physics & Chemistry Engine (`alife pfield`)
// ZERO direct particle-particle forces, ZERO spring bonds, ZERO spatial hash, ZERO Eulerian mass advection.
// 100% continuous particles interacting EXCLUSIVELY via a 16-channel toroidal PDE field:
//   ch 0:     Ambient Food / Sunlight (uniform regrowth; eaten wakes carve dark moats & drive chemotaxis)
//   ch 1:     Short-range crowding/pressure field (L ~ 1.6 sq -> field-mediated incompressible volume)
//   ch 2..7:  6 crisp solid-tissue morphogen channels (L ~ 2.2 sq -> solid concrete flesh & rings)
//   ch 8..13: 6 medium-long signal/chase/flee/lytic-toxin channels (L ~ 4.8 sq -> RPS predation & swimming fishes)
//   ch 14:    Long-range Turing size-limiter / inter-organism spacing channel (L ~ 7.5 sq)
//   ch 15:    Corpse / Lysed Biomass Nutrient in pred_mode (L ~ 2.2 sq), or exclusion moat in seeded mode
//
// Modes (via p.mode_flags):
//   bit 0 (1u): random_mode — 100% de-novo evolution from random genomes, NO hardcoded carpet class, universal physics!
//   bit 1 (2u): use_rnn     — evolvable-shape per-particle RNN (active_h in 0..12 units, evolvable recurrence gate 0..1,
//                             per-unit metabolic brain_cost -> natural diversity from 0-unit calm carpet to 12-unit hunters!)
//   bit 2 (4u): pred_mode   — pure-field RPS lytic predation (mutually exclusive single-toxin immunity -> breaks monocultures;
//                             lysed energy pours into rich ch 15 Corpse Biomass; ONLY RNN controls ch 8..15 steering & toxin gating!)
//   bit 3 (8u): knockout    — ablation probe: zeros RNN outputs to measure whether evolved brains are load-bearing!

const F: u32 = 16u;       // 16 PDE field channels
const M_CH: u32 = 14u;    // channels 2..15 are morphogen/chemistry channels
const GEN_W: u32 = 48u;
// Genome layout (48 f32 per particle):
//   0..13:  emit[14]  - simultaneous multi-channel emission rates (>= 0) on ch 2..15
//   14..27: w[14]     - signed non-reciprocal interaction weights [-2.5, +2.5] on ch 2..15
//   28..41: mu[14]    - Goldilocks optimal concentration on ch 2..15 (> 0.05 = non-monotonic bell peak; <= 0.05 = chase/flee)
//   42:     sig_g     - Goldilocks bell width (0.20..1.4)
//   43:     food_pull - chemotaxis toward fresh food ch 0 (0.0..1.5)
//   44:     press_k   - sensitivity to field crowding pressure ch 1 (0.5..2.8)
//   45:     mobility  - heritable active mobility scale (0.05..1.5)
//   46:     hue       - heritable lineage color hue [0, 1)
//   47:     in seeded mode: is_carpet (>0.5); in random_mode: evolvable active RNN hidden units active_h in [0.0, 12.0]!

// Per-particle evolvable-shape RNN layout (up to 12 recurrent hidden units, 18 inputs -> 28 dynamic outputs + 1 rec_gate)
const RNN_H: u32 = 12u;
const RNN_IN: u32 = 18u;   // 16 field channels + energy + speed
const RNN_OUT: u32 = 28u;  // 14 emit gates + 14 signed dynamic force modulators
const RNN_OFF_REC: u32 = RNN_H * RNN_IN;                        // 216
const RNN_OFF_BH: u32 = RNN_OFF_REC + RNN_H * RNN_H;            // 360
const RNN_OFF_WOUT: u32 = RNN_OFF_BH + RNN_H;                   // 372
const RNN_OFF_BOUT: u32 = RNN_OFF_WOUT + RNN_OUT * RNN_H;       // 708
const RNN_OFF_RG: u32 = RNN_OFF_BOUT + RNN_OUT;                 // 736 (evolvable recurrence gate logit!)
const RNN_W: u32 = RNN_OFF_RG + 1u;                             // 737 f32 per particle

const FIX: f32 = 4096.0;
const INV_FIX: f32 = 1.0 / 4096.0;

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
  diff: array<vec4f, 4>,   // 16 per-channel diffusion rates
  decay: array<vec4f, 4>,  // 16 per-channel decay rates
};

struct Particle {
  pos: vec2f,     // continuous [0, res)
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
@group(0) @binding(4) var<storage, read> field: array<f32>;         // res*res*F
@group(0) @binding(5) var<storage, read_write> field_next: array<f32>;
@group(0) @binding(6) var<storage, read_write> delta: array<atomic<i32>>; // res*res*F
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>; // [0]=alive, [1]=born, [2]=died, [3]=cursor
@group(0) @binding(8) var<storage, read_write> rnn_w: array<f32>;   // n_max * RNN_W (or tiny dummy when use_rnn==0)
@group(0) @binding(9) var<storage, read_write> rnn_h: array<f32>;   // n_max * RNN_H

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(v: u32) -> f32 { return f32(pcg(v) >> 8u) / 16777216.0; }
fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -12.0, 12.0))); }

fn wrap_i(a: i32, r: i32) -> u32 {
  var x = a % r;
  if (x < 0) { x += r; }
  return u32(x);
}
fn cidx(x: i32, y: i32) -> u32 {
  let r = i32(p.res);
  return wrap_i(y, r) * p.res + wrap_i(x, r);
}
fn wrap_pos(v: vec2f) -> vec2f {
  let r = f32(p.res);
  var out = v;
  if (out.x < 0.0) { out.x += r; }
  if (out.x >= r) { out.x -= r; }
  if (out.y < 0.0) { out.y += r; }
  if (out.y >= r) { out.y -= r; }
  return out;
}

fn diff_of(c: u32) -> f32 { return p.diff[c / 4u][c % 4u]; }
fn decay_of(c: u32) -> f32 { return p.decay[c / 4u][c % 4u]; }

fn sample(g: vec2f, c: u32) -> f32 {
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let a = field[cidx(i.x, i.y) * F + c];
  let b = field[cidx(i.x + 1, i.y) * F + c];
  let d = field[cidx(i.x, i.y + 1) * F + c];
  let e = field[cidx(i.x + 1, i.y + 1) * F + c];
  return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

// 8-point rotationally isotropic gradient at radius r (zero Cartesian grid artifacts)
fn grad8(g: vec2f, c: u32, r: f32) -> vec2f {
  let r7 = r * 0.70710678;
  let gx = (sample(g + vec2f(r, 0.0), c) - sample(g - vec2f(r, 0.0), c))
         + 0.70710678 * (sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c)
                       + sample(g + vec2f(r7, -r7), c) - sample(g - vec2f(r7, -r7), c));
  let gy = (sample(g + vec2f(0.0, r), c) - sample(g - vec2f(0.0, r), c))
         + 0.70710678 * (sample(g + vec2f(r7, r7), c) - sample(g - vec2f(r7, r7), c)
                       - sample(g + vec2f(r7, -r7), c) + sample(g - vec2f(r7, -r7), c));
  return vec2f(gx, gy) / (4.0 * r);
}

// Smooth bilinear splat into atomic field delta (exact adjoint of bilinear sample!)
fn splat(g: vec2f, c: u32, amt: f32) {
  if (abs(amt) < 1e-6) { return; }
  let i = vec2i(floor(g));
  let f = g - floor(g);
  let w00 = (1.0 - f.x) * (1.0 - f.y);
  let w10 = f.x * (1.0 - f.y);
  let w01 = (1.0 - f.x) * f.y;
  let w11 = f.x * f.y;
  let q00 = i32(round(amt * w00 * FIX));
  let q10 = i32(round(amt * w10 * FIX));
  let q01 = i32(round(amt * w01 * FIX));
  let q11 = i32(round(amt * w11 * FIX));
  if (q00 != 0) { atomicAdd(&delta[cidx(i.x, i.y) * F + c], q00); }
  if (q10 != 0) { atomicAdd(&delta[cidx(i.x + 1, i.y) * F + c], q10); }
  if (q01 != 0) { atomicAdd(&delta[cidx(i.x, i.y + 1) * F + c], q01); }
  if (q11 != 0) { atomicAdd(&delta[cidx(i.x + 1, i.y + 1) * F + c], q11); }
}

// Compute initial chemistry-projected hue for spawned newcomers
fn chem_hue(gb: u32) -> f32 {
  var px = 0.0;
  var py = 0.0;
  for (var m = 0u; m < M_CH; m++) {
    let ang = f32(m) * 2.3999632 + 0.5;
    let sig_m = 2.2 * gen[gb + m] + 0.45 * gen[gb + 14u + m];
    px += cos(ang) * sig_m;
    py += sin(ang) * sig_m;
  }
  return fract(atan2(py, px) / 6.2831853 + 1.0);
}

// Pass 1: Particle step (100% field-only sensing, evolvable-shape RNN brain, forces, RPS lysis, metabolism)
@compute @workgroup_size(128)
fn pass_step(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var me = pt[i];
  if (me.alive == 0u) {
    pt_next[i] = me;
    return;
  }

  let random_mode = (p.mode_flags & 1u) != 0u;
  let use_rnn = (p.mode_flags & 2u) != 0u;
  let pred_mode = (p.mode_flags & 4u) != 0u;
  let knockout = (p.mode_flags & 8u) != 0u;

  let gb = i * GEN_W;
  let g = me.pos;
  let sig_g = max(gen[gb + 42u], 0.14);
  let food_pull = gen[gb + 43u];
  let press_k = gen[gb + 44u];
  let mobility = gen[gb + 45u];
  let is_carpet = !random_mode && (gen[gb + 47u] > 0.5);

  // Evolvable active hidden unit count (0..RNN_H): allows calm carpets to shed neurons (0..2)
  // while active predators, prey, and composite swimmers grow larger recurrent brains (6..12)!
  let h_act = select(RNN_H, min(u32(round(clamp(gen[gb + 47u], 0.0, f32(RNN_H)))), RNN_H), random_mode);

  // Sample all 16 local field concentrations once
  var u_loc: array<f32, 16>;
  for (var c = 0u; c < F; c++) {
    u_loc[c] = sample(g, c);
  }

  // Optional evolvable-shape per-particle Recurrent Neural Network brain
  var rnn_em: array<f32, 14>;
  var rnn_fm: array<f32, 14>;
  if (use_rnn && !knockout) {
    let wb = i * RNN_W;
    let hb = i * RNN_H;
    let rec_g = sigm(rnn_w[wb + RNN_OFF_RG]); // evolvable recurrence gate [0, 1]
    var x_in: array<f32, 18>;
    for (var c = 0u; c < F; c++) {
      x_in[c] = tanh(u_loc[c] * 0.70);
    }
    x_in[16] = clamp(me.energy / p.div_e, 0.0, 1.5) - 0.5;
    x_in[17] = tanh(length(me.vel) * 3.0);

    var h_old: array<f32, 12>;
    for (var j = 0u; j < RNN_H; j++) {
      h_old[j] = select(0.0, rnn_h[hb + j] * rec_g, j < h_act);
    }
    var h_new: array<f32, 12>;
    for (var j = 0u; j < RNN_H; j++) {
      if (j < h_act) {
        var acc = rnn_w[wb + RNN_OFF_BH + j];
        let row_in = wb + j * RNN_IN;
        for (var k = 0u; k < RNN_IN; k++) {
          acc += rnn_w[row_in + k] * x_in[k];
        }
        let row_rec = wb + RNN_OFF_REC + j * RNN_H;
        for (var k = 0u; k < h_act; k++) {
          acc += rnn_w[row_rec + k] * h_old[k];
        }
        let hj = tanh(acc);
        h_new[j] = hj;
        rnn_h[hb + j] = hj;
      } else {
        h_new[j] = 0.0;
        rnn_h[hb + j] = 0.0;
      }
    }
    for (var m = 0u; m < M_CH; m++) {
      var oe = rnn_w[wb + RNN_OFF_BOUT + m];
      let row_e = wb + RNN_OFF_WOUT + m * RNN_H;
      var ofm = rnn_w[wb + RNN_OFF_BOUT + M_CH + m];
      let row_f = wb + RNN_OFF_WOUT + (M_CH + m) * RNN_H;
      for (var j = 0u; j < h_act; j++) {
        let hj = h_new[j];
        oe += rnn_w[row_e + j] * hj;
        ofm += rnn_w[row_f + j] * hj;
      }
      // If h_act == 0, outputs reduce cleanly to zero dynamic force / baseline emission
      if (h_act == 0u) {
        rnn_em[m] = select(1.0, 0.0, pred_mode && m >= 6u);
        rnn_fm[m] = 0.0;
      } else {
        rnn_em[m] = select(0.1 + 1.7 * sigm(oe), 2.0 * max(sigm(oe) - 0.18, 0.0) / 0.82, pred_mode && m >= 6u);
        rnn_fm[m] = select(1.6, 2.4, pred_mode) * tanh(ofm);
      }
    }
  } else {
    for (var m = 0u; m < M_CH; m++) {
      rnn_em[m] = select(1.0, 0.0, pred_mode && m >= 6u && knockout);
      rnn_fm[m] = 0.0;
    }
  }

  // 1. Field-mediated short-range incompressible crowding pressure (Channel 1, L ~ 1.6)
  let rho = u_loc[1];
  let g_rho = grad8(g, 1u, 1.4);
  let r0 = select(p.rho_0, 0.25, is_carpet);
  let excess = max(rho - r0, 0.0);
  var f_tot = -press_k * excess * g_rho / (0.28 + length(g_rho));

  // Rock-paper-scissors mutually exclusive toxin immunity (pred_mode):
  // Immunity requires BOTH specializing in a single toxin channel `immune_m` AND having an active brain/secretion
  // (`h_act > 0` and `rnn_em[immune_m] > 0.15`), so brainless 0-unit carpets are real grazeable prey!
  var immune_m = 99u;
  if (pred_mode) {
    var best_t = 0.10;
    for (var tm = 6u; tm < 12u; tm++) {
      let tv = gen[gb + tm];
      if (tv > best_t) {
        best_t = tv;
        immune_m = tm;
      }
    }
    if (use_rnn && (h_act == 0u || (immune_m < 12u && rnn_em[immune_m] < 0.15))) {
      immune_m = 99u;
    }
  }

  // 2. Multi-channel non-monotonic Goldilocks + non-reciprocal chase/flee forces (Channels 2..15)
  var gold_bonus = 0.0;
  var gold_cnt = 0.0;
  var chem_eat = 0.0;
  var lysis_dmg = 0.0;
  var emit_tot = 0.0;
  var toxin_emit = 0.0;

  for (var m = 0u; m < M_CH; m++) {
    let c = m + 2u;
    // In pred_mode + use_rnn, static genome w_base is zeroed on signal/toxin/corpse channels (m >= 6),
    // so ONLY the Recurrent Neural Network can chase prey, flee toxins, and harvest corpse biomass!
    let wc_base = select(gen[gb + 14u + m], 0.0, pred_mode && use_rnn && m >= 6u);
    let wc = select(wc_base, clamp(wc_base + rnn_fm[m], -2.6, 2.6), use_rnn);
    let muc = select(gen[gb + 28u + m], 0.0, pred_mode && m >= 6u);
    // In pred_mode:
    //   - ch 15 (m == 13) is pure Corpse Biomass (released only by lysis/death, never emitted directly)
    //   - ch 8..13 (m in 6..12): a particle only secretes its single specialist toxin `immune_m` (gated by RNN!)
    var emc = gen[gb + m] * rnn_em[m];
    if (pred_mode) {
      if (m == 13u) {
        emc = 0.0;
      } else if (m >= 6u && m < 12u && m != immune_m) {
        emc = 0.0;
      }
    }

    if (emc > 0.015) {
      splat(g, c, emc);
      emit_tot += emc;
      if (pred_mode && m >= 6u && m < 12u) { toxin_emit += emc; }
    }

    let u = u_loc[c];
    if (u < 1e-4) { continue; }

    if (abs(wc) >= 0.03) {
      let r_s = select(select(3.0, 1.8, c < 8u), 2.2, c >= 14u);
      let gu = grad8(g, c, r_s);
      let gl = length(gu);
      if (gl > 1e-6) {
        if (muc > 0.05) {
          // Non-monotonic Goldilocks potential -> concrete solid flesh & crisp membranes!
          let du = u - muc;
          let inv_s2 = 1.0 / (sig_g * sig_g);
          let bell = exp(-0.5 * du * du * inv_s2);
          let sign_f = clamp(-du * inv_s2 * (0.25 + 0.75 * bell), -2.5, 2.5);
          f_tot += wc * sign_f * gu / (0.15 + gl);
          if (wc > 0.15) {
            gold_bonus += bell;
            gold_cnt += 1.0;
          }
        } else {
          // Non-reciprocal chase/flee + thresholded Turing size cap on ch 14
          var pres = tanh(u / 0.18);
          if (c == 14u) {
            pres = tanh(max(u - 1.35, 0.0) / 0.85);
          }
          f_tot += wc * pres * gu / (0.12 + gl);
        }
      }
    }

    if (pred_mode) {
      // Strong proximity lysis: concentrated predator toxin clouds rapidly lyse foreign prey,
      // carving crisp pitch-black moats right through calm carpets and pouring rich biomass into ch 15!
      if (m >= 6u && m < 12u && m != immune_m && u > 0.14) {
        let dmg = min(me.energy * 0.22, 0.022 * tanh((u - 0.14) / 0.35));
        lysis_dmg += dmg;
      }
    } else if (random_mode) {
      if (gen[gb + m] < 0.04 && wc > 0.35) {
        let take_c = min(u * 0.015, 0.0014 * wc * tanh(u / 1.0));
        chem_eat += take_c;
        splat(g, c, -take_c * 2.0);
      }
    } else if (!is_carpet && gen[gb + m] < 0.05 && wc > 0.45) {
      let take_c = min(u * 0.015, 0.0022 * wc * tanh(u / 1.2));
      chem_eat += take_c;
    }
  }

  // Deposit lysed prey biomass directly into Channel 15 (Corpse Biomass) and let hunters harvest it!
  if (pred_mode) {
    if (lysis_dmg > 1e-5) {
      splat(g, 15u, lysis_dmg * 4.5);
    }
    let u_corpse = u_loc[15];
    if (u_corpse > 1e-4) {
      // Rich corpse nutrient strongly rewards active mobile hunters & scavengers!
      let bite_take = min(u_corpse * 0.40, 0.16 * u_corpse / (1.0 + 0.20 * rho));
      if (bite_take > 1e-5) {
        chem_eat += bite_take;
        splat(g, 15u, -bite_take * 1.15);
      }
    }
  }

  // 3. Ambient food chemotaxis (Channel 0)
  let food_here = u_loc[0];
  if (food_pull > 0.02) {
    let gf = grad8(g, 0u, 3.0);
    f_tot += food_pull * gf / (0.08 + length(gf));
  }

  // Deposit body presence into short-range crowding Channel 1
  splat(g, 1u, select(1.0, 0.65, is_carpet));

  let fl = length(f_tot);
  if (fl > 4.0) { f_tot *= 4.0 / fl; }

  // Overdamped low-Reynolds viscous motion ("swimming in honey") + energy-gated mobility
  let ef = clamp(me.energy / p.div_e, 0.0, 1.0);
  let mg = select(mobility * (0.10 + 0.90 * ef * ef), mobility, is_carpet);
  let drag_i = select(p.drag, min(p.drag + 0.18, 0.90), is_carpet);
  let v_new = me.vel * (1.0 - drag_i) + f_tot * (p.dt * mg);
  let pos_new = wrap_pos(me.pos + v_new);

  // Metabolism:
  var eat0 = 0.0;
  var upk = p.upkeep;
  if (pred_mode) {
    // Strong Goldilocks tissue advantage (concrete ch 2..7 bodies digest up to 12x better than solitary dust!)
    // while keeping calm low-density carpets viable at low cost -> concrete multi-species bodies + predators!
    let g_eff = select(0.22, 0.18 + 2.55 * (gold_bonus / gold_cnt), gold_cnt > 0.0);
    eat0 = min(food_here * 0.25, p.food_eat * food_here * g_eff / (1.0 + 0.32 * rho));
    if (eat0 > 1e-6) {
      splat(pos_new, 0u, -eat0);
    }
    upk = p.upkeep * (0.36 + 0.62 * mobility + 0.10 * emit_tot + 0.28 * toxin_emit)
        + p.brain_cost * f32(h_act);
  } else if (random_mode) {
    let g_eff = select(0.38, 0.32 + 2.15 * (gold_bonus / gold_cnt), gold_cnt > 0.0);
    eat0 = min(food_here * 0.25, p.food_eat * food_here * g_eff / (1.0 + 0.35 * rho));
    if (eat0 > 1e-6) {
      splat(pos_new, 0u, -eat0);
    }
    upk = p.upkeep * (0.45 + 0.85 * mobility + 0.16 * emit_tot) + p.brain_cost * f32(h_act);
  } else if (is_carpet) {
    eat0 = 0.0060 / (1.0 + 10.0 * rho * rho);
    upk = 0.0020;
  } else {
    let g_eff = select(0.55, 0.40 + 1.55 * (gold_bonus / gold_cnt), gold_cnt > 0.0);
    eat0 = min(food_here * 0.25, p.food_eat * food_here * g_eff / (1.0 + 0.22 * rho));
    if (eat0 > 1e-6) {
      splat(pos_new, 0u, -eat0);
    }
    upk = p.upkeep * (0.65 + 0.45 * mobility);
  }

  let spd2 = dot(v_new, v_new);
  var e_new = me.energy + eat0 + chem_eat - upk - lysis_dmg - 0.003 * spd2;
  e_new = min(e_new, p.div_e * 1.45);

  me.pos = pos_new;
  me.vel = v_new;
  me.energy = e_new;
  me.age += 1u;

  let max_age = select(4500u, 9000u, is_carpet);
  if (e_new <= 0.0 || me.age > max_age) {
    if (pred_mode) {
      splat(pos_new, 15u, 0.45 + max(me.energy, 0.0) * 0.6);
    }
    me.alive = 0u;
    me.energy = 0.0;
    atomicAdd(&stats[2], 1u);
  } else {
    atomicAdd(&stats[0], 1u);
  }
  pt_next[i] = me;
}

// Pass 2: Division with mutation (including evolvable NN shape active_h & recurrence gate!)
@compute @workgroup_size(128)
fn pass_divide(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.n_max) { return; }
  var me = pt_next[i];
  if (me.alive == 0u || me.energy < p.div_e) { return; }

  let random_mode = (p.mode_flags & 1u) != 0u;
  let use_rnn = (p.mode_flags & 2u) != 0u;

  let start = atomicAdd(&stats[3], 13u) % p.n_max;
  var child = 0xFFFFFFFFu;
  for (var k = 0u; k < 24u; k++) {
    let cand = (start + k * 197u) % p.n_max;
    if (pt_next[cand].alive == 0u && pt[cand].alive == 0u) {
      child = cand;
      break;
    }
  }
  if (child == 0xFFFFFFFFu) { return; }

  let rng = pcg(i * 0x9E3779B9u ^ p.tick * 0x85EBCA77u ^ p.seed);
  let ang = rnd(rng) * 6.2831853;
  me.energy *= 0.48;
  pt_next[i] = me;

  var ch: Particle;
  ch.pos = wrap_pos(me.pos + vec2f(cos(ang), sin(ang)) * 1.2);
  ch.vel = me.vel;
  ch.energy = me.energy;
  ch.hue = fract(me.hue + (rnd(rng ^ 17u) - 0.5) * 0.022 + 1.0);
  ch.alive = 1u;
  ch.age = 0u;

  let pg = i * GEN_W;
  let cg = child * GEN_W;
  for (var k = 0u; k < GEN_W; k++) {
    var v = gen[pg + k];
    if (k == 46u) {
      v = ch.hue;
    } else if (k == 47u) {
      // In random_mode, gen[47] is evolvable RNN width active_h in [0, RNN_H]!
      if (random_mode && use_rnn) {
        let rk = pcg(rng ^ 0x51ED2701u);
        if (rnd(rk) < 0.16) {
          let step = select(-1.0, 1.0, rnd(rk ^ 9u) > 0.5);
          v = clamp(v + step, 0.0, f32(RNN_H));
        }
      }
    } else {
      let rk = pcg(rng ^ (k * 0x632BE5ABu));
      if (rnd(rk) < select(0.15, 0.22, random_mode)) {
        let d = (rnd(rk ^ 7u) + rnd(rk ^ 19u) - 1.0) * p.mut_s;
        if (k < 14u) {
          if (random_mode) {
            if (v <= 0.01) {
              if (rnd(rk ^ 31u) < 0.14) { v = 0.15 + 0.45 * rnd(rk ^ 43u); }
            } else {
              v = v + d * 0.55;
              if (v < 0.04) { v = 0.0; } else { v = min(v, 1.1); }
            }
          } else if (v > 0.01) {
            v = clamp(v + d * 0.35, 0.05, 1.2);
          }
        } else if (k < 28u) {
          if (random_mode) {
            if (abs(v) < 0.05) {
              if (rnd(rk ^ 53u) < 0.22) { v = (rnd(rk ^ 61u) * 2.0 - 1.0) * 1.6; }
            } else {
              v = clamp(v + d * 1.2, -2.5, 2.5);
              if (abs(v) < 0.04) { v = 0.0; }
            }
          } else if (abs(v) > 0.05) {
            v = clamp(v + d * 0.6, -2.5, 2.5);
          }
        } else if (k < 42u) {
          if (random_mode) {
            if (v <= 0.05) {
              if (rnd(rk ^ 71u) < 0.18) { v = 0.4 + 2.6 * rnd(rk ^ 79u); }
            } else {
              v = v + d * 0.9;
              if (v < 0.15) { v = 0.0; } else { v = min(v, 4.2); }
            }
          } else if (v > 0.05) {
            v = clamp(v + d * 0.4, 0.25, 4.5);
          }
        } else if (k == 42u) { v = clamp(v + d * 0.25, 0.20, 1.4); }
        else if (k == 43u) { v = clamp(v + d * 0.30, 0.0, 1.5); }
        else if (k == 44u) { v = clamp(v + d * 0.30, 0.5, 2.8); }
        else if (k == 45u) { v = clamp(v + d * 0.25, 0.05, 1.5); }
      }
    }
    gen[cg + k] = v;
  }

  if (random_mode) {
    gen[cg + 46u] = ch.hue;
  }
  pt_next[child] = ch;

  // Inherit + mutate RNN weights & recurrence gate!
  if (use_rnn) {
    let pw = i * RNN_W;
    let cw = child * RNN_W;
    for (var w = 0u; w < RNN_W; w++) {
      var val = rnn_w[pw + w];
      let rw = pcg(rng ^ (w * 0x27D4EB2Fu + 0x91u));
      if (rnd(rw) < 0.12) {
        val = clamp(val + (rnd(rw ^ 11u) + rnd(rw ^ 23u) - 1.0) * p.mut_s * 1.4, -3.5, 3.5);
      }
      rnn_w[cw + w] = val;
    }
    let chb = child * RNN_H;
    for (var j = 0u; j < RNN_H; j++) { rnn_h[chb + j] = 0.0; }
  }

  atomicAdd(&stats[1], 1u);
}

// Pass 2b: Open-ended random newcomer rain into empty slots (de-novo mode only, p.spawn_n > 0)
@compute @workgroup_size(64)
fn pass_spawn(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= p.spawn_n) { return; }
  let rng = pcg(k * 0x9E3779B9u ^ p.tick * 0xC2B2AE3Du ^ p.seed * 0x517CC1B7u);
  let start = pcg(rng ^ 0x13u) % p.n_max;
  var slot = 0xFFFFFFFFu;
  for (var t = 0u; t < 16u; t++) {
    let cand = (start + t * 251u) % p.n_max;
    if (pt_next[cand].alive == 0u && pt[cand].alive == 0u) {
      slot = cand;
      break;
    }
  }
  if (slot == 0xFFFFFFFFu) { return; }

  let use_rnn = (p.mode_flags & 2u) != 0u;
  let gb = slot * GEN_W;

  for (var m = 0u; m < M_CH; m++) {
    let rm = pcg(rng ^ (m * 0x85EBCA77u + 1u));
    gen[gb + m] = select(0.0, 0.15 + 0.50 * rnd(rm ^ 3u), rnd(rm) < 0.22);
    gen[gb + 14u + m] = select(0.0, (rnd(rm ^ 7u) * 2.0 - 1.0) * 2.2, rnd(rm ^ 5u) < 0.45);
    gen[gb + 28u + m] = select(0.0, 0.45 + 2.6 * rnd(rm ^ 13u), rnd(rm ^ 11u) < 0.50 && gen[gb + 14u + m] > 0.1);
  }
  gen[gb + 42u] = 0.30 + 0.80 * rnd(rng ^ 101u);
  gen[gb + 43u] = 0.05 + 1.15 * rnd(rng ^ 103u);
  gen[gb + 44u] = 0.80 + 1.50 * rnd(rng ^ 107u);
  gen[gb + 45u] = 0.06 + 1.35 * rnd(rng ^ 109u);
  let hue = chem_hue(gb);
  gen[gb + 46u] = hue;
  // Spawn across the full NN-width spectrum [0..RNN_H] so evolution discovers varied brain sizes immediately!
  gen[gb + 47u] = select(0.0, floor(rnd(rng ^ 113u) * f32(RNN_H + 1u)), use_rnn);

  if (use_rnn) {
    let wb = slot * RNN_W;
    for (var w = 0u; w < RNN_W; w++) {
      let rw = pcg(rng ^ (w * 0x27D4EB2Fu + 0x55u));
      rnn_w[wb + w] = (rnd(rw) * 2.0 - 1.0) * 0.55;
    }
    let hb = slot * RNN_H;
    for (var j = 0u; j < RNN_H; j++) { rnn_h[hb + j] = 0.0; }
  }

  var np: Particle;
  np.pos = vec2f(rnd(rng ^ 1u) * f32(p.res), rnd(rng ^ 2u) * f32(p.res));
  np.vel = vec2f(0.0, 0.0);
  np.energy = 0.65;
  np.hue = hue;
  np.alive = 1u;
  np.age = 0u;
  pt_next[slot] = np;
}

// Pass 3: Field update (apply splatted particle deposits/removals + decay + ambient food regrowth)
@compute @workgroup_size(16, 16)
fn pass_field_update(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.res || gid.y >= p.res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.res + gid.x;
  let base = id * F;

  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let d0 = cidx(x - 1, y - 1) * F;
  let d1 = cidx(x + 1, y - 1) * F;
  let d2 = cidx(x - 1, y + 1) * F;
  let d3 = cidx(x + 1, y + 1) * F;

  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    let lap9 = (4.0 * (field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c])
              + (field[d0 + c] + field[d1 + c] + field[d2 + c] + field[d3 + c])
              - 20.0 * v) * 0.2;
    let dep = f32(atomicLoad(&delta[base + c])) * INV_FIX;
    var out = v + diff_of(c) * lap9 - decay_of(c) * v + dep;
    if (c == 0u) {
      out += p.food_grow * max(1.0 - v, 0.0);
      out = clamp(out, 0.0, 1.0);
    } else {
      out = clamp(out, 0.0, 12.0);
    }
    field_next[base + c] = out;
  }
}

// Pass 4: Extra isotropic 9-point diffusion substeps
@compute @workgroup_size(16, 16)
fn pass_field_diffuse(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= p.res || gid.y >= p.res) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let id = gid.y * p.res + gid.x;
  let base = id * F;

  let n0 = cidx(x - 1, y) * F;
  let n1 = cidx(x + 1, y) * F;
  let n2 = cidx(x, y - 1) * F;
  let n3 = cidx(x, y + 1) * F;
  let d0 = cidx(x - 1, y - 1) * F;
  let d1 = cidx(x + 1, y - 1) * F;
  let d2 = cidx(x - 1, y + 1) * F;
  let d3 = cidx(x + 1, y + 1) * F;

  for (var c = 0u; c < F; c++) {
    let v = field[base + c];
    let lap9 = (4.0 * (field[n0 + c] + field[n1 + c] + field[n2 + c] + field[n3 + c])
              + (field[d0 + c] + field[d1 + c] + field[d2 + c] + field[d3 + c])
              - 20.0 * v) * 0.2;
    field_next[base + c] = max(v + diff_of(c) * lap9, 0.0);
  }
}
