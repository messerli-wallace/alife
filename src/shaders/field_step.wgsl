// Field step: diffusion + decay + regrowth, then fold in last tick's deltas.
//
// One pass over the grid, ping-ponged through a scratch buffer. Diffusion is a
// 5-point Laplacian with clamped (zero-flux) borders, so chemicals do not
// "leak" out of the arena.
//
// The 4th channel is habitat fertility rather than a chemical: it is laid down
// once at init, never decays, never diffuses, and only scales how fast food
// regrows. That is what makes the world have niches instead of one uniform
// pasture — and it rides for free in a channel the chemistry was not using.
//
// The deltas themselves are accumulated by the particle pass with fixed-point
// atomics — floats have no atomic add, and a per-cell spinlock would be far
// more expensive than the rounding error this costs.

@group(0) @binding(1) var<storage, read> field_in: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> field_out: array<vec4f>;
@group(0) @binding(3) var<storage, read> delta: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> population: array<atomic<u32>>;

fn fixed(u: u32) -> f32 {
  return f32(bitcast<i32>(u)) * FIX_INV;
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= p.field_cells) { return; }

  let res = i32(p.field_res);
  let x = i32(idx) % res;
  let y = i32(idx) / res;
  let cx = u32(x);
  let cy = u32(y);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, res - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, res - 1));

  let row = cy * p.field_res;
  let c = field_in[idx];
  let horizontal = field_in[row + xm] + field_in[row + xp];
  let vertical = field_in[ym * p.field_res + cx] + field_in[yp * p.field_res + cx];
  let lap = (horizontal + vertical) - 4.0 * c;

  // Diffusion coefficients are clamped to the 5-point stability bound (0.25).
  let df = clamp(p.diffusion_food * p.dt, 0.0, 0.24);
  let ds = clamp(p.diffusion_signal * p.dt, 0.0, 0.24);
  let dt_ = clamp(p.diffusion_toxin * p.dt, 0.0, 0.24);

  var out = vec4f(0.0);
  out.x = c.x + df * lap.x;
  out.y = c.y + ds * lap.y;
  out.z = c.z + dt_ * lap.z;

  out.x *= 1.0 - p.decay_food * p.dt;
  out.y *= 1.0 - p.decay_signal * p.dt;
  out.z *= 1.0 - p.decay_toxin * p.dt;

  // Sunlight: food regrows everywhere, at a rate set by the cell's fertility
  // (the 4th channel — habitat quality, never modified by chemistry).
  // Biomass feedback: supply scales with how full the world is. Without it a
  // dense body eats its patch and stops growing before it can close into a
  // shell; with it, density can hold at capacity without anyone starving.
  let fill = f32(atomicLoad(&population[0])) / max(f32(p.max_slots), 1.0);
  let supply = p.sun_rate * c.w * (1.0 + p.biomass * fill);
  out.x = min(out.x + supply * p.dt, p.food_max);
  out.w = c.w;

  // Deposits and grazing from the previous tick.
  let base = idx * 4u;
  out.x += fixed(atomicLoad(&delta[base]));
  out.y += fixed(atomicLoad(&delta[base + 1u]));
  out.z += fixed(atomicLoad(&delta[base + 2u]));

  field_out[idx] = max(out, vec4f(0.0));
}

