// Neighbour interaction: pairwise particle-life forces + perception gathering.
//
// This pass is deliberately genome-free (affinity rows are cached in the
// particle itself) so the hot loop never touches the 1 KB/genome pool. It
// writes:
//   * accel[i]        — summed pairwise acceleration
//   * perception[2i]  — aggregate "what do I see" vector for the brain pass

@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> cell_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> cell_items: array<u32>;
@group(0) @binding(4) var<storage, read_write> accel: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> perception: array<vec4f>;

// Classic particle-life force curve: repulsive core, tunable mid-range, zero
// beyond the radius.
fn curve(r: f32, a: f32, beta: f32) -> f32 {
  if (r < beta) {
    return r / beta - 1.0;
  }
  if (r < 1.0) {
    return a * (1.0 - abs(2.0 * r - 1.0 - beta) / (1.0 - beta));
  }
  return 0.0;
}

fn safe_dir(v: vec2f) -> vec2f {
  let l = length(v);
  if (l < 1e-8) { return vec2f(0.0, 0.0); }
  return v / l;
}

@compute @workgroup_size(128)
fn interact(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) {
    accel[i] = vec2f(0.0, 0.0);
    perception[i * PERCEPTION_STRIDE] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 1u] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 2u] = vec4f(0.0);
    perception[i * PERCEPTION_STRIDE + 3u] = vec4f(0.0);
    return;
  }

  var acc = vec2f(0.0, 0.0);
  var n = 0.0;
  var d0 = 0.0;
  var d1 = 0.0;
  var d2 = 0.0;
  var d3 = 0.0;
  var align = 0.0;

  let own_dir = safe_dir(pt.vel);

  let c = (pt.pos + vec2f(p.world)) * p.inv_cell;
  let base = vec2i(c);
  let hi = vec2i(i32(p.grid_w) - 1, i32(p.grid_h) - 1);

  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let cc = clamp(base + vec2i(dx, dy), vec2i(0, 0), hi);
      let cell = u32(cc.y) * p.grid_w + u32(cc.x);
      let count = min(atomicLoad(&cell_count[cell]), CELL_CAP);
      let cell_base = cell * CELL_CAP;

      for (var k = 0u; k < count; k++) {
        let j = cell_items[cell_base + k];
        if (j == i) { continue; }
        let o = particles[j];
        if (!is_alive(o)) { continue; }

        let d = o.pos - pt.pos;
        let dist = length(d);
        if (dist >= p.radius || dist < 1e-7) { continue; }

        let r = dist / p.radius;
        let a = pt.attract[o.species];
        acc += (d / dist) * curve(r, a, p.beta);

        n += 1.0;
        switch (o.species) {
          case 0u: { d0 += 1.0; }
          case 1u: { d1 += 1.0; }
          case 2u: { d2 += 1.0; }
          default: { d3 += 1.0; }
        }
        align += dot(safe_dir(o.vel), own_dir);
      }
    }
  }

  // Normalising by neighbour count makes the tuning density-independent: the
  // population grows and shrinks, but the pairwise force stays comparable to
  // the neural steering instead of swamping it.
  accel[i] = acc / (n + 1.0) * p.force_scale;

  let inv = 1.0 / (n + 1.0);
  perception[i * PERCEPTION_STRIDE] = vec4f(n * p.inv_neighbours, d0 * inv, d1 * inv, align * inv);
  perception[i * PERCEPTION_STRIDE + 1u] = vec4f(d2 * inv, d3 * inv, clamp(pt.energy * 0.5, 0.0, 2.0) - 1.0, 1.0);
}

