// Global means of the three phase fields (channels 4..6).
//
// Each aim channel is its own Cahn-Hilliard order parameter, so each lineage can
// have a domain with its own interface. Cahn-Hilliard conserves mass and the
// double well is unstable at φ = 0, so the mean of each field is pinned at zero
// every tick; otherwise the whole arena drifts into one well.

@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;

var<workgroup> part: array<vec4f, 64>;

@compute @workgroup_size(64)
fn sum_phase(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let idx = gid.x;
  var v = vec4f(0.0);
  if (idx < p.field_cells) {
    let base = idx * FIELD_CHANNELS;
    v = vec4f(field[base + 4u], field[base + 5u], field[base + 6u], field[base + 7u]);
  }
  part[lid.x] = v;
  workgroupBarrier();

  var stride = 32u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) {
      part[lid.x] = part[lid.x] + part[lid.x + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (lid.x == 0u) {
    let s = part[0] * PHASE_SUM_SCALE;
    atomicAdd(&acc[0], bitcast<u32>(i32(s.x)));
    atomicAdd(&acc[1], bitcast<u32>(i32(s.y)));
    atomicAdd(&acc[2], bitcast<u32>(i32(s.z)));
    atomicAdd(&acc[3], bitcast<u32>(i32(s.w)));
  }
}
