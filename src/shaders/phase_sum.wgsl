// Global mean of the phase field.
//
// Cahn-Hilliard conserves mass, and the double well is unstable at φ = 0, so
// pinning the mean at zero is what lets the field separate into ±domains instead
// of drifting uniformly into one well. That needs the mean on the GPU every
// tick, which is what this reduction provides: one workgroup-local tree per
// block, then a single fixed-point atomic per block.
//
// The sum is accumulated at PHASE_SUM_SCALE to keep it inside an i32. With
// ~700k cells and |φ| ≤ 0.6 the worst case is 0.6 * 700k * 1024 ≈ 4.3e8, well
// inside 2.1e9.

@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<u32>>;

var<workgroup> part: array<f32, 64>;

@compute @workgroup_size(64)
fn sum_phase(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let idx = gid.x;
  var v = 0.0;
  if (idx < p.field_cells) {
    v = field[idx * FIELD_CHANNELS + CH_PHASE];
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
    atomicAdd(&acc[0], bitcast<u32>(i32(part[0] * PHASE_SUM_SCALE)));
  }
}
