// Spatial hash: bucket particle slots into a fixed-capacity grid.
//
// A 3x3 cell scan is exact because `cell_size == radius`. Overflow past
// CELL_CAP is dropped rather than resized — with cell_size == radius that only
// happens in severe pile-ups, and dropping is far cheaper than a scan-based
// counting sort. Swap in counting sort when we need strictness at 4M+.

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> cell_count: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_items: array<u32>;

fn cell_of(pos: vec2f) -> u32 {
  let c = (pos + vec2f(p.world)) * p.inv_cell;
  let ci = vec2i(c);
  let hi = vec2i(i32(p.grid_w) - 1, i32(p.grid_h) - 1);
  let cl = clamp(ci, vec2i(0, 0), hi);
  return u32(cl.y) * p.grid_w + u32(cl.x);
}

@compute @workgroup_size(128)
fn build(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  let pt = particles[i];
  if (!is_alive(pt)) { return; }

  let cell = cell_of(pt.pos);
  let slot = atomicAdd(&cell_count[cell], 1u);
  if (slot < CELL_CAP) {
    cell_items[cell * CELL_CAP + slot] = i;
  }
}
