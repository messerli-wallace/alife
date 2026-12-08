// Field sensing: smell the local chemistry, eat, and emit.
//
// This is where energy income now comes from. A creature strips food from its
// cell at a bounded rate — bounded by both its own metabolism and by what is
// actually there — and follows the food gradient. Crowding is no longer a
// penalty term; it is simply what happens when everyone eats the same cell.
//
// Deposits and bites are written to the delta buffer and applied on the next
// field step. One tick of latency is invisible, and it keeps the field itself
// free of atomics.

@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> field: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> delta: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> accel: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> perception: array<vec4f>;
@group(0) @binding(6) var<storage, read> intent: array<vec4f>;

@compute @workgroup_size(256)
fn sense(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  if (idx >= p.max_slots) { return; }
  var pt = particles[idx];
  if (!is_alive(pt)) { return; }

  let res = i32(p.field_res);
  let c = (pt.pos + vec2f(p.world)) * p.field_inv_cell;
  let cellv = clamp(vec2i(c), vec2i(0, 0), vec2i(res - 1, res - 1));
  let cx = u32(cellv.x);
  let cy = u32(cellv.y);
  let cell = cy * p.field_res + cx;
  let here = field[cell];

  let xm = u32(max(cellv.x - 1, 0));
  let xp = u32(min(cellv.x + 1, res - 1));
  let ym = u32(max(cellv.y - 1, 0));
  let yp = u32(min(cellv.y + 1, res - 1));
  let row = cy * p.field_res;
  let gx = (field[row + xp].x - field[row + xm].x) * 0.5;
  let gy = (field[yp * p.field_res + cx].x - field[ym * p.field_res + cx].x) * 0.5;

  // --- eat ----------------------------------------------------------------
  // Saturating intake: a full cell feeds you at `graze_rate`, an emptying cell
  // feeds you proportionally less. Without this, crowding never bites — a
  // particle could always scrape its full ration off a nearly-dead cell.
  //
  // `diet` sets the tradeoff: high diet eats faster but takes more toxin damage,
  // low diet is slower but tough. Rich, crowded ground therefore favours the
  // tolerant strategy and poor, quiet ground favours the greedy one — which is
  // what finally gives a niche something to select on.
  // toxin above a threshold cuts foraging efficiency instead of burning energy:
  // that caps competition in crowded water without a death spiral, and it hits
  // fast eaters harder, so tolerance becomes a genuine niche rather than a tax.
  let over = max(here.z - p.toxin_threshold, 0.0);
  let sick = 1.0 / (1.0 + over * p.toxin_damage * (0.5 + pt.diet));
  let graze = p.graze_rate * (0.75 + 0.5 * pt.diet) * sick;
  let available = here.x;
  let bite = min(available, graze * p.dt * (available / (available + p.half_sat)));
  pt.energy += bite * p.food_energy;

  let base = cell * 4u;
  atomicAdd(&delta[base + CH_FOOD], bitcast<u32>(i32(-bite * FIELD_FIXED)));

  // --- emit ---------------------------------------------------------------
  // Emission is now a *decision*, not a fixed trait: the brain outputs how loud
  // to be, and the gene only sets the ceiling. Costs energy, so silence stays a
  // viable option — but a lineage can now evolve "signal only when food is
  // here", which is the route to honest signalling.
  let emit = p.signal_rate * pt.emit * intent[idx].w * p.dt;
  atomicAdd(&delta[base + CH_SIGNAL], bitcast<u32>(i32(emit * FIELD_FIXED)));
  atomicAdd(&delta[base + CH_TOXIN],
            bitcast<u32>(i32(p.toxin_rate * p.dt * FIELD_FIXED)));
  pt.energy -= pt.emit * intent[idx].w * p.signal_cost * p.dt;

  // --- suffer -------------------------------------------------------------
  // (toxin now suppresses intake above, rather than draining energy directly)

  particles[idx] = pt;

  // --- react --------------------------------------------------------------
  accel[idx] += vec2f(gx, gy) * p.chemotaxis;

  perception[idx * PERCEPTION_STRIDE + 2u] = vec4f(
    here.x / p.food_max,
    clamp(gx, -1.0, 1.0),
    clamp(gy, -1.0, 1.0),
    clamp(here.z, 0.0, 1.0),
  );
  perception[idx * PERCEPTION_STRIDE + 3u] = vec4f(
    clamp(here.y * 0.5, 0.0, 2.0),
    (here.w - 1.0) * 2.0,
    0.0,
    0.0,
  );
}

