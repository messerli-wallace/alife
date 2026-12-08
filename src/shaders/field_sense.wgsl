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
@group(0) @binding(2) var<storage, read> field: array<f32>;
@group(0) @binding(3) var<storage, read_write> delta: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> accel: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> perception: array<vec4f>;
@group(0) @binding(6) var<storage, read> intent: array<vec4f>;
/// Cached per-slot chemistry: (aim gene, energy response, velocity response,
/// split). Written by the brain pass, so this pass does not read the genome.
@group(0) @binding(7) var<storage, read> chem: array<vec4f>;

/// Sample one channel at a grid cell.
fn at(cell: u32, ch: u32) -> f32 {
  return field[cell * FIELD_CHANNELS + ch];
}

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
  let food_here = at(cell, CH_FOOD);
  let signal_here = at(cell, CH_SIGNAL);
  let toxin_here = at(cell, CH_TOXIN);
  let fert_here = at(cell, CH_FERT);
  // Which colour channel this lineage writes to and reads, and what the field
  // does to it: both are evolved traits now, not properties of the tag.
  let ch = chem[idx];
  let aim_ch = 4u + min(u32(clamp(ch.x, 0.0, 1.0) * 4.0), 3u);
  let chem_e = clamp(ch.y, -1.0, 1.0);
  let chem_v = clamp(ch.z, -1.0, 1.0);
  let colour_here = at(cell, aim_ch);

  let xm = u32(max(cellv.x - 1, 0));
  let xp = u32(min(cellv.x + 1, res - 1));
  let ym = u32(max(cellv.y - 1, 0));
  let yp = u32(min(cellv.y + 1, res - 1));
  let row = cy * p.field_res;
  let cxm = row + xm;
  let cxp = row + xp;
  let cym = ym * p.field_res + cx;
  let cyp = yp * p.field_res + cx;
  let gx = (at(cxp, CH_FOOD) - at(cxm, CH_FOOD)) * 0.5;
  let gy = (at(cyp, CH_FOOD) - at(cym, CH_FOOD)) * 0.5;

  // Gradients of the *social* channels too: signal is a self-emitted attractant,
  // toxin a repellent. These are what let bodies hold together and push apart,
  // rather than everything depending on the pairwise table.
  let sgx = (at(cxp, CH_SIGNAL) - at(cxm, CH_SIGNAL)) * 0.5;
  let sgy = (at(cyp, CH_SIGNAL) - at(cym, CH_SIGNAL)) * 0.5;
  let tgx = (at(cxp, CH_TOXIN) - at(cxm, CH_TOXIN)) * 0.5;
  let tgy = (at(cyp, CH_TOXIN) - at(cym, CH_TOXIN)) * 0.5;
  let cgx = (at(cxp, aim_ch) - at(cxm, aim_ch)) * 0.5;
  let cgy = (at(cyp, aim_ch) - at(cym, aim_ch)) * 0.5;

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
  let over = max(toxin_here - p.toxin_threshold, 0.0);
  let sick = 1.0 / (1.0 + over * p.toxin_damage * (0.5 + pt.diet));
  let graze = p.graze_rate * (0.75 + 0.5 * pt.diet) * sick;
  let available = food_here;
  let bite = min(available, graze * p.dt * (available / (available + p.half_sat)));
  pt.energy += bite * p.food_energy;

  let base = cell * FIELD_CHANNELS;
  atomicAdd(&delta[base + CH_FOOD], bitcast<u32>(i32(-bite * FIELD_FIXED)));
  // Public good: part of the bite goes into this lineage's colour channel,
  // where neighbours (and the cell itself) can absorb it again. Sharing only
  // pays when kin are close enough to benefit, which is the pressure that makes
  // a body more than a crowd.
  let share = p.colour_share * intent[idx].w * bite;
  if (share > 0.0) {
    atomicAdd(&delta[base + aim_ch], bitcast<u32>(i32(share * FIELD_FIXED)));
  }

  // --- emit ---------------------------------------------------------------
  // Emission is now a *decision*, not a fixed trait: the brain outputs how loud
  // to be, and the gene only sets the ceiling. Costs energy, so silence stays a
  // viable option — but a lineage can now evolve "signal only when food is
  // here", which is the route to honest signalling.
  let loud = p.signal_basal + (1.0 - p.signal_basal) * intent[idx].w;
  // Locomotion: emission tracks local food, so the fed edge of a body out-signals
  // the depleted edge and the whole mass is dragged toward fresh ground.
  let fed = clamp(food_here / p.food_max, 0.0, 1.0);
  let tracked = loud * (1.0 - p.signal_fed + p.signal_fed * fed);
  let emit = p.signal_rate * pt.emit * tracked * p.dt;
  // With a colour gain the lineage deposits into its own channel; otherwise the
  // shared signal keeps its old meaning.
  let emit_ch = select(CH_SIGNAL, aim_ch, p.colour_gain > 0.0);
  atomicAdd(&delta[base + emit_ch], bitcast<u32>(i32(emit * FIELD_FIXED)));
  // Cells eat their own attractant. Without this the signal is a pure
  // Keller-Segel attractant and any clump above critical mass collapses to a
  // point; with it the centre is depleted first, so the gradient that remains
  // points inward from the rim and holds a shell open.
  //
  // Uptake is proportional to local concentration (a rate), not a fixed drain:
  // a fixed drain empties the field outright, whereas a rate makes the signal's
  // penetration depth sqrt(D / (decay + n * uptake)) shorter the denser the
  // clump -- which is exactly the density dependence that hollows a centre.
  let eaten_here = select(signal_here, colour_here, p.colour_gain > 0.0);
  let uptake = min(eaten_here, eaten_here * p.signal_uptake * p.dt);
  atomicAdd(&delta[base + emit_ch], bitcast<u32>(i32(-uptake * FIELD_FIXED)));
  // Chemistry: what absorbing the field does to this cell is a trait. Positive
  // chem_e is food, negative is heat — a lineage that dumps into a channel can
  // poison the cells that read it, which is how the "heat" in Fraser's runs
  // emerges instead of being coded.
  pt.energy += uptake * p.uptake_gain * chem_e;
  atomicAdd(&delta[base + CH_TOXIN],
            bitcast<u32>(i32(p.toxin_rate * p.dt * FIELD_FIXED)));
  // Only the *deliberate* part is paid for; the basal odour is a free byproduct
  // of being alive. Charging for it just selects for death.
  pt.energy -= pt.emit * intent[idx].w * p.signal_cost * p.dt;

  // --- suffer -------------------------------------------------------------
  // (toxin now suppresses intake above, rather than draining energy directly)

  particles[idx] = pt;

  // --- react --------------------------------------------------------------
  // Three field forces:
  //   food gradient   -> forage
  //   signal gradient -> aggregate (up a self-emitted attractant)
  //   toxin gradient  -> flee
  // The signal response saturates as concentration rises, because an unbounded
  // "climb the attractant" force collapses everything into a single point.
  let sat = 1.0 / (1.0 + signal_here * p.signal_saturation);
  let csat = 1.0 / (1.0 + colour_here * p.signal_saturation);
  let social = vec2f(sgx, sgy) * (p.signal_attract * sat)
             + vec2f(cgx, cgy) * (p.colour_gain * chem_v * csat)
             - vec2f(tgx, tgy) * p.toxin_repel;
  // How hard this lineage chases food is itself evolvable: 0 sits still, 1 runs.
  // Moving costs energy (move_cost), so the two are traded against each other.
  // Locomotion ramps in over the first ticks of life: a newborn that immediately
  // chased food would scatter its clade faster than adhesion can accrete it, so
  // a young body stays put and grows.
  let youth = clamp(f32(pt.age) / max(p.crawl_ramp, 1.0), 0.0, 1.0);
  let crawl = p.chemotaxis * (2.0 * pt.crawl) * youth;
  accel[idx] += vec2f(gx, gy) * crawl + social;

  perception[idx * PERCEPTION_STRIDE + 2u] = vec4f(
    food_here / p.food_max,
    clamp(gx, -1.0, 1.0),
    clamp(gy, -1.0, 1.0),
    clamp(toxin_here, 0.0, 1.0),
  );
  perception[idx * PERCEPTION_STRIDE + 3u] = vec4f(
    clamp(signal_here * 0.5, 0.0, 2.0),
    (fert_here - 1.0) * 2.0,
    0.0,
    0.0,
  );
  // The full tensor, so the brain sees every channel rather than a hand-picked
  // summary. Indices 4..7 are the four colour channels.
  perception[idx * PERCEPTION_STRIDE + 4u] = vec4f(
    at(cell, 4u), at(cell, 5u), at(cell, 6u), at(cell, 7u),
  );
  // One gradient direction: the one this individual actually follows.
  perception[idx * PERCEPTION_STRIDE + 5u] = vec4f(cgx, cgy, 0.0, 0.0);
}

