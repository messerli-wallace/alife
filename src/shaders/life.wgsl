// Metabolism and death.
//
// Income: sunlight, suppressed by local density (competition for space).
// Outgo:  baseline upkeep + per-parameter brain cost + kinetic cost.
//
// The per-parameter cost is not cosmetic: without it, evolution reliably grows
// the brain instead of tuning it, because a bigger brain is never penalised.
// Charging for every weight is what keeps the controllers small and fast.

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> perception: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> pfree: array<u32>;
@group(0) @binding(5) var<storage, read_write> genome_refs: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;

@compute @workgroup_size(128)
fn metabolise(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  var pt = particles[i];
  if (!is_alive(pt)) { return; }

  let density = perception[i * 2u].x;
  let crowding = clamp(density * p.crowd_penalty, 0.0, 1.0);
  let income = p.sun_rate * (1.0 - crowding);

  let upkeep = p.metabolic_base
    + p.metabolic_per_param * f32(GENOME_USED)
    + p.move_cost * 0.5 * dot(pt.vel, pt.vel);

  let energy = pt.energy + (income - upkeep) * p.dt;

  atomicAdd(&stats[STAT_ALIVE], 1u);
  atomicAdd(&stats[STAT_SPECIES + pt.species], 1u);

  if (energy <= 0.0) {
    // Death: release the slot, drop the genome reference.
    pt.energy = 0.0;
    pt.flags = 0u;
    particles[i] = pt;

    let slot = atomicAdd(&counters[COUNTER_PFREE], 1u);
    if (slot < p.max_slots) {
      pfree[slot] = i;
    }
    atomicSub(&genome_refs[pt.genome], 1u);
    atomicAdd(&stats[STAT_DEATHS], 1u);
    return;
  }

  pt.energy = min(energy, 8.0);
  atomicAdd(&stats[STAT_ENERGY], u32(pt.energy * 1000.0));
  particles[i] = pt;
}
