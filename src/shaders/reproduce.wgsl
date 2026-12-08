// Reproduction with mutation.
//
// An individual above `repro_energy` may split. The child takes half the parent
// energy minus a fixed cost, so dividing is never free. Genomes live in a
// reference-counted pool: a child normally gets a mutated copy in a fresh slot,
// and identical clones share the parent's genome id. That indirection is what
// makes "one genome per individual" affordable at millions of particles — the
// population is mostly clonal, so the pool stays small.

@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> genomes: GENOME_ARRAY;
//@genome
@group(0) @binding(3) var<storage, read_write> genome_refs: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> genome_free: array<u32>;
@group(0) @binding(5) var<storage, read_write> pfree: array<u32>;
@group(0) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> intent: array<vec4f>;

@compute @workgroup_size(256)
fn reproduce(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= p.max_slots) { return; }
  var pt = particles[i];
  if (!is_alive(pt)) { return; }
  if (pt.energy < p.repro_energy) { return; }

  let roll = rand01(pt.seed ^ (p.tick * 0x9E3779B9u) ^ 0xA5A5A5A5u);
  if (roll >= p.repro_rate * p.dt) { return; }

  // --- 1. claim a particle slot (concurrent stack pop) ---------------------
  var child_slot = INVALID_SLOT;
  loop {
    let n = atomicLoad(&counters[COUNTER_PFREE]);
    if (n == 0u) { break; }
    if (atomicCompareExchangeWeak(&counters[COUNTER_PFREE], n, n - 1u).exchanged) {
      child_slot = pfree[n - 1u];
      break;
    }
  }
  if (child_slot == INVALID_SLOT) { return; }

  // --- 2. claim a genome slot; fall back to cloning the parent's ----------
  var child_gid = pt.genome;
  var fresh = false;
  loop {
    let n = atomicLoad(&counters[COUNTER_GFREE]);
    if (n == 0u) { break; }
    if (atomicCompareExchangeWeak(&counters[COUNTER_GFREE], n, n - 1u).exchanged) {
      child_gid = genome_free[n - 1u];
      fresh = true;
      break;
    }
  }

  let rng = hash_u32(pt.seed ^ p.tick ^ 0xC0FFEEu);

  if (fresh) {
    let src = pt.genome * GENOME_STRIDE;
    let dst = child_gid * GENOME_STRIDE;
    for (var g = 0u; g < GENOME_USED; g++) {
      var w = G(src + g);
      if (g != OFF_SPECIES && g != OFF_GAIN && g != OFF_EMIT && g != OFF_DIET && g != OFF_CRAWL) {
        let h = hash_u32(rng ^ (g * 0x85EBCA6Bu));
        if (rand01(h) < p.mutation_rate) {
          let mag = rand01(hash_u32(h)) * 2.0 - 1.0;
          w = clamp(w + mag * p.mutation_scale, -6.0, 6.0);
        }
      }
      setG(dst + g, w);
    }
    // Expression genes mutate too, so a lineage can amplify or mute its brain
    // and its voice. Both are clamped to a sane range.
    setG(dst + OFF_GAIN, clamp(
      G(src + OFF_GAIN) + (rand01(hash_u32(rng ^ 0x6A1Eu)) * 2.0 - 1.0) * p.mutation_scale,
      0.0,
      2.0,
    ));
    setG(dst + OFF_EMIT, clamp(
      G(src + OFF_EMIT) + (rand01(hash_u32(rng ^ 0x5187u)) * 2.0 - 1.0) * p.mutation_scale,
      0.0,
      2.0,
    ));
    setG(dst + OFF_DIET, clamp(
      G(src + OFF_DIET) + (rand01(hash_u32(rng ^ 0x0D1Eu)) * 2.0 - 1.0) * p.mutation_scale,
      0.0,
      1.0,
    ));
    setG(dst + OFF_CRAWL, clamp(
      G(src + OFF_CRAWL) + (rand01(hash_u32(rng ^ 0xC2A1u)) * 2.0 - 1.0) * p.mutation_scale,
      0.0,
      1.0,
    ));
    // Species drifts rarely and only a little, so clades stay recognisable.
    var sp = G(src + OFF_SPECIES);
    if (rand01(hash_u32(rng ^ 0xDEADBEEFu)) < 0.01) {
      sp = clamp(sp + (rand01(hash_u32(rng ^ 0xBEEFu)) * 2.0 - 1.0) * 0.34,
                 0.0, f32(N_SPECIES) - 0.001);
    }
    setG(dst + OFF_SPECIES, sp);
    atomicStore(&genome_refs[child_gid], 1u);
  } else {
    atomicAdd(&genome_refs[child_gid], 1u);
  }

  // --- 3. build the child -------------------------------------------------
  let gbase = child_gid * GENOME_STRIDE;
  let species = u32(clamp(G(gbase + OFF_SPECIES), 0.0, f32(N_SPECIES) - 1.0));

  var child: Particle;
  child.pos = pt.pos
    + vec2f(rand01(hash_u32(pt.seed ^ 0x11u)) - 0.5,
            rand01(hash_u32(pt.seed ^ 0x22u)) - 0.5) * p.radius;
  child.vel = pt.vel;
  for (var k = 0u; k < 4u; k++) {
    child.attract[k] = p.attract[species][k];
  }
  child.energy = (pt.energy - p.repro_cost) * 0.5;
  child.genome = child_gid;
  child.seed = hash_u32(pt.seed ^ 0x9E3779B9u ^ p.tick);
  child.flags = FLAG_ALIVE;
  child.species = species;
  child.emit = clamp(G(gbase + OFF_EMIT), 0.0, 2.0);
  child.diet = clamp(G(gbase + OFF_DIET), 0.0, 1.0);
  child.crawl = clamp(G(gbase + OFF_CRAWL), 0.0, 1.0);
  child.age = 0u;

  pt.energy = child.energy;
  particles[i] = pt;
  particles[child_slot] = child;
  // Inherit the parent's current steering so the newborn is not accelerated by
  // whatever the previous occupant of this slot was doing. Attack intent starts
  // at zero: a newborn should not begin life mid-swing.
  intent[child_slot] = vec4f(intent[i].xy, 0.0, intent[i].w);

  atomicAdd(&stats[STAT_BIRTHS], 1u);
}







